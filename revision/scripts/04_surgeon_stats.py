"""Tables 4 and 5 for the surgeon evaluation (Reviewer A M1-M2, B10).

Usage:
    python 04_surgeon_stats.py out/ratings_long.csv [more_long.csv ...] \
        [--ref-system Reference] [--main-system RASRAG+Mistral-7B] \
        [--lengths out/response_length_per_question.csv] [--B 10000] [--seed 2026] [--out out/]

Input: long table with columns question, procedure, system, rater, total and optionally
correctness, completeness, usefulness (see 03_build_ratings_long.py).

Outputs (in --out):
  table4_paired_differences.csv   paired question-level differences, question bootstrap and
                                  two-stage (procedure -> question) bootstrap 95% CIs
  table5_components.csv           per-system means of total/components, % rated incorrect
  disagreement_cases.csv          questions where the correctness category of the main system
                                  and the reference disagree for >=1 rater (for manual review,
                                  Table S4)
Method (as described in revised Section 2.5.1):
  * ratings are averaged over raters within question x system; differences are taken within
    question and averaged across questions;
  * question bootstrap: resample questions with replacement; every resampled question carries
    all ratings of all systems (pairing and repeated ratings preserved);
  * two-stage bootstrap: resample the 30 Table S1 procedures, then questions within each
    sampled procedure; lung chapters 17, 18A and 18B form one procedure.
Rubric categories from the total: 0 = incorrect, 1-7 = partially correct, 8-10 = correct.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from procedure_grouping import group_procedures

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--ref-system", default="Reference")
ap.add_argument("--main-system", default="RASRAG+Mistral-7B")
ap.add_argument("--lengths", default=None)
ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--out", default="out")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)

long = pd.concat([pd.read_csv(f) for f in a.files], ignore_index=True)
# Key by question_id when available: the benchmark has 305 items but only 304 distinct question
# texts (Agreement_grader rows 124 and 128 share a text with different answers/grades).
if "question_id" in long:
    long["qkey"] = long["question_id"].astype(str)
else:
    long["qkey"] = long["question"].map(lambda q: " ".join(str(q).split()).lower())
OUTCOMES = [c for c in ("total", "correctness", "completeness", "usefulness")
            if c in long and long[c].notna().any()]
systems = sorted(long["system"].unique(), key=lambda s: (s != a.main_system, s != a.ref_system, s))
print("Systems:", systems, "| outcomes:", OUTCOMES)

# ---------- question x system means ----------
qmeans = long.groupby(["qkey", "system"])[OUTCOMES].mean().unstack("system")
proc = group_procedures(long.groupby("qkey")["procedure"].first().reindex(qmeans.index).fillna("NA")).values
n_q = len(qmeans)
complete = qmeans["total"].notna().all(axis=1)
if not complete.all():
    print(f"NOTE: {(~complete).sum()} questions lack a rating for some system; "
          "they are dropped from paired comparisons involving that system.")


def boot_idx_q():
    return rng.integers(0, n_q, n_q)


procs = pd.Series(proc)
proc_groups = {p: np.flatnonzero(procs.values == p) for p in procs.unique()}
plist = list(proc_groups)
if n_q == 305:
    assert len(plist) == 30, f"Expected 30 procedures, found {len(plist)}"
print(f"Procedure-bootstrap grouping: {len(plist)} procedures (Table S1 taxonomy)")


def boot_idx_2stage():
    chosen = rng.choice(len(plist), len(plist), replace=True)
    idx = [rng.choice(proc_groups[plist[c]], len(proc_groups[plist[c]]), replace=True) for c in chosen]
    return np.concatenate(idx)


def ci(vals):
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)


idx_q = [boot_idx_q() for _ in range(a.B)]
idx_2 = [boot_idx_2stage() for _ in range(a.B)]

rows = []
pairs = [(s1, s2) for s1, s2 in itertools.combinations(systems, 2)]
for outcome in OUTCOMES:
    M = qmeans[outcome]
    for s1, s2 in pairs:
        d = (M[s1] - M[s2]).values
        ok = ~np.isnan(d)
        est = d[ok].mean()
        bq = [np.nanmean(d[i]) for i in idx_q]
        b2 = [np.nanmean(d[i]) for i in idx_2]
        lo, hi = ci(bq)
        lo2, hi2 = ci(b2)
        rows.append({"comparison": f"{s1} - {s2}", "outcome": outcome, "n_questions": int(ok.sum()),
                     "mean_difference": round(est, 3), "ci95_question_bootstrap": f"{lo:.2f} to {hi:.2f}",
                     "ci95_procedure_bootstrap": f"{lo2:.2f} to {hi2:.2f}",
                     "share_questions_s1_better": round((d[ok] > 0).mean(), 3),
                     "share_ties": round((d[ok] == 0).mean(), 3)})
t4 = pd.DataFrame(rows)
t4.to_csv(out / "table4_paired_differences.csv", index=False)
print("\nTable 4 (paired differences)\n", t4.to_string(index=False))

# ---------- Table 5 ----------
cat = pd.cut(long["total"], [-0.1, 0.5, 7.5, 10.1], labels=["incorrect", "partial", "correct"])
long["category"] = cat
t5 = qmeans.mean().unstack(0).round(2)
t5["n_ratings"] = long.groupby("system")["total"].count()
t5["rated_incorrect_n"] = long[long.category == "incorrect"].groupby("system").size().reindex(t5.index).fillna(0).astype(int)
t5["rated_incorrect_pct"] = (100 * t5["rated_incorrect_n"] / t5["n_ratings"]).round(1)
t5["rated_correct_pct"] = (100 * long[long.category == "correct"].groupby("system").size() / t5["n_ratings"]).round(1)
if a.lengths:
    L = pd.read_csv(a.lengths)
    print("\nLength columns available:", list(L.columns)[1:],
          "\n-> map them to systems and add median (IQR) to Table 5 manually, or extend LENGTH_MAP below.")
t5.to_csv(out / "table5_components.csv")
print("\nTable 5\n", t5.to_string())

# The paper reports a separate historical calibrated-score agreement analysis.
# Use the reported-agreement reproducer; this script computes totals and paired comparisons.

# ---------- disagreement cases for manual review ----------
if a.main_system in systems and a.ref_system in systems:
    c = long.pivot_table(index=["qkey", "rater"], columns="system", values="category", aggfunc="first")
    mains, refs = c[a.main_system].astype(str), c[a.ref_system].astype(str)
    flag = (mains != refs) & ((mains == "correct") | (refs == "correct"))
    qs = flag.groupby(level=0).any()
    qs = qs[qs].index
    cases = (long[long.qkey.isin(qs) & long.system.isin([a.main_system, a.ref_system])]
             .pivot_table(index=["qkey", "procedure"], columns=["system", "rater"], values="total", aggfunc="first"))
    cases.columns = [f"{s}|{r}" for s, r in cases.columns]
    cases = cases.reset_index()
    cases["classification"] = ""  # reference error / acceptable alternative / RASRAG error / rubric interpretation
    cases.to_csv(out / "disagreement_cases.csv", index=False)
    print(f"\nDisagreement cases for manual review (Table S4): {len(cases)} questions -> disagreement_cases.csv")
