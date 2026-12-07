"""Tables from the re-judged NVIDIA Answer Accuracy (November 2026, fixed scoring script).

  python scripts/10_nvidia_rejudged.py --out reproduced

Writes
  table2_rejudged.csv              per configuration: n, trial 1-5 means, mean, sample SD (Table 2)
  table4_nvidia_paired.csv         RASRAG+X - X, item scores averaged over the 5 trials; question bootstrap
                                   and two-stage (procedure -> question) bootstrap 95% CIs (Table 4 / S7)
  groundtruth_rejudged_below_1.csv Ground Truth items scored < 1 in any trial
  nvidia_rejudged_summary.txt      everything printed below
Rows of the per-trial CSVs are in input order; they are matched to the input sheets by position (the
question text is checked). The 305-row sheets follow QA_for_surgeons order (Q001-Q305).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from procedure_grouping import group_procedures

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="data/nvidia_trials")
ap.add_argument("--inputs", default="data/nvidia_inputs")
ap.add_argument("--ratings", default="data/ratings_long.csv")
ap.add_argument("--out", default="reproduced")
ap.add_argument("--trials", type=int, default=5)
ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
runs, out = Path(a.runs), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)
log = []


def say(s=""):
    print(s)
    log.append(str(s))


def key(q):
    return " ".join(str(q).split()).lower()


book = {p.stem: pd.read_csv(p) for p in sorted(Path(a.inputs).glob("*.csv"))}
items, rows = {}, []
for sheet, inp in book.items():
    T = {}
    for t in range(1, a.trials + 1):
        f = runs / f"{sheet}_trial{t}.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        assert len(r) == len(inp), (sheet, t, len(r), len(inp))
        bad = (r["user_input"].map(key).values != inp["Question"].map(key).values).sum()
        assert bad == 0, f"{sheet} trial {t}: {bad} question mismatches"
        T[t] = r["nv_accuracy"].values
    if not T:
        say(f"missing: {sheet}")
        continue
    M = pd.DataFrame(T)
    items[sheet] = M
    row = {"configuration": sheet, "rows": len(M), "n": int(M.notna().all(axis=1).sum())}
    for t in M.columns:
        row[f"trial{t}"] = M[t].mean()
    tm = M.mean()
    row.update(mean=tm.mean(), sd=tm.std(ddof=1) if len(tm) > 1 else np.nan, trials=len(tm),
               n_min_per_trial=int(M.notna().sum().min()))
    rows.append(row)
t2 = pd.DataFrame(rows)
t2.round(4).to_csv(out / "table2_rejudged.csv", index=False)
say("== Table 2 (re-judged; mean and sample SD over the trial means)")
say(t2.round(4).to_string(index=False))

# trial-to-trial stability
say("\n== Items whose score changed between trials")
for s, M in items.items():
    say(f"{s}: {(M.nunique(axis=1) > 1).sum()} of {len(M)}")

# Ground Truth control
if "GroundTruth" in items:
    M, inp = items["GroundTruth"], book["GroundTruth"]
    low = M.lt(1).any(axis=1)
    g = inp[low].copy()
    g["question_id"] = [f"Q{i + 1:03d}" for i in np.flatnonzero(low)]
    for t in M.columns:
        g[f"trial{t}"] = M.loc[low, t].values
    g["ref_words"] = g["Answer_Surgeon"].map(lambda x: len(str(x).split()))
    g.to_csv(out / "groundtruth_rejudged_below_1.csv", index=False)
    ded = ((1 - M) / 0.25).sum()
    say(f"\n== Ground Truth: items < 1 in any trial: {low.sum()}; quarter-point deductions per trial: "
        f"{ded.round(0).astype(int).tolist()}")
    say(f"reference words: items <1 median {g.ref_words.median()}, all "
        f"{inp['Answer_Surgeon'].map(lambda x: len(str(x).split())).median()}")

# paired RASRAG+X - X on the 305 questions, with procedure labels from the surgeon-rating file
proc = None
if Path(a.ratings).exists():
    rl = pd.read_csv(a.ratings).drop_duplicates("question_id").sort_values("question_id")
    ref_q = book["GPT-5"]["Question"].map(key).values
    same = (rl["question"].map(key).values == ref_q).mean()
    say(f"\nprocedure labels: {rl.procedure.nunique()} labels; question text matches by position for {100 * same:.1f}%")
    assert same == 1.0, "Question order differs between ratings and evaluation inputs"
    proc = group_procedures(rl["procedure"]).values
    assert len(pd.unique(proc)) == 30, "Expected the 30 Table S1 procedure groups"
    say("Procedure bootstrap: 30 procedures; lung chapters 17, 18A and 18B grouped together")
groups = {p: np.flatnonzero(proc == p) for p in pd.unique(proc)} if proc is not None else None
plist = list(groups) if groups else []

pairs = [("RASRAG+GPT-5", "GPT-5"), ("RASRAG+medGemma", "medGemma"),
         ("RASRAG+OpenBio", "OpenBio"), ("RASRAG+Gemini-2.5-Pro", "Gemini-2.5-Pro")]
prow = []
say("\n== Paired differences (item scores averaged over trials)")
for A, Bn in pairs:
    if A not in items or Bn not in items:
        continue
    d = (items[A].mean(axis=1) - items[Bn].mean(axis=1)).values
    ok = ~np.isnan(d)
    n = len(d)
    bq = np.array([np.nanmean(d[rng.integers(0, n, n)]) for _ in range(a.B)])
    r = {"comparison": f"{A} − {Bn}", "n": int(ok.sum()), "mean_diff": np.nanmean(d),
         "q_lo": np.percentile(bq, 2.5), "q_hi": np.percentile(bq, 97.5),
         "better": int((d[ok] > 0).sum()), "equal": int((d[ok] == 0).sum()), "worse": int((d[ok] < 0).sum())}
    if groups:
        bp = []
        for _ in range(a.B):
            ch = rng.choice(len(plist), len(plist), replace=True)
            idx = np.concatenate([rng.choice(groups[plist[c]], len(groups[plist[c]]), replace=True) for c in ch])
            bp.append(np.nanmean(d[idx]))
        r["p_lo"], r["p_hi"] = np.percentile(bp, [2.5, 97.5])
    prow.append(r)
pt = pd.DataFrame(prow)
pt.round(4).to_csv(out / "table4_nvidia_paired.csv", index=False)
say(pt.round(4).to_string(index=False))
(out / "nvidia_rejudged_summary.txt").write_text("\n".join(log) + "\n")
