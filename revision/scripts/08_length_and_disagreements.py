"""Answer length vs surgeon grade (Reviewer B 10, A M2) and a defined disagreement set (Table S4).

Inputs (outputs of earlier scripts):
  ratings_long.csv                  from 00_ratings_from_agreement_sheet.py
  response_length_per_question.csv  from 02_response_length.py (same 305-row order)

Disagreement set (Table S4): questions where a majority of surgeons (>=2 of 3) rated one of
RASRAG+Mistral-7B / Reference as correct (total 8-10, rubric level "correct") and a majority rated
the other as not correct (total 0-7). This is narrower than 04_surgeon_stats.py's
disagreement_cases.csv (any single rater), which flags 178 questions.

Usage: python 08_length_and_disagreements.py [--dir ../03_outputs]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="../03_outputs")
ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--answers", default=None, help="JMIA.xlsx (sheet QA_for_surgeons) to attach answer texts to the review set")
a = ap.parse_args()
d = Path(a.dir)
rng = np.random.default_rng(a.seed)

r = pd.read_csv(d / "ratings_long.csv")
L = pd.read_csv(d / "response_length_per_question.csv")
assert len(L) == r.question_id.nunique() == 305
norm = lambda s: " ".join(str(s).split()).lower()
qtext = r.drop_duplicates("question_id").set_index("question_id")["question"]
assert (L.iloc[:, 0].map(norm).values == qtext.map(norm).values).all(), "row order differs"
LEN = {"RASRAG+Mistral-7B": "RASRAG | Mistral-7B-Instruct-v0.3", "Reference": "Ground Truth (Experts)",
       "GPT-4o": "Proprietary LLMs (raw) | GPT-4o", "GPT-5": "Proprietary LLMs (raw) | GPT-5"}

qm = r.groupby(["question_id", "system"])["total"].mean().unstack()
words = pd.DataFrame({s: L[c].values for s, c in LEN.items()}, index=qm.index)

out = []
for s in LEN:
    rho = pd.Series(words[s]).rank().corr(qm[s].rank())
    out.append({"system": s, "median_words": words[s].median(),
                "IQR": f"{words[s].quantile(.25):.0f}-{words[s].quantile(.75):.0f}",
                "mean_grade": round(qm[s].mean(), 2), "spearman_words_vs_grade": round(rho, 3)})
t = pd.DataFrame(out)

# within-question: does the RASRAG - Reference grade difference grow with the length difference?
dg = qm["RASRAG+Mistral-7B"] - qm["Reference"]
dl = words["RASRAG+Mistral-7B"] - words["Reference"]
rho_within = dl.rank().corr(dg.rank())
bs = []
for _ in range(a.B):
    i = rng.integers(0, len(dg), len(dg))
    bs.append(dl.iloc[i].rank().corr(dg.iloc[i].rank()))
lo, hi = np.percentile(bs, [2.5, 97.5])
terc = pd.qcut(dl, 3, labels=["shortest third", "middle third", "longest third"])
by_t = dg.groupby(terc, observed=True).agg(["count", "mean"]).round(2)
by_t["length_diff_range_words"] = dl.groupby(terc, observed=True).agg(lambda x: f"{x.min():.0f} to {x.max():.0f}")
longer = (dl > 0).mean()

# ---- disagreement set ----
cat = r.assign(correct=r.total >= 8).pivot_table(index="question_id", columns="system", values="correct", aggfunc="sum")
maj = cat >= 2
dis = maj["RASRAG+Mistral-7B"] != maj["Reference"]
rag_only = (maj["RASRAG+Mistral-7B"] & ~maj["Reference"]).sum()
ref_only = (~maj["RASRAG+Mistral-7B"] & maj["Reference"]).sum()
cases = (r[r.question_id.isin(dis[dis].index) & r.system.isin(["RASRAG+Mistral-7B", "Reference"])]
         .pivot_table(index=["question_id", "procedure", "question"], columns=["system", "rater"], values="total"))
cases.columns = [f"{s}|{g}" for s, g in cases.columns]
cases = cases.reset_index()
cases["majority_correct"] = np.where(cases.question_id.map(maj["RASRAG+Mistral-7B"]), "RASRAG only", "Reference only")
cases["classification"] = ""  # reference error / acceptable alternative / RASRAG error / rubric interpretation
cases.to_csv(d / "table_S4_disagreement_cases_majority.csv", index=False)

# Manageable review set for the authors: mean grades differ by >= 3 points (with answer texts)
big = dg[dg.abs() >= 3]
rev = pd.DataFrame({"question_id": big.index, "procedure": r.drop_duplicates("question_id").set_index("question_id").loc[big.index, "procedure"].values,
                    "question": qtext.loc[big.index].values,
                    "mean_RASRAG": qm.loc[big.index, "RASRAG+Mistral-7B"].round(2).values,
                    "mean_Reference": qm.loc[big.index, "Reference"].round(2).values,
                    "difference": big.round(2).values})
if a.answers:
    raw = pd.read_excel(a.answers, sheet_name="QA_for_surgeons", header=None)
    cols = [f"{g} | {m}".strip(" |") if str(m) != "nan" else str(g) for g, m in zip(raw.iloc[0].ffill(), raw.iloc[1])]
    ans = raw.iloc[2:].copy()
    ans.columns = cols
    ans = ans[ans[cols[0]].notna()].reset_index(drop=True)
    ans.index = qm.index
    rev["reference_answer"] = ans.loc[big.index, LEN["Reference"]].values
    rev["rasrag_answer"] = ans.loc[big.index, LEN["RASRAG+Mistral-7B"]].values
rev["classification"] = ""  # reference error / acceptable alternative technique / RASRAG error / rubric interpretation
rev.sort_values("difference").to_csv(d / "table_S4_review_set_diff3.csv", index=False)
print(f"Review set |mean difference| >= 3 points: {len(big)} questions "
      f"(RASRAG higher {(big > 0).sum()}, Reference higher {(big < 0).sum()}) -> table_S4_review_set_diff3.csv")

zero = r[r.total == 0].groupby(["question_id", "system"]).size().unstack(fill_value=0)
inc2 = (zero >= 2).sum()

with open(d / "length_and_disagreement_summary.txt", "w") as f:
    for s in [t.to_string(index=False),
              f"\nRASRAG longer than reference in {100*longer:.1f}% of questions",
              f"Within-question Spearman(length diff, grade diff RASRAG-Reference) = {rho_within:.3f} "
              f"(95% CI {lo:.3f} to {hi:.3f})",
              "RASRAG - Reference grade difference by tertile of length difference:\n" + by_t.to_string(),
              f"\nMajority-category disagreement (Table S4): {int(dis.sum())} questions "
              f"(RASRAG correct only: {rag_only}; Reference correct only: {ref_only})",
              f"Any-rater disagreement (04_surgeon_stats.py): see disagreement_cases.csv",
              f"Responses scored 0 (incorrect) by >=2 surgeons: " + inc2.to_dict().__repr__()]:
        print(s)
        f.write(s + "\n")
t.to_csv(d / "table5_length_vs_grade.csv", index=False)
