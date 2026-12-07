"""Automated-metric checks (Reviewer A M5-M6, Reviewer B 11).

Usage:
  # (a) denominators and means for every RAGAS sheet (Table S5, Table 1 check)
  python 05_automated_eval_checks.py ragas ras_qa_rag_eval.xlsx

  # (b) NVIDIA Answer Accuracy per-item file(s): n, mean, score distribution
  python 05_automated_eval_checks.py nvidia eval/ras_qa_nvidia_eval_GPT-4o.xlsx [...]

  # (c) Ground Truth control: per-item file where response == reference; lists items < 1
  python 05_automated_eval_checks.py groundtruth gt_eval.xlsx

  # (d) paired NVIDIA difference with bootstrap CI (Table 4), matched on question text
  python 05_automated_eval_checks.py paired rasrag_gpt5.xlsx gpt5_raw.xlsx [--B 10000]

  # (e) trial-to-trial stability: several per-item files of the SAME responses re-judged
  python 05_automated_eval_checks.py trials trial1.xlsx trial2.xlsx ...

The per-item NVIDIA files are those written by eval/evaluation_RAG_nvidia.py
(columns user_input, response, reference, nv_accuracy).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["ragas", "nvidia", "groundtruth", "paired", "trials"])
ap.add_argument("files", nargs="+")
ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--expected-n", type=int, default=305)
ap.add_argument("--out", default="out")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)
SCORE = "nv_accuracy"


def key(q):
    return " ".join(str(q).split()).lower()


def load_nv(f):
    df = pd.read_excel(f)
    col = SCORE if SCORE in df else [c for c in df.columns if "accuracy" in c.lower()][0]
    df = df.rename(columns={col: SCORE})
    df["qkey"] = df["user_input"].map(key)
    return df


if a.mode == "ragas":
    rows = []
    for s, df in pd.read_excel(a.files[0], sheet_name=None).items():
        metrics = [c for c in df.columns if c not in ("user_input", "response", "reference", "retrieved_contexts")
                   and pd.api.types.is_numeric_dtype(df[c])]
        r = {"configuration": s, "rows": len(df)}
        for m in metrics:
            r[f"{m}_n"] = int(df[m].notna().sum())
            r[f"{m}_mean"] = round(df[m].mean(), 4)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_S5_ragas_denominators.csv", index=False)
    print(t.to_string(index=False))
    if (t["rows"] != a.expected_n).any():
        print(f"\nWARNING: some sheets have != {a.expected_n} rows -> report the evaluated n (Table S5) "
              "and say which questions are missing and why.")

elif a.mode == "nvidia":
    rows = []
    for f in a.files:
        df = load_nv(f)
        dist = df[SCORE].value_counts().sort_index().to_dict()
        rows.append({"file": Path(f).name, "rows": len(df), "n_scored": int(df[SCORE].notna().sum()),
                     "mean": round(df[SCORE].mean(), 4), "distribution": dist})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(out / "nvidia_denominators.csv", index=False)

elif a.mode == "groundtruth":
    df = load_nv(a.files[0])
    same = (df["response"].map(key) == df["reference"].map(key)).mean()
    print(f"Items: {len(df)}  mean: {df[SCORE].mean():.4f}  response==reference for {100*same:.1f}% of rows")
    low = df[df[SCORE] < 1].copy()
    low["ref_words"] = low["reference"].map(lambda x: len(str(x).split()))
    df["ref_words"] = df["reference"].map(lambda x: len(str(x).split()))
    print(f"Items scored < 1: {len(low)}; quarter-point deductions: {((1 - low[SCORE]) / 0.25).sum():.0f}")
    print(f"Reference length (words): items <1 median {low.ref_words.median():.0f} vs all {df.ref_words.median():.0f}")
    print("Score distribution of items < 1:", low[SCORE].value_counts().to_dict())
    low[["user_input", "reference", SCORE, "ref_words"]].to_csv(out / "groundtruth_items_below_1.csv", index=False)
    print("-> read groundtruth_items_below_1.csv and characterise these items in Section 3.2.")

elif a.mode == "paired":
    A, Bf = load_nv(a.files[0]), load_nv(a.files[1])
    m = A[["qkey", SCORE]].merge(Bf[["qkey", SCORE]], on="qkey", suffixes=("_a", "_b"))
    d = (m[f"{SCORE}_a"] - m[f"{SCORE}_b"]).values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(a.B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{Path(a.files[0]).name} - {Path(a.files[1]).name}: matched n = {len(d)} "
          f"(of {len(A)} / {len(Bf)}); mean difference = {d.mean():.4f} (95% CI {lo:.4f} to {hi:.4f}); "
          f"better/equal/worse = {(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}")

elif a.mode == "trials":
    dfs = [load_nv(f).set_index("qkey")[SCORE].rename(f"trial{i+1}") for i, f in enumerate(a.files)]
    T = pd.concat(dfs, axis=1)
    print("Means:", T.mean().round(4).to_dict())
    changed = (T.nunique(axis=1) > 1).sum()
    print(f"Items whose score changed between trials: {changed} of {len(T)} "
          "(nonzero => stochastic judging of fixed responses explains the trial SD)")
