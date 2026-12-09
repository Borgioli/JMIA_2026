"""Re-judge NVIDIA Answer Accuracy for every Table 2 configuration with the fixed scoring script.

Uses build_dataset() from the fixed eval/evaluation_RAG_nvidia.py (no first-word truncation), the same
metric (ragas 0.2.15 AnswerAccuracy) and the same judge (gemma3:27b-it-fp16 via Ollama, LangChain
ChatOllama with default sampling). AnswerAccuracy needs no embeddings, so none are loaded.
Responses are the stored ones: nothing is regenerated.

Resumable: each (configuration, trial) is written to <outdir>/<sheet>_trial<t>.csv and skipped if present.

  python rejudge_driver.py --inputs rejudge_inputs.xlsx --outdir outputs --trials 5
  python rejudge_driver.py --summarize --outdir outputs
"""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default="inputs/rejudge_inputs.xlsx")
ap.add_argument("--outdir", default="outputs")
ap.add_argument("--trials", type=int, default=5)
ap.add_argument("--judge", default="gemma3:27b-it-fp16")
ap.add_argument("--base-url", default="http://127.0.0.1:11434")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--sheets", nargs="*", default=None)
ap.add_argument("--limit", type=int, default=None, help="smoke test: first N rows only")
ap.add_argument("--summarize", action="store_true")
a = ap.parse_args()
out = Path(a.outdir)
out.mkdir(parents=True, exist_ok=True)


def summarize():
    rows = []
    for f in sorted(out.glob("*_trial*.csv")):
        sheet, trial = f.stem.rsplit("_trial", 1)
        d = pd.read_csv(f)
        rows.append({"configuration": sheet, "trial": int(trial), "rows": len(d),
                     "n_scored": int(d["nv_accuracy"].notna().sum()), "mean": d["nv_accuracy"].mean()})
    s = pd.DataFrame(rows)
    if s.empty:
        print("no results yet")
        return
    s.to_csv(out / "trials_long.csv", index=False)
    w = s.pivot(index="configuration", columns="trial", values="mean")
    w.columns = [f"trial{c}" for c in w.columns]
    w["mean"] = w.mean(axis=1)
    w["sd"] = w.iloc[:, :-1].std(axis=1, ddof=1)
    w["n"] = s.groupby("configuration")["n_scored"].min()
    w.round(4).to_csv(out / "table2_rejudged.csv")
    print(w.round(4).to_string())


if a.summarize:
    summarize()
    sys.exit(0)

from evaluation_RAG_nvidia import build_dataset  # fixed script (keeps every word of the response)
from langchain_community.chat_models import ChatOllama
from ragas import evaluate
from ragas.metrics import AnswerAccuracy
from ragas.run_config import RunConfig

llm = ChatOllama(model=a.judge, base_url=a.base_url)
book = pd.read_excel(a.inputs, sheet_name=None)
sheets = a.sheets or list(book)
print(f"judge={a.judge} base_url={a.base_url} sheets={len(sheets)} trials={a.trials}", flush=True)
for sheet in sheets:
    df = book[sheet]
    if a.limit:
        df = df.head(a.limit)
    ds = build_dataset(df, ground_truth=(sheet == "GroundTruth"))
    for t in range(1, a.trials + 1):
        path = out / f"{sheet}_trial{t}.csv"
        if path.exists():
            continue
        t0 = time.time()
        res = evaluate(dataset=ds, metrics=[AnswerAccuracy()], llm=llm, show_progress=False,
                       run_config=RunConfig(max_workers=a.workers, timeout=600)).to_pandas()
        col = [c for c in res.columns if "accuracy" in c.lower()][0]
        res = res.rename(columns={col: "nv_accuracy"})
        tmp = path.with_suffix(".tmp")
        res.to_csv(tmp, index=False)
        os.replace(tmp, path)
        print(f"{time.strftime('%H:%M:%S')} {sheet} trial {t}: n={res.nv_accuracy.notna().sum()}/{len(res)} "
              f"mean={res.nv_accuracy.mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
summarize()
