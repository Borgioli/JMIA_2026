"""NVIDIA Answer Accuracy evaluation (fixed version of eval/evaluation_RAG_nvidia.py).

Fix: the original script did
    response_text = " ".join(str(response_text).split()[1:])
which deleted the first word of EVERY response before judging (e.g. "Dysphagia can occur ..."
-> "can occur ...", "25-30 mm ..." -> "mm ...", "No, ..." -> "..."). None of the stored
responses starts with a label, so nothing needed stripping. The fix removes only an explicit
leading label ("Answer:", "Response:", "A:") and otherwise keeps the text intact
(whitespace normalised).

Additions (no change to the metric, judge or embeddings):
  * --sheet ALL evaluates every sheet; --trials N repeats the judging N times on the same
    stored responses and saves one per-item file per trial plus a summary;
  * --ground-truth scores each reference against itself (calibration control, Table 2);
  * the number of scored items is reported (Table 2 'n' column / Table S5).

Usage (same environment as the original: Ollama running, requirements.txt installed):
  python evaluation_RAG_nvidia.py --sheet Mistral-7B-Instruct-v0.3 --trials 5
  python evaluation_RAG_nvidia.py --sheet ALL --trials 5
  python evaluation_RAG_nvidia.py --sheet Mistral-7B-Instruct-v0.3 --ground-truth --trials 5
"""
import argparse
import re

import pandas as pd

LABEL = re.compile(r"^\s*(?:answer|response|a)\s*:\s*", re.IGNORECASE)


def clean_response(text):
    """Strip an explicit leading label only; never drop content words."""
    if pd.isna(text):
        return ""
    text = " ".join(str(text).split())
    return LABEL.sub("", text, count=1)


def build_dataset(df, ground_truth=False):
    from ragas import EvaluationDataset

    rows = []
    for q, ref, resp in zip(df["Question"], df["Answer_Surgeon"], df["Answer_Model"]):
        reference = " ".join(str(ref).split())
        rows.append({"user_input": q,
                     "response": reference if ground_truth else clean_response(resp),
                     "reference": reference})
    return EvaluationDataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="ras_qa_nvidia_eval.xlsx")
    ap.add_argument("--sheet", default="Mistral-7B-Instruct-v0.3",
                    help="sheet name (Linq-Embed-Mistral, GPT-4o, Mistral-7B-Instruct-v0.3) or ALL")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--ground-truth", action="store_true")
    ap.add_argument("--judge", default="gemma3:27b-it-fp16")
    ap.add_argument("--batch-size", type=int, default=4)
    a = ap.parse_args()

    from langchain_community.chat_models import ChatOllama
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import AnswerAccuracy

    llm = ChatOllama(model=a.judge)
    emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
        model_name="jinaai/jina-embeddings-v3",
        model_kwargs={"device": "cuda", "trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": False}))

    sheets = pd.read_excel(a.file, sheet_name=None)
    names = list(sheets) if a.sheet == "ALL" else [a.sheet]
    summary = []
    for name in names:
        df = sheets[name]
        tag = f"{name}_GroundTruth" if a.ground_truth else name
        ds = build_dataset(df, a.ground_truth)
        for t in range(1, a.trials + 1):
            print(f"===== {tag}: trial {t}/{a.trials} =====")
            res = evaluate(dataset=ds, embeddings=emb, metrics=[AnswerAccuracy()],
                           llm=llm, batch_size=a.batch_size).to_pandas()
            score_col = [c for c in res.columns if "accuracy" in c.lower()][0]
            res.to_excel(f"{a.file.rsplit('.', 1)[0]}_{tag}_trial{t}.xlsx")
            summary.append({"configuration": tag, "trial": t, "rows": len(res),
                            "n_scored": int(res[score_col].notna().sum()),
                            "mean": round(res[score_col].mean(), 4)})
            print(summary[-1])

    s = pd.DataFrame(summary)
    agg = s.groupby("configuration")["mean"].agg(["mean", "std"]).round(4)
    s.to_csv("nvidia_trials_summary.csv", index=False)
    print(s.to_string(index=False))
    print(agg)


if __name__ == "__main__":
    main()
