# Recorded configuration and provenance

This table transcribes the revision manuscript settings and identifies the released code paths. Manuscript-reported hardware and dates are not independently reconstructed from execution logs. Exact historical checkpoint hashes are unavailable.

| Component | Setting | Evidence/location |
| --- | --- | --- |
| Code revision | Tag v1.3-JMAI; use git rev-parse v1.3-JMAI^{commit} to obtain its full commit ID | Repository tag |
| Benchmark | 305 evaluation items; Q127 original question restored in QA_for_surgeons; Q022 post-evaluation clarification in BenchMark. The original benchmark stores chapter labels; detailed locators are supplied for the source-review cases. | JMIA.xlsx; source_review/Table_S4_evidence.csv |
| Source textbook | Ref. (29), online edition on AccessSurgery (McGraw Hill, 2023), chapters accessed 13 September 2024; 30 procedure chapters indexed as published; passages not redistributed | Section 2.1 |
| Text units | RecursiveCharacterTextSplitter (langchain-text-splitters 0.3.6); STU 1,000 and BTU 10,000 characters, overlap 1 character; text split page by page | Manuscript Section 2.1; chunking source is not included in this tag |
| Keyword extraction | KeyBERT 0.9.0 with all-mpnet-base-v2; single words, English stop words removed, MMR and MaxSum off, top_n = max(3, ⌊w/2⌋) for a query of w words | RAG/RASRAG.py |
| Reranker | RankLLaMA, castorini/rankllama-v1-7b-lora-passage (LoRA on meta-llama/Llama-2-7b-hf), merged, float16 | RAG/RASRAG.py |
| Relevance thresholds | Released defaults: τB_def = 6, τB_cand = 0.7, τS_def = 5, τS_cand = 4, τS_uncertain = 2.5 | RAG/RASRAG.py; historical-run provenance discussed below |
| Exploration cap | Released default κmax = 28; the _st15 label denotes 15 in the manuscript, but its run configuration is not archived here | RAG/RASRAG.py (stubborness) |
| Context passed to the generator | Top 5 passages, concatenated in rank order | RAG/RASRAG.py |
| RASRAG prompt | System: “Answer the following query based on the provided text if useful, answer as if you were the one knowing and you were not reading an answer.” User: “{context} Query: {query} Answer:” | RAG/RASRAG.py |
| RASRAG generation | Hugging Face transformers text-generation pipeline, bfloat16; max_new_tokens = 256, temperature = 0.2, repetition_penalty = 1.1 | RAG/RASRAG.py |
| Open-weight generators | Hugging Face checkpoints named as in Table 1 (e.g., mistralai/Mistral-7B-Instruct-v0.3, google/medgemma-4b-it); checkpoint revisions not recorded (latest at the run date) | Table 1 |
| API generators | Manuscript records gpt-5 and gemini-2.5-pro, provider defaults, August–September 2025. GPT-4o baseline: gpt-4o-2024-11-20, confirmed by the authors on 8 December 2026; exact inference date not recorded. | Manuscript Section 2.5 and Table S2; author confirmation during revision |
| Embedding baselines | Linq-AI-Research/Linq-Embed-Mistral, intfloat/multilingual-e5-large-instruct, jinaai/jina-embeddings-v3; cosine similarity, top 5 passages; generator Llama-3.2-1B-Instruct | RAG/trad_cos_sim.py; RAG/embedding.py |
| Baseline prompt and generation | “Answer the following query based on the provided text. Do not explain, just answer: {context} Query: {query} Answer:”; max_new_tokens = 75, temperature = 0.1, sampling on | RAG/trad_cos_sim.py |
| RAGAS metrics | RAGAS 0.2.15: LLMContextPrecisionWithReference, LLMContextRecall, Faithfulness, ResponseRelevancy, SemanticSimilarity (embeddings: jina-embeddings-v3); one evaluation per configuration | eval/evaluation_RAG_ragas.py |
| Judge model | Gemma3-27B (gemma3:27b-it-fp16) served with Ollama (Python client 0.4.8, server 0.6.8), August–September 2025; temperature set by RAGAS (10⁻⁸; 0.1 for Answer Accuracy); no output-token limit | Section 2.5 |
| NVIDIA Answer Accuracy | RAGAS AnswerAccuracy, five trials on the same stored responses; surgical benchmark and second textbook re-judged with the corrected script in November 2026 (Ollama server 0.40.16); additional sources judged with gemma3:27b-it-q8_0 | eval/evaluation_RAG_nvidia.py; Section 2.5 |
| Surgeon evaluation | Three independent graders (G1–G3), who did not take part in question development or reference-answer validation; four anonymized responses per question in random order; question and chapter name shown, no source passage during grading; 0–10 total score | JMIA.xlsx; Section 2.5 |
| Generation hardware and timing | One AMD EPYC 7742 and one NVIDIA A100 (40 GB); 32–72B generators on four A100 (40 GB); questions run sequentially; timer started after model loading | Section 2.5 |
| Evaluation hardware | One AMD EPYC 7742 and two NVIDIA A100 (40 GB) | Section 2.5 |
| Main software versions | torch 2.6.0; transformers 4.51.3 and peft 0.15.2 (evaluation); sentence-transformers 3.4.1 (retrieval) and 4.1.0 (evaluation) | RAG/ and eval/requirements.txt |
| Run dates | RASRAG+Mistral-7B responses for the surgeon evaluation, May 2025; sensitivity analyses, August–December 2025 | Section 2.3 |

## Historical differences

The May 2025 local retrieval source has BTU definitive threshold 6.5, STU uncertain threshold 2.0 and cap 20, while the released code has 6, 2.5 and 28. The available artifacts do not resolve which version produced every May 2025 answer. The Figure 9 sweep used thresholds 4/2/6/4/2 and κmax 1–30. The recovered original step-2 threshold-sweep responses and corrected Figure 8 scores are included in `data/threshold_inputs.csv` and `data/threshold_trials/`; `threshold/` documents their provenance.

The November 2026 re-judging used the corrected first-word handling, RAGAS 0.2.15 AnswerAccuracy, gemma3:27b-it-fp16 and Ollama server 0.40.16. The fixed evaluator is in `../eval/evaluation_RAG_nvidia.py`. Table 2 configurations have five trials; Figure 9 has one per setting. The December 2026 threshold correction re-judged all 300 original configurations with the same corrected evaluator and judge, one trial per configuration; no responses were regenerated. See `threshold/README.md`.

## Reported agreement analysis

The paper reports interval Krippendorff alpha on historical calibrated scores. The RASRAG point estimate is 0.793, reproduced from the archived matrix and historical function in `agreement/`. The original totals are used for grade distributions and paired comparisons. See `agreement/README.md` for reproduction coverage.

## Paired bootstrap grouping

The primary analysis resamples questions; the sensitivity analysis resamples the 30 Table S1 procedures and then questions within each sampled procedure. The three lung-lobectomy chapters (17, 18A and 18B) are one group. Each resampled question retains paired system scores and, for surgeon grades, all three ratings. Both analyses use 10,000 resamples with seed 2026. `data/procedure_groups.csv` fixes the mapping.
