# JMAI R1 revision snapshot — v1.5-JMAI

This snapshot adds the post-evaluation Q022 clarification, revised analysis data and scripts, and the source review to the code fixes and Q127 correction already in the repository. It records the revision materials as of 8 December 2026, including the author-confirmed GPT-4o snapshot and G1’s check of all 45 Table S4 classifications. Benchmark data, stored model outputs, anonymized ratings, implementation and evaluation code, and revision-analysis materials are publicly available in this snapshot. The agreement analysis uses the paper’s historical calibrated ratings and reports RASRAG α = 0.793.

## Contents and provenance

| Path | Contents |
| --- | --- |
| `../JMIA.xlsx` | Benchmark, stored model responses, blinded evaluation and historical grades. Q127's question is corrected in `QA_for_surgeons`; Q022's clarification is a separate column in `BenchMark`. |
| `data/ratings_long.csv` | Available anonymized rating snapshot: 305 questions × four systems × three graders (G1–G3), 3,660 totals. Exported from the study's agreement worksheet; original evaluated question wording retained. |
| `data/procedure_groups.csv` | Chapter-to-procedure mapping used by both bootstrap scripts and Table S1. |
| `results/table_S6_bootstrap_intervals.csv` | Primary question-bootstrap and 30-procedure sensitivity intervals for the eight reported comparisons. |
| `data/response_length_per_question.csv` | Word counts for the stored responses, in the same 305-question order as the ratings. |
| `data/nvidia_inputs/` | Question, reference and stored response used for each November 2026 re-judging configuration. One CSV per configuration, exported from the archived input workbook without changing values. |
| `data/nvidia_trials/` | Item-level Answer Accuracy scores for five trials per configuration. Question order is checked against the corresponding input CSV. |
| `data/fig9_inputs/`, `data/fig9_trials/` | Stored Figure 9 responses, per-question latency, original inclusion flags, and corrected-judge scores for κmax 1–30 (58 answered questions per setting, one judge trial). |
| `agreement/` | Historical source, calibrated RASRAG matrix, paper agreement table and reproduction provenance. |
| `results/` | Saved analysis tables from the revision. Trial summaries report the mean and sample SD of trial means. |
| `source_review/` | Evidence and source locators for the 45 questions with absolute mean-grade difference ≥3, plus paired exclusion sensitivity analyses. Classification is AI-assisted; G1, a surgeon who was also a grader, checked all 45 classifications and agreed (8 December 2026). |
| `scripts/` | Analysis scripts; no model calls are needed to reproduce summaries from the supplied scores. |
| `configuration.md` | Settings recorded in the manuscript and released code, with provenance limits. |
| `manifest.sha256` | Checksums for the files in this revision package (excluding the manifest itself and generated reproduction outputs), plus the root benchmark and evaluation/retrieval code. |

For the three 303-item NVIDIA configurations (GPT-4o, Linq-Embed-Mistral and RASRAG+Mistral-7B), the stored inputs preserve the originally judged response version and exclude Q123/Q127. The other primary configurations contain 305 items; the second-book set contains 50. Trial files retain question and score; the corresponding input CSV stores the response and reference once. These inputs preserve evaluated wording, including Q127's historical mismatch. Use row order within each configuration, not question text alone, as an item key: Q123 and Q127 share a question in the evaluated data. For the 305-item configurations, row 1 is Q001 and row 305 is Q305.

The cookbook, plants and safety rows are outside this re-judging package. The original threshold-sweep QA responses, corrected scores and timing summary are included; see [the threshold evaluation](threshold/README.md). The existing root `ras_qa_rag_eval.xlsx` and `eval/` files remain available for the original RAGAS and NVIDIA analyses. Full textbook corpora and retrieved passages are not included.

## Reproduce the revised analyses

From this directory, using Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python scripts/04_surgeon_stats.py data/ratings_long.csv --out reproduced/surgeon
python scripts/12_reported_agreement.py --out reproduced/agreement
python scripts/10_nvidia_rejudged.py --out reproduced/nvidia
python scripts/11_figure9_rejudged.py --out reproduced/fig9
python scripts/reference_mismatch_sensitivity.py
python scripts/05_automated_eval_checks.py ragas ../ras_qa_rag_eval.xlsx --expected-n 303 --out reproduced/ragas
```

For answer-length analyses, copy `data/ratings_long.csv` and `data/response_length_per_question.csv` into a new output directory, then run `python scripts/08_length_and_disagreements.py --dir <that-directory>`. Its review-set CSV contains empty classification fields for a fresh review; the completed source review, checked by G1, is in `source_review/Table_S4_evidence.csv`. The 178-item any-rater and 100-item majority-category diagnostic sets differ from the manuscript's 45-item absolute-difference set.

Paired differences use 10,000 bootstrap resamples with seed 2026. Agreement is a separate historical calibrated-score analysis, documented in `agreement/README.md`. Procedure bootstraps and the descriptive distribution both use the 30 procedures in Table S1. Lung chapters 17, 18A and 18B form one procedure; `data/procedure_groups.csv` records the mapping from the original chapter labels.

## Reported agreement result

**RASRAG’s Krippendorff α is 0.793**, with the paper’s reported 95% CI of 0.715–0.865. The historical code and saved calibrated matrix reproduce the point estimate as 0.7932715013. `agreement/reported_alpha.csv` contains the paper’s agreement table; `scripts/12_reported_agreement.py` verifies the RASRAG point estimate. The scope of verification and historical preprocessing/CI provenance are documented in [agreement/README.md](agreement/README.md).

The original totals remain the inputs for grade means, rubric distributions and paired comparisons. G1 checked the AI-assisted source review and agreed with all 45 classifications; item-specific clinical notes are recorded per item. Excluding Q127 gives a paired difference of 0.419; excluding Q074, Q103 and Q127 gives 0.386. These sensitivity analyses retain the original grades.

## Historical configuration provenance

Historical model checkpoint revisions and some run-specific settings were not recorded. The released retrieval defaults identify the code in this tag; they do not establish which settings produced every earlier answer. See `configuration.md` for the recorded settings and exceptions.

## Validation of this snapshot

The packaged surgeon-statistics, corrected NVIDIA summary, Figure 9 summary and reference-mismatch sensitivity scripts were run on the supplied inputs. Their saved numerical tables match the corresponding revision outputs. The original Q022 question, all historical responses and grades, and every other pre-existing benchmark cell are preserved relative to the parent revision. Q022 adds only its clarification header and text.

## Procedure-level sensitivity analysis

The primary surgeon comparison remains RASRAG − reference = 0.43 points (95% question-bootstrap CI 0.18–0.67). Using the same 30-procedure grouping as Table S1, the procedure-level sensitivity interval is −0.02–0.84. It includes zero, indicating greater uncertainty after accounting for procedure grouping. Both the surgeon-grade and NVIDIA-score analyses use this grouping. The source ratings, model outputs, point estimates and reported agreement are unchanged. `results/bootstrap_metadata.json` records the resampling settings and validation.

## Corrected Figure 8

All 300 original threshold configurations were re-judged with the corrected scoring script. Figure 8 summarizes 60 questions per configuration after excluding the known Q127 mismatched duplicate reference, with all stored responses retained regardless of context availability. See [protocol and reproduction commands](threshold/README.md), [configuration results](results/threshold_configurations.csv), and [Figure 8](figures/Figure8.pdf). This update changes the threshold accuracy analysis; the primary comparisons and surgeon ratings are unchanged.
