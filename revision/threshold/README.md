# Corrected threshold-sweep evaluation

The original 300 step-2 threshold configurations were recovered and their stored responses re-judged with the corrected first-word handling, RAGAS 0.2.15 AnswerAccuracy, gemma3:27b-it-fp16 and Ollama 0.40.16. One trial was run per configuration on two NVIDIA A100 40 GB GPUs. No responses were regenerated.

The archive contains 18,111 question/reference/response records: 60 unique question texts in every configuration, with an extra mismatched Q127 reference in 111 configurations. Every record was scored. The Figure 8 analysis excludes those 111 mismatched duplicates, retaining 60 correctly paired questions per configuration (18,000 records). Responses without retrieved context are included. The configuration summary also reports means with all original records retained. Unparseable scores, if any, were retried separately and recorded in `missing_score_retries.json`.

Figure 8 shows the mean and sample SD of configuration means at each threshold value. Other thresholds and question samples vary across configurations, so these marginal summaries do not isolate causal threshold effects or identify an optimal setting. Figure 7's original timing summary is preserved separately. Retrieved textbook passages are not redistributed.

From the repository root, reproduce the summaries and plot without model calls:

```bash
python revision/scripts/13_threshold_rejudged.py --inputs revision/data/threshold_inputs.csv --outputs revision/data/threshold_trials --outdir /tmp/jmai-threshold-summary
python revision/scripts/14_plot_figure8.py /tmp/jmai-threshold-summary/threshold_marginal_summary.csv /tmp/jmai-threshold-summary/Figure8
```

To repeat judging, group `threshold_inputs.csv` by `configuration` and write the `Question`, `Answer_Surgeon` and `Answer_Model` columns to an Excel worksheet per configuration. Run `rejudge_driver.py --inputs INPUT.xlsx --outdir OUTPUT --trials 1` against an Ollama server hosting the specified judge. The corrected evaluator preserves response content words.
