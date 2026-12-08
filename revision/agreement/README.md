# Reported agreement analysis

The reported RASRAG agreement coefficient is **Krippendorff’s α = 0.793**, calculated on the historical calibrated ratings with interval distance. The unchanged historical function in `calibrate_kalpha.py`, applied to `rasrag_calibrated_ratings.csv` (305 questions × three raters), gives **0.7932715013229394**.

`reported_alpha.csv` is the paper’s reported agreement table. Use it for manuscript and figure values. `provenance.json` fixes the source files and their SHA-256 hashes. The grade means, rubric distributions and paired comparisons use the original rating totals in `data/ratings_long.csv`; calibration belongs to the agreement analysis.

## Reproduction coverage

The supplied reproduction command verifies the RASRAG point estimate (α = 0.7932715013) from the saved calibrated matrix; it does not recompute confidence intervals.

The historical script supports rater-distribution calibration, clipping, rounding, a rater-standard-deviation cap and row snapping. Its presence does not establish which options produced the saved matrix. Reproduce the archived result through the wrapper, which reads the matrix without transforming it.
