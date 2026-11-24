# results/

- `predictions_zip/`: per-image predictions of every run. Unzip all files here to get
  `predictions/runs<tag>/<model>_<protocol>_s<seed>/<test>.csv` (class probabilities p0-p4 per test image) and `metrics.json` per run.
  `predictions_main_M*.zip` = main grid (tag `_384_20k`), one file per model; `predictions_checks_probes_naive.zip` = frozen-feature probes
  (`_linprobe`), naive split (`_leak_naive`), 30-epoch check (`_384_20k_ep30`) and learning-rate checks (`_384_20k_m3lr*`, `_384_20k_m4lr*`).
- `analysis_final/`: summary, paired comparisons, leakage and probe tables (cluster bootstrap, 10,000 resamples, Holm).
- `analysis_extra/`: dataset-identity tables, duplicate label agreement, Grad-CAM border share.
