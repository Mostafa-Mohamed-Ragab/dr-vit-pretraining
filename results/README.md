# results/

Filled by `scripts/07_release/export_release_files.py`:

- `predictions/runs<tag>/<model>_<protocol>_s<seed>/<test>.csv`: class probabilities (p0-p4) for every test image of every run, plus `metrics.json` (settings, per-epoch history, training time).
  Tags: `_384_20k` (main grid), `_leak_naive` (naive split), `_linprobe` (frozen-feature probes), `_384_20k_ep30` (30-epoch check), `_384_20k_m3lr*` / `_384_20k_m4lr*` (learning-rate checks).
- `analysis_final/`: `summary_final.csv`, `paired_final.csv`, `leakage_final.csv`, `probe_final.csv` (cluster bootstrap, 10,000 resamples, Holm).
- `analysis_extra/`: dataset-identity tables, duplicate label agreement, Grad-CAM border share.

Re-running `scripts/05_analysis/01_final_analysis.py` on these predictions (plus the grades) reproduces every number in the paper.
