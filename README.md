# Retinal versus general pretraining for DR grading

Code for the paper

> Ragab MM, Sarhan AM, Elshenawwy NM, Elkholy AM. **Deep Learning with Vision Transformers for Diabetic Retinopathy Grading from Fundus Images: A Controlled Cross-Dataset Comparison of Retinal Foundation Models and General Pretraining.** Submitted to *BMC Medical Imaging*, 2026.

Six ViT backbones are fine-tuned for five-grade DR grading under one recipe and one training-image budget (20,000 images, 10 epochs, 3 seeds). They are tested on five datasets (EyePACS, APTOS 2019, DDR, DeepDRiD, IDRiD) and on MESSIDOR-2, which is never used for training. All splits are grouped by patient and by near-duplicate image.

| ID | Backbone | Pretraining | timm / weights |
|---|---|---|---|
| M1 | DeiT-B/16 | ImageNet-1k, supervised | `deit_base_patch16_224.fb_in1k` |
| M2 | ViT-B/14 | DINOv2 (LVD-142M) | `vit_base_patch14_dinov2.lvd142m`, 378 px |
| M3 | ViT-L/16 | RETFound-MAE (MEH-MIDAS + Kaggle EyePACS; from ImageNet MAE) | `YukunZhou/RETFound_mae_natureCFP` (gated) |
| M4 | ViT-L/16 | ImageNet MAE | `vit_large_patch16_224.mae` |
| M5 | ViT-L/14 | RETFound-DINOv2 (MEH-AlzEye; from DINOv2) | `YukunZhou/RETFound_dinov2_meh` (gated), 378 px |
| M6 | ViT-L/16 | RETFound-MAE (MEH-AlzEye; from ImageNet MAE) | `YukunZhou/RETFound_mae_meh` (gated) |

Protocol A trains on EyePACS and tests on the other datasets. Protocol B (M1-M4) pools four datasets and holds out the fifth. MESSIDOR-2 predictions of the Protocol B runs exist for seeds 1 and 2 only, so those results are means over two seeds.

## What is and is not in this repository

- **Included:** all code, the split and duplicate lists (file names only), per-image predictions of every run (class probabilities), and the analysis tables behind every number in the paper.
- **Not included:** images, grades and fine-tuned model weights (available from the corresponding author on reasonable request where they were kept; several derive from RETFound weights under CC BY-NC 4.0). The datasets have to be downloaded from their providers under their own terms (EyePACS: Kaggle competition terms; APTOS 2019: Kaggle, non-commercial research; DDR: CC BY-NC-SA 4.0; DeepDRiD: CC BY-SA 4.0; IDRiD: CC BY 4.0; MESSIDOR-2: ADCIS licence agreement). The RETFound checkpoints are gated on Hugging Face (CC BY-NC 4.0); accept the terms on each model page first.

## Setup

The scripts were written as Google Colab cells (Colab Pro+, one NVIDIA L4, 24 GB). Each one is a standalone `.py` file: paste it into a cell, or run it with `python`. On Colab they mount Google Drive; elsewhere set the data folder:

```bash
pip install -r requirements.txt
export ROOT=/path/to/datasets        # default: /content/drive/MyDrive/datasets
```

Gated weights are downloaded with a Hugging Face read token typed at a prompt (`getpass`). The token is never written to disk. Do not paste tokens into the scripts.

Expected folder layout under `ROOT`:

```
unified/{eyepacs,aptos,ddr,deepdrid,idrid}.csv   # input: one row per image (see below)
processed_384/       # written by 01_preprocess
unified/final_table.csv, dropped_duplicates.csv   # written by 02_dedupe_groups_folds
cache/               # uint8 image arrays for training (about 23 GB)
weights/             # RETFound checkpoints (RETFound_cfp.pth, RETFound_dinov2_meh.pth, RETFound_mae_meh.pth)
runs_384_20k/ ...    # one folder per run: metrics.json, preds_*.npz, best_weights_fp16.pt
analysis_final/, analysis_extra/, figures/
```

Each `unified/<dataset>.csv` has the columns `dataset, image_id, path, label, orig_split, patient, quality, source`. `label` is the 0-4 ICDR grade, `patient` is the patient identifier where the dataset provides one (otherwise empty), and `path` is the original image file.

## Run order

| Step | Script | GPU time (L4) | Output | Paper |
|---|---|---|---|---|
| 1 | `01_data/01_preprocess.py` | CPU, ~1-2 h | crop retina, pad square, 384 px JPEG | Methods: Preprocessing |
| 2 | `01_data/02_dedupe_groups_folds.py` | ~10 min | near-duplicate removal, patient/duplicate groups, 5 grouped folds | Methods: Leakage control; Fig. 3 |
| 3 | `01_data/03_build_cache.py` | CPU | training cache | – |
| 4 | `01_data/04_messidor2_prepare.py` | ~10 min | MESSIDOR-2 test array, duplicate check | Methods: External test |
| 5 | `02_weights/01_setup_M5_retfound_dinov2.py`, `02_setup_M6_retfound_mae_meh.py` | minutes | download + load check | – |
| 6 | `03_train/01_train_main_M1-M4.py` | ~117 h | protocols A and B, M1-M4, seeds 0-2 | Results: main tables |
| 7 | `03_train/02_train_M5.py`, `03_train_M6.py` | ~13 h + ~7.5 h | protocol A, seeds 0-2 | Results |
| 8 | `03_train/04_train_naive_split.py` | ~2.5 h | M1, ungrouped split | Results: leakage |
| 9 | `03_train/05a-05d_lr_check_*.py` | ~2 h each | learning-rate checks (M3, M4) | Robustness |
| 10 | `03_train/06_train_30_epochs_M3_M4.py` | ~12 h | 30-epoch check | Robustness |
| 11 | `04_probes/01_linear_probe_M1-M4.py`, `02_linear_probe_M5.py`, `03_linear_probe_M6_and_dataset_identity.py` | ~1.5 h | frozen-feature probes; dataset-identity probes, image-statistics baseline, untrained control, masked control | Results: probes, dataset identity |
| 12 | `05_analysis/01_final_analysis.py` | GPU or CPU | cluster bootstrap (10,000), paired differences, Holm | all reported CIs and p-values |
| 13 | `05_analysis/02_duplicate_label_agreement.py`, `03_lr_check_compare.py`, `04_30_epoch_compare.py`, `05_training_times.py` | CPU | supplementary tables | Supplement; Table of training time |
| 14 | `06_figures/01`-`06` | CPU (06: GPU) | all figures, 300 dpi PNG/PDF/TIFF | Figures 1-12, S1-S22 (S23: `case_study_tmil/01`) |
| 15 | `07_release/export_release_files.py` | CPU | `data/` and `results/` of this repository | Data availability |
| 16 | `case_study_tmil/01`-`05` | CPU, L4 and A100 | case study on a published APTOS model | Methods: Case study; Results 3.7; Tables 5-6; Figure S23 |

Every training script skips finished runs and resumes from its last checkpoint, so it can be re-run after a Colab disconnect.

## Case study: a published APTOS model on deduplicated data

`case_study_tmil/` re-evaluates TMIL (Yang et al., IEEE Access 2024), which reports 85.6% accuracy on APTOS 2019 with a random image-level split, on APTOS 2019 cleaned with the duplicate detection of this repository, and compares it with RETFound-DINOv2 (M5) used as TMIL's tile encoder (M5-MIL). It covers the case study in the Methods, Section 3.7 and Tables 5 and 6 of the paper, and Figure S23 of Additional file 1. Scripts, per-run results and split lists (file names only) are in that folder; see its README.

## Reproducing the numbers without retraining

`results/predictions/` holds the class probabilities of every run for every test image. Add the grades from each dataset's own label file (join on `image_id`), place the predictions back as `runs<tag>/<run>/preds_<test>.npz`, or adapt the loader in `05_analysis/01_final_analysis.py`, then run it.

## Citation

See `CITATION.cff`. Archived on Zenodo: https://doi.org/10.5281/zenodo.24501710 (all versions; resolves to the latest).

## Contact

Mostafa M. Ragab (corresponding author), mostafa.m.ragab@f-eng.tanta.edu.eg. Questions and bug reports: GitHub issues on this repository.

## Licence

Code: MIT (see `LICENSE`). The licence covers the code only; datasets and pretrained weights keep their own licences.
