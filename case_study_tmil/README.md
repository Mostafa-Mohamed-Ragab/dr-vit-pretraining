# Case study: re-evaluating a published APTOS model on deduplicated data

Code for the case study in the paper (Methods, "Case study: re-evaluating a published APTOS model"; Results, Section 3.7; Tables 5 and 6; Additional file 1, Figure S23).

TMIL (Yang et al., IEEE Access 2024, https://doi.org/10.1109/ACCESS.2024.3351473) reports 85.6% accuracy for five-grade DR classification on APTOS 2019 with a random image-level split. We

1. cleaned APTOS 2019 with the duplicate detection of this repository and split it by duplicate group with TMIL's ratios,
2. measured how many test images of a TMIL-style random split have a near-identical copy in training,
3. retrained TMILv4 with the authors' released code and the settings reported in their paper on the deduplicated data (five repeats),
4. used RETFound-DINOv2 (M5 of the paper) as the tile encoder within TMIL's design (M5-MIL, two seeds), and compared it with TMILv4 over the same two seeds.

## Results

| Model | Runs | ACC | AUC | Kappa | Sen |
|---|---|---|---|---|---|
| TMILv4 (reported, random split) | 5 | 85.6 ± 1.4 | 95.6 ± 0.7 | 90.7 ± 0.6 | 73.7 ± 1.6 |
| TMILv4 (ours, deduplicated data) | 5 | 84.9 ± 1.1 | 87.6 ± 0.6 | 91.7 ± 1.1 | 68.2 ± 3.3 |
| TMILv4, seeds 1–2 | 2 | 84.5 ± 1.6 | 87.0 ± 0.3 | 91.9 ± 2.2 | 67.9 ± 6.0 |
| M5-MIL, seeds 1–2 | 2 | 85.0 ± 0.6 | 88.9 ± 1.3 | 92.3 ± 0.2 | 64.9 ± 2.4 |

Mean ± SD over runs, %. Test set: 349 deduplicated APTOS images. Per-run values: `results/per_run_test_metrics.csv`. Split lists: `data/splits.csv` (image, duplicate group, train/val/test), `data/dropped.csv` (dropped images and reason) and `data/dup_pairs.csv` (pairs at cosine ≥ 0.95).

Cleaning: 148 image pairs at fingerprint cosine ≥ 0.95 (43 with different grades); 176 images dropped (97 extra copies with the same grade, 79 copies with conflicting grades); 3,486 images kept (2,509 training, 628 validation, 349 test). In a random image-level split drawn like TMIL's (seed 42), 34 of 366 test images (9.3%) had a near-identical copy in training or validation, 10 of them with a different grade.

## Scripts

Each script is a standalone Google Colab cell (paste it into a cell, or run it with `python`). Data and results are read from and written to `ROOT` (default `/content/drive/MyDrive/datasets`).

| Step | Script | Hardware, time | Output |
|---|---|---|---|
| 1 | `01_aptos_clean_split.py` | CPU, ~15 min | `APTOS_clean/{train,val,test}/<grade>/`, `splits.csv`, `dropped.csv`, `dup_pairs.csv`, `report.txt`, `dup_pairs_sheet.jpg` |
| 2 | `02_run_tmil_clean.py` | NVIDIA L4, ~6.5 h per repeat | `APTOS_clean_results/TMILv4/TMILv4_clean_<k>/` |
| 3 | `03_train_m5_mil.py` | NVIDIA A100 40 GB, ~8 h per seed | `APTOS_clean_results/RETFound-MIL_ViT-L_896_e110/seed<k>/` |
| 4 | `04_eval_same_seeds.py` | A100, ~30 min | `APTOS_clean_results/final_comparison_mil_seeds12/` |
| 5 | `05_export_split_lists.py` | CPU, seconds | the lists in `data/` (file names only, no grades) |

Input for step 1: either `unified/aptos.csv` of this repository's pipeline or the Kaggle files (`aptos2019/train.csv` and `train_images/`).

**TMIL code.** Step 2 clones https://github.com/CNMaxYang/TMIL at run time and applies a small compatibility patch (current timm and pandas versions, one GPU, reading the deduplicated folders, seeds set from the repeat number, test metrics written to JSON, resume after a disconnect). The model, training recipe and metrics are not changed; label smoothing is set to 0.05 as stated in the TMIL paper (the released code uses 0.1). TMIL's code is not redistributed here.

**M5-MIL.** Step 3 needs the gated RETFound-DINOv2 weights (`YukunZhou/RETFound_dinov2_meh` on Hugging Face; accept the terms first) and a Colab secret named `HF_TOKEN` with notebook access. The token is read from the secret and never printed or stored.

Every training script skips finished runs and resumes an interrupted run from its last checkpoint.

## Licence

Code: MIT (see `LICENSE` in the repository root). APTOS 2019 images and grades are not included and keep their Kaggle terms (non-commercial research); the split lists contain image file names only.
