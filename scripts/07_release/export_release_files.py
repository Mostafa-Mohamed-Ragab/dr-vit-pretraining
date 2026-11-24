try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Builds the files released with the paper, from the outputs on Drive. CPU, a few minutes.
#   data/splits.csv              dataset, image_id, group, fold          (file names only; no images, no grades)
#   data/messidor2_groups.csv    image_id, group                          (MESSIDOR-2 is test-only)
#   data/dropped_images.csv      dataset, image_id, duplicate_group, reason
#   results/predictions/<run>/<test>.csv   dataset, image_id, p0..p4    (softmax/ordinal class probabilities per test image)
#   results/analysis_final/*.csv , results/analysis_extra/*.csv          (the tables behind the paper)
# Grades are NOT written (the dataset licences do not allow redistributing annotations); they are recovered by joining
# on image_id with each dataset's own label file. Set INCLUDE_LABELS = True only for a private copy.
import os, glob, json, shutil
import numpy as np, pandas as pd

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
OUT = os.environ.get("RELEASE_DIR", f"{ROOT}/release")
INCLUDE_LABELS = False
TAGS = ["_384_20k", "_leak_naive", "_linprobe", "_384_20k_ep30",
        "_384_20k_m3lr2.5e-5", "_384_20k_m3lr1e-4", "_384_20k_m3lr2e-4", "_384_20k_m4lr1e-4"]

os.makedirs(f"{OUT}/data", exist_ok=True)
T = pd.read_csv(f"{ROOT}/unified/final_table.csv")
T[["dataset", "image_id", "group", "fold"]].to_csv(f"{OUT}/data/splits.csv", index=False)
d = pd.read_csv(f"{ROOT}/unified/dropped_duplicates.csv").rename(columns={"dgroup": "duplicate_group", "drop_reason": "reason"})
d.to_csv(f"{OUT}/data/dropped_images.csv", index=False)
MS = pd.read_csv(f"{ROOT}/cache/messidor2_table.csv")
MS[["image_id", "group"]].to_csv(f"{OUT}/data/messidor2_groups.csv", index=False)
print(f"splits: {len(T)} images, dropped: {len(d)}, MESSIDOR-2: {len(MS)}")

n = 0
for tag in TAGS:
    for mj in sorted(glob.glob(f"{ROOT}/runs{tag}/*/metrics.json")):
        run = os.path.basename(os.path.dirname(mj))
        dst = f"{OUT}/results/predictions/runs{tag}/{run}"
        os.makedirs(dst, exist_ok=True)
        m = json.load(open(mj))
        json.dump(m, open(f"{dst}/metrics.json", "w"), indent=1)
        for f in sorted(glob.glob(f"{os.path.dirname(mj)}/preds_*.npz")):
            test = os.path.basename(f)[len("preds_"):-4]
            z = np.load(f)
            tab = MS if test == "ext_MESSIDOR2" else T
            rows = tab.iloc[z["idx"]]
            P = pd.DataFrame(z["p"], columns=[f"p{k}" for k in range(z["p"].shape[1])]).round(5)
            P.insert(0, "image_id", rows.image_id.values)
            P.insert(0, "dataset", rows.dataset.values)
            if INCLUDE_LABELS:
                P["label"] = z["y"]
            P.to_csv(f"{dst}/{test}.csv", index=False)
            n += 1
print(f"prediction files: {n}")

for sub in ["analysis_final", "analysis_extra"]:
    src = f"{ROOT}/{sub}"
    if os.path.isdir(src):
        os.makedirs(f"{OUT}/results/{sub}", exist_ok=True)
        for f in glob.glob(f"{src}/*.csv") + glob.glob(f"{src}/*.json"):
            shutil.copy(f, f"{OUT}/results/{sub}/")
print("done ->", OUT, "\nCopy release/data and release/results into the repository before the Zenodo release.")
