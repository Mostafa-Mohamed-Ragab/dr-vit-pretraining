try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass
import os

# MESSIDOR-2 preparation: same preprocessing as the other 5 datasets, duplicate check against them,
# patient groups, and a SEPARATE 384 array (the existing cache is not touched).
# Output on Drive:  datasets/cache/img384_messidor2.u8  +  datasets/cache/messidor2_table.csv

import os, time, io, json
import numpy as np, pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_erosion
from concurrent.futures import ThreadPoolExecutor
import torch

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
SRC = f"{ROOT}/Messidor-2"
IMG_DIR = f"{SRC}/images/IMAGES"
SIZE = 384
WORKERS = 8
OUT_PROC = f"{ROOT}/processed_{SIZE}/Messidor2"
os.makedirs(OUT_PROC, exist_ok=True)
CACHE_DIR = f"{ROOT}/cache"
DUP_THR = 0.95          # same threshold as the main study
G, SIGMA, ERODE = 32, 2, 3

# ------------------------------------------------------------------ labels + file names
def stem(s):
    return os.path.splitext(str(s).strip())[0].lower()

gr = pd.read_csv(f"{SRC}/messidor_data.csv")
files = {stem(n): n for n in os.listdir(IMG_DIR)}
gr["key"] = gr.image_id.map(stem)
gr["file"] = gr.key.map(files)
print("grades rows:", len(gr), "| matched to a file:", int(gr.file.notna().sum()))
if gr.file.isna().any():
    raise RuntimeError(f"{int(gr.file.isna().sum())} grade rows have no image file")
n_ung = int((gr.adjudicated_gradable == 0).sum())
gr = gr[gr.adjudicated_gradable == 1].copy()
gr["label"] = gr.adjudicated_dr_grade.astype(int)
print(f"dropped {n_ung} ungradable -> {len(gr)} images")
print("grade counts:", gr.label.value_counts().sort_index().to_dict())

# ------------------------------------------------------------------ patients (left/right pairs)
pr = pd.read_csv(f"{SRC}/messidor-2.csv", sep=";")
pr.columns = [c.strip().lower() for c in pr.columns]
pair_of = {}
for pid, (l, r) in enumerate(zip(pr["left"], pr["right"])):
    pair_of[stem(l)] = pid
    pair_of[stem(r)] = pid
gr["patient"] = gr.key.map(pair_of)
print("images with a patient id:", int(gr.patient.notna().sum()), "of", len(gr))
if gr.patient.isna().any():
    raise RuntimeError("some images are not in messidor-2.csv: check the name format printed below\n"
                       + str(pr.head()) + "\n" + str(gr[gr.patient.isna()].key.head().tolist()))
gr["group"] = gr.patient.astype(int)
gr = gr.reset_index(drop=True)

# ------------------------------------------------------------------ same preprocessing as the main study
def process(path):
    img = Image.open(path).convert("RGB")
    a = np.asarray(img)
    m = a.max(axis=2) > 10
    rows = np.where(m.mean(axis=1) > 0.02)[0]
    cols = np.where(m.mean(axis=0) > 0.02)[0]
    if len(rows) < 20 or len(cols) < 20:
        r0, r1, c0, c1 = 0, a.shape[0] - 1, 0, a.shape[1] - 1
    else:
        r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    a = a[r0:r1 + 1, c0:c1 + 1]
    s = max(a.shape[0], a.shape[1])
    canvas = np.zeros((s, s, 3), dtype=np.uint8)
    y0 = (s - a.shape[0]) // 2
    x0 = (s - a.shape[1]) // 2
    canvas[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    out = Image.fromarray(canvas).resize((SIZE, SIZE), Image.BILINEAR)
    return out, float((np.asarray(out).max(axis=2) > 10).mean())


def work(i):
    r = gr.iloc[i]
    dst = f"{OUT_PROC}/{r.key}.jpg"
    try:
        if not os.path.exists(dst):
            out, fill = process(f"{IMG_DIR}/{r.file}")
            out.save(dst, quality=95)
        else:
            fill = float((np.asarray(Image.open(dst).convert("RGB")).max(axis=2) > 10).mean())
        return i, dst, fill
    except Exception as e:
        return i, None, -1.0

t0 = time.time()
res = []
with ThreadPoolExecutor(WORKERS) as ex:
    for k, r in enumerate(ex.map(work, range(len(gr))), 1):
        res.append(r)
        if k % 500 == 0:
            print(f"{k}/{len(gr)}  {time.time() - t0:.0f}s")
res.sort()
gr["proc_path"] = [r[1] for r in res]
gr["fill"] = [r[2] for r in res]
bad = gr.proc_path.isna().sum()
if bad:
    raise RuntimeError(f"{bad} images failed to process: run the cell again")
print("fill (fraction non-black):", gr.fill.describe()[["min", "25%", "50%", "max"]].round(2).to_dict())

# ------------------------------------------------------------------ duplicate check against the 5 datasets (same fingerprint)
_yy, _xx = np.mgrid[-ERODE:ERODE + 1, -ERODE:ERODE + 1]
_st = (_yy ** 2 + _xx ** 2) <= ERODE ** 2

def fingerprint(path):
    a = np.asarray(Image.open(path).convert("RGB").resize((G, G), Image.BILINEAR)).astype(np.float32) / 255.0
    g = a[:, :, 1]
    mask = binary_erosion(a.max(axis=2) > 0.06, structure=_st)
    if mask.sum() < 20:
        return np.zeros(G * G, np.float32)
    hp = np.where(mask, g - gaussian_filter(g, SIGMA), 0.0)
    hp[mask] -= hp[mask].mean()
    n = np.linalg.norm(hp)
    return (hp / n).astype(np.float32).ravel() if n > 1e-8 else np.zeros(G * G, np.float32)

with ThreadPoolExecutor(WORKERS) as ex:
    VM = np.stack(list(ex.map(fingerprint, gr.proc_path)))
z = np.load(f"{ROOT}/processed_{SIZE}/fingerprints_g{G}.npz", allow_pickle=True)
V5, ids5 = z["V"], list(z["ids"])
print("fingerprints:", VM.shape, "vs", V5.shape)

dev = "cuda" if torch.cuda.is_available() else "cpu"
A = torch.tensor(VM, device=dev)
B = torch.tensor(V5, device=dev)
best = np.zeros(len(gr), dtype=np.float32)
arg = np.zeros(len(gr), dtype=int)
for s in range(0, len(gr), 256):
    c = A[s:s + 256] @ B.T
    v, a_ = c.max(dim=1)
    best[s:s + 256] = v.cpu().numpy()
    arg[s:s + 256] = a_.cpu().numpy()
gr["dup_cos"] = best
gr["dup_with"] = [ids5[j] for j in arg]
print("max cosine to any image of the 5 datasets: thresholds")
for t in [0.80, 0.85, 0.90, 0.93, 0.95, 0.97]:
    print(f"  >= {t}: {int((best >= t).sum())}")
dup = gr[gr.dup_cos >= DUP_THR]
print(f"cross-dataset duplicates at {DUP_THR}: {len(dup)}")
if len(dup):
    print(dup[["key", "label", "dup_cos", "dup_with"]].head(15).to_string())
gr["dup_flag"] = gr.dup_cos >= DUP_THR
# within MESSIDOR-2 (different eyes should not match; matches would be duplicates)
C = (A @ A.T).cpu().numpy()
np.fill_diagonal(C, 0)
ii, jj = np.where(np.triu(C >= DUP_THR))
print(f"within-MESSIDOR-2 pairs at {DUP_THR}: {len(ii)}")
gr["dup_within"] = False
for i, j in zip(ii, jj):
    gr.loc[[i, j], "dup_within"] = True

# ------------------------------------------------------------------ final test set
keep = ~gr.dup_flag
K = gr[keep].reset_index(drop=True)
print(f"\nMESSIDOR-2 test set: {len(K)} images, {K.group.nunique()} patients")
print("label counts:", K.label.value_counts().sort_index().to_dict())
print("referable (>=2):", int((K.label >= 2).sum()), f"({(K.label >= 2).mean():.1%})")

N = len(K)
arr_path = f"{CACHE_DIR}/img{SIZE}_messidor2.u8"
arr = np.memmap(arr_path, dtype=np.uint8, mode="w+", shape=(N, SIZE, SIZE, 3))
for i, p in enumerate(K.proc_path):
    arr[i] = np.asarray(Image.open(p).convert("RGB"))
arr.flush()
K["dataset"] = "MESSIDOR2"
K["image_id"] = K.key
K["fold"] = -1
K[["dataset", "image_id", "proc_path", "label", "group", "fold", "dup_cos", "dup_within"]].to_csv(f"{CACHE_DIR}/messidor2_table.csv", index=False)
json.dump({"n_images": int(N), "n_patients": int(K.group.nunique()), "dropped_ungradable": n_ung,
           "dropped_cross_dup": int(gr.dup_flag.sum()), "dup_thr": DUP_THR,
           "grade_counts": {int(k): int(v) for k, v in K.label.value_counts().sort_index().items()},
           "source": "MESSIDOR-2 images (Decenciere 2014), ICDR grades from Krause 2018 (adjudicated)"},
          open(f"{CACHE_DIR}/messidor2_report.json", "w"), indent=1)
print("saved:", arr_path, "|", f"{CACHE_DIR}/messidor2_table.csv")
print("sanity: mean pixel of 5 images:", [round(float(arr[i].mean()), 1) for i in range(0, N, max(1, N // 5))][:5])
