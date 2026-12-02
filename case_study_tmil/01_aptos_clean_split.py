try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# APTOS 2019: the same cleaning and grouped split as in our paper, written in the folder layout that the TMIL code reads.
#   1. crop the black border (same crop as our paper), keep the original resolution (TMIL resizes to 896 x 896 itself)
#   2. near-duplicate fingerprint (32x32 green channel, high-pass, circular mask) and all-pairs cosine
#   3. cosine >= 0.95 = same image: labels agree -> keep one copy; labels disagree -> drop all copies; near-black -> drop
#   4. split by duplicate group with the TMIL ratios: 10% test, then 80% train / 20% validation of the rest
#   5. also measures the leakage of a random image-level split like the one TMIL used (same ratios, seed 42)
# Output: OUT/train/<grade>/*.jpg, OUT/val/<grade>/*.jpg, OUT/test/<grade>/*.jpg, plus splits.csv, dropped.csv, dup_pairs.csv,
#         report.txt and dup_pairs_sheet.jpg (look at it to confirm the 0.95 threshold). CPU only, about 10-20 min on Colab.
import os, glob, json, time
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, binary_erosion
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
# Input: either our unified table (columns path, label) or the Kaggle files (train.csv with id_code, diagnosis + train_images/)
UNIFIED = f"{ROOT}/unified/aptos.csv"
KAGGLE_DIR = os.environ.get("APTOS_DIR", f"{ROOT}/aptos2019")
OUT = os.environ.get("OUT", f"{ROOT}/APTOS_clean")
LOCAL_OUT = "/content/APTOS_clean"     # images are also written here (fast local disk for training); set None to skip

DUP_THR = 0.95          # as in the paper
MAX_SIDE = 1792         # saved crops are capped at 2 x 896 on the long side (TMIL resizes to 896 x 896)
TEST_FRAC_FOLDS = 10    # 1 of 10 grouped folds = 10% test (TMIL: 10% test)
VAL_FOLDS = 5           # 1 of 5 grouped folds of the rest = 20% validation (TMIL: 80/20)
SEED = 0
WORKERS = 16

# ------------------------------------------------------------------ input table
if os.path.exists(UNIFIED):
    U = pd.read_csv(UNIFIED)[["image_id", "path", "label"]]
    U["id_code"] = U.path.map(lambda p: os.path.splitext(os.path.basename(p))[0])
else:
    K = pd.read_csv(f"{KAGGLE_DIR}/train.csv")
    U = pd.DataFrame({"id_code": K.id_code, "label": K.diagnosis,
                      "path": [f"{KAGGLE_DIR}/train_images/{i}.png" for i in K.id_code]})
    U["image_id"] = U.id_code
U = U.reset_index(drop=True)
print("APTOS images:", len(U), "| per grade:", U.label.value_counts().sort_index().to_dict())
assert len(U) == 3662, "expected the 3,662 labelled APTOS 2019 training images"


# ------------------------------------------------------------------ crop (same as 01_preprocess.py of our paper) + fingerprint
G, SIGMA, ERODE = 32, 2, 3
_yy, _xx = np.mgrid[-ERODE:ERODE + 1, -ERODE:ERODE + 1]
_st = (_yy ** 2 + _xx ** 2) <= ERODE ** 2


def crop_box(a):
    sm = a[::4, ::4].astype(np.int16)
    H, W = sm.shape[:2]
    k = max(3, min(H, W) // 20)
    corners = np.concatenate([sm[:k, :k].reshape(-1, 3), sm[:k, -k:].reshape(-1, 3),
                              sm[-k:, :k].reshape(-1, 3), sm[-k:, -k:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    m = np.abs(sm - bg).max(axis=2) > 12
    rows = np.where(m.mean(axis=1) > 0.02)[0] * 4
    cols = np.where(m.mean(axis=0) > 0.02)[0] * 4
    if len(rows) < 5 or len(cols) < 5:
        return 0, a.shape[0] - 1, 0, a.shape[1] - 1
    return rows[0], min(rows[-1] + 3, a.shape[0] - 1), cols[0], min(cols[-1] + 3, a.shape[1] - 1)


def fingerprint_from(a):
    # exactly as in the paper: square-padded, 384 px, then the 32 x 32 green-channel high-pass descriptor
    s = max(a.shape[0], a.shape[1])
    canvas = np.zeros((s, s, 3), dtype=np.uint8)
    y0, x0 = (s - a.shape[0]) // 2, (s - a.shape[1]) // 2
    canvas[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    sq = Image.fromarray(canvas).resize((384, 384), Image.BILINEAR)
    b = np.asarray(sq.resize((G, G), Image.BILINEAR)).astype(np.float32) / 255.0
    g = b[:, :, 1]
    mask = binary_erosion(b.max(axis=2) > 0.06, structure=_st)
    if mask.sum() < 20:
        return np.zeros(G * G, np.float32), sq
    hp = np.where(mask, g - gaussian_filter(g, SIGMA), 0.0)
    hp[mask] -= hp[mask].mean()
    n = np.linalg.norm(hp)
    return ((hp / n).astype(np.float32).ravel() if n > 1e-8 else np.zeros(G * G, np.float32)), sq


CROP_DIR = f"{OUT}/_cropped"
os.makedirs(CROP_DIR, exist_ok=True)


def work(k):
    r = U.iloc[k]
    a = np.asarray(Image.open(r.path).convert("RGB"))
    r0, r1, c0, c1 = crop_box(a)
    c = a[r0:r1 + 1, c0:c1 + 1]
    v, sq = fingerprint_from(c)
    dst = f"{CROP_DIR}/{r.id_code}.jpg"
    if not os.path.exists(dst):
        im = Image.fromarray(c)
        if max(im.size) > MAX_SIDE:
            f = MAX_SIDE / max(im.size)
            im = im.resize((round(im.size[0] * f), round(im.size[1] * f)), Image.BICUBIC)
        im.save(dst, quality=95)
    return v, np.asarray(sq.resize((128, 128)))


t0 = time.time()
res = [None] * len(U)
with ThreadPoolExecutor(WORKERS) as ex:
    futs = {ex.submit(work, k): k for k in range(len(U))}
    from concurrent.futures import as_completed
    for n, f in enumerate(as_completed(futs), 1):
        res[futs[f]] = f.result()
        if n % 200 == 0 or n == len(U):
            el = time.time() - t0
            print(f"  {n}/{len(U)} images  {el / 60:.1f} min  (about {el / n * (len(U) - n) / 60:.0f} min left)", flush=True)
V = np.stack([r[0] for r in res])
THUMB = [r[1] for r in res]
print(f"cropped + fingerprinted in {time.time() - t0:.0f}s")

# ------------------------------------------------------------------ duplicates
S = V @ V.T
np.fill_diagonal(S, 0)
iu, ju = np.where(np.triu(S >= 0.80, 1))
E = pd.DataFrame({"i": iu, "j": ju, "cos": S[iu, ju]})
print("pairs by cosine:", {t: int((E.cos >= t).sum()) for t in [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99]})


def pair_sheet(path, per_bin=6, tile=128):
    rng = np.random.default_rng(0)
    bins = [("0.85-0.90", E[(E.cos >= .85) & (E.cos < .90)]), ("0.90-0.95", E[(E.cos >= .90) & (E.cos < .95)]),
            (">=0.95", E[E.cos >= .95])]
    sh = Image.new("RGB", (per_bin * (2 * tile + 2), len(bins) * (tile + 18)), (30, 30, 30))
    d = ImageDraw.Draw(sh)
    for row, (name, sub) in enumerate(bins):
        y = row * (tile + 18)
        d.text((4, y + 2), f"{name}  ({len(sub)} pairs)", fill=(255, 255, 0))
        for c, (_, q) in enumerate(sub.iloc[rng.permutation(len(sub))[:per_bin]].iterrows()):
            x = c * (2 * tile + 2)
            for kk, ix in enumerate([int(q.i), int(q.j)]):
                sh.paste(Image.fromarray(THUMB[ix]), (x + kk * tile, y + 16))
            d.text((x + 2, y + 16), f"{q.cos:.2f}", fill=(0, 255, 0))
    sh.save(path)


pair_sheet(f"{OUT}/dup_pairs_sheet.jpg")
D = E[E.cos >= DUP_THR]
A = coo_matrix((np.ones(len(D)), (D.i.values, D.j.values)), shape=(len(U), len(U)))
_, comp = connected_components(A, directed=False)
U["dgroup"] = comp
lab = U.label.values
D = D.assign(id_i=U.id_code.values[D.i], id_j=U.id_code.values[D.j], label_i=lab[D.i], label_j=lab[D.j])
D.to_csv(f"{OUT}/dup_pairs.csv", index=False)
print(f"duplicate pairs (cos >= {DUP_THR}): {len(D)} | with different grades: {int((D.label_i != D.label_j).sum())}")

U["drop_reason"] = ""
empty = np.abs(V).sum(axis=1) == 0
U.loc[empty, "drop_reason"] = "unusable (near-black image)"
for g, sub in U[U.drop_reason == ""].groupby("dgroup"):
    if len(sub) < 2:
        continue
    if sub.label.nunique() > 1:
        U.loc[sub.index, "drop_reason"] = "duplicate with conflicting grades"
    else:
        U.loc[sub.index[1:], "drop_reason"] = "duplicate copy (same grade)"
dropped = U[U.drop_reason != ""]
dropped[["id_code", "label", "dgroup", "drop_reason"]].to_csv(f"{OUT}/dropped.csv", index=False)
print("dropped:", dropped.drop_reason.value_counts().to_dict(), "| total", len(dropped))
Kp = U[U.drop_reason == ""].reset_index(drop=True)
print("kept:", len(Kp), "| per grade:", Kp.label.value_counts().sort_index().to_dict())

# ------------------------------------------------------------------ leakage of a random image-level split (TMIL-style, on the raw 3,662)
rng = np.random.default_rng(42)
test_raw = np.zeros(len(U), bool)
for c in range(5):
    idx = np.where(lab == c)[0]
    test_raw[rng.choice(idx, int(round(0.10 * len(idx))), replace=False)] = True
dup_partner = {}
for _, q in E[E.cos >= DUP_THR].iterrows():
    dup_partner.setdefault(int(q.i), []).append(int(q.j))
    dup_partner.setdefault(int(q.j), []).append(int(q.i))
leak = [i for i in np.where(test_raw)[0] if any(not test_raw[j] for j in dup_partner.get(i, []))]
leak_conf = [i for i in leak if any((not test_raw[j]) and lab[j] != lab[i] for j in dup_partner[i])]
print(f"random 10% test split on the raw data: {len(leak)} of {int(test_raw.sum())} test images "
      f"({100 * len(leak) / test_raw.sum():.1f}%) have a near-identical copy in train/validation; "
      f"{len(leak_conf)} of these copies carry a different grade")

# ------------------------------------------------------------------ grouped split with the TMIL ratios
y, grp = Kp.label.values, Kp.dgroup.values
tr_idx, te_idx = next(StratifiedGroupKFold(TEST_FRAC_FOLDS, shuffle=True, random_state=SEED).split(Kp, y, grp))
R = Kp.iloc[tr_idx].reset_index(drop=True)
a_idx, v_idx = next(StratifiedGroupKFold(VAL_FOLDS, shuffle=True, random_state=SEED).split(R, R.label.values, R.dgroup.values))
Kp["split"] = "train"
Kp.loc[te_idx, "split"] = "test"
Kp.loc[Kp.id_code.isin(R.id_code.values[v_idx]), "split"] = "val"
assert not set(Kp[Kp.split == "test"].dgroup) & set(Kp[Kp.split != "test"].dgroup)
assert not set(Kp[Kp.split == "val"].dgroup) & set(Kp[Kp.split == "train"].dgroup)
Kp[["id_code", "label", "dgroup", "split"]].to_csv(f"{OUT}/splits.csv", index=False)
tab = pd.crosstab(Kp.split, Kp.label, margins=True)
print(tab.to_string())

# ------------------------------------------------------------------ write the TMIL folder layout
import shutil
for base in [OUT] + ([LOCAL_OUT] if LOCAL_OUT else []):
    for _, r in Kp.iterrows():
        d = f"{base}/{r.split}/{r.label}"
        os.makedirs(d, exist_ok=True)
        dst = f"{d}/{r.id_code}.jpg"
        if not os.path.exists(dst):
            shutil.copyfile(f"{CROP_DIR}/{r.id_code}.jpg", dst)
    print("written:", base, {s: len(glob.glob(f"{base}/{s}/*/*.jpg")) for s in ["train", "val", "test"]})

rep = {"images_raw": len(U), "dup_pairs": len(D), "dup_pairs_conflicting": int((D.label_i != D.label_j).sum()),
       "dropped": dropped.drop_reason.value_counts().to_dict(), "kept": len(Kp),
       "split_counts": {s: int((Kp.split == s).sum()) for s in ["train", "val", "test"]},
       "random_split_test_images_with_copy_in_train": len(leak), "random_split_test_images": int(test_raw.sum()),
       "random_split_copies_with_different_grade": len(leak_conf)}
json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1)
open(f"{OUT}/report.txt", "w").write(json.dumps(rep, indent=1) + "\n\n" + tab.to_string())
print(json.dumps(rep, indent=1))
print(f"\nLook at {OUT}/dup_pairs_sheet.jpg: the '>=0.95' row should be the same image twice.")
