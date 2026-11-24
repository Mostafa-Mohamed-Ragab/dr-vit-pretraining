try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass
import os

import os, json, time
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, binary_erosion
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from concurrent.futures import ThreadPoolExecutor
import torch

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
SIZE = 384
PROC = f"{ROOT}/processed_{SIZE}"

# --- step 1: leave None, run, look at the report and the pair sheet. step 2: set the threshold, run again ---
DUP_THR = None            # same-dataset duplicates: cosine at or above this = same image (the sheet suggests 0.95)
DUP_THR_CROSS = None      # cross-dataset duplicates: None = same as DUP_THR. Can be lower (dropping a few extra images is cheap)
N_FOLDS = 5
SEED = 0
DEDUP_WITHIN = True       # inside a dataset: keep ONE copy of each duplicate set if labels agree; drop ALL copies if labels disagree
DROP_EMPTY = True         # drop near-black images (empty fingerprint): no visible retina, the label cannot be verified
MAX_GROUP = 50            # a group larger than this means false matches exploded
PRIORITY = ["IDRiD", "DeepDRiD", "APTOS", "DDR", "EyePACS"]   # on a cross-dataset duplicate, keep the copy in the earliest dataset

G, SIGMA, ERODE = 32, 2, 3     # fingerprint: 32x32 green channel, high-pass, circular content mask
THR_STORE = 0.80               # pairs below this are not stored
THR_LIST = [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99]

P = pd.read_csv(f"{PROC}/processed.csv")
P = P[P.status.isin(["ok", "cached"]) & (P.fill >= 0)].reset_index(drop=True)
print("images to check:", len(P), "|", P.dataset.value_counts().to_dict())

# ------------------------------------------------------------------ fingerprints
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


fp_file = f"{PROC}/fingerprints_g{G}.npz"
V = None
if os.path.exists(fp_file):
    z = np.load(fp_file, allow_pickle=True)
    if list(z["ids"]) == list(P.image_id):
        V = z["V"]
        print("fingerprints loaded from cache")
if V is None:
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        V = np.stack(list(ex.map(fingerprint, P.proc_path)))
    np.savez(fp_file, V=V, ids=np.array(P.image_id))
    print(f"fingerprints computed in {time.time() - t0:.0f}s")
zero = int((np.abs(V).sum(axis=1) == 0).sum())
print("images with an empty fingerprint (mask failed):", zero)

# ------------------------------------------------------------------ all-pairs cosine, in blocks
dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = torch.float16 if dev == "cuda" else torch.float32
Vt = torch.from_numpy(V).to(dev, dt)
N = len(V)
BLOCK = 4096
ei, ej, ec = [], [], []
t0 = time.time()
for s in range(0, N, BLOCK):
    e = min(s + BLOCK, N)
    S = Vt[s:e] @ Vt.T
    ii = torch.arange(s, e, device=dev)[:, None]
    jj = torch.arange(N, device=dev)[None, :]
    S = torch.where(jj > ii, S, torch.zeros_like(S))
    idx = (S >= THR_STORE).nonzero()
    if len(idx) > 0:
        ei.append((idx[:, 0] + s).cpu().numpy())
        ej.append(idx[:, 1].cpu().numpy())
        ec.append(S[idx[:, 0], idx[:, 1]].float().cpu().numpy())
    if len(ei) > 0 and sum(len(x) for x in ei) > 5_000_000:
        raise RuntimeError("more than 5M candidate pairs: the fingerprint is not discriminative enough")
print(f"pair search on {dev}: {time.time() - t0:.0f}s")
if len(ei) == 0:
    ei, ej, ec = np.array([], int), np.array([], int), np.array([], float)
else:
    ei, ej, ec = np.concatenate(ei), np.concatenate(ej), np.concatenate(ec)
ds = P.dataset.values
cross = ds[ei] != ds[ej]
E = pd.DataFrame({"i": ei, "j": ej, "cos": ec, "cross": cross})

print("\nnumber of image pairs with cosine >= threshold (within the same dataset / across datasets):")
rows = []
for t in THR_LIST:
    sel = E.cos >= t
    rows.append((t, int((sel & ~E.cross).sum()), int((sel & E.cross).sum())))
print(pd.DataFrame(rows, columns=["thr", "same_dataset", "cross_dataset"]).to_string(index=False))

# ------------------------------------------------------------------ pair sheet for choosing the threshold
def pair_sheet(E, path, per_bin=6, tile=128):
    rng = np.random.default_rng(0)
    bins = [("0.80-0.85", E[(E.cos >= .80) & (E.cos < .85)]), ("0.85-0.90", E[(E.cos >= .85) & (E.cos < .90)]),
            ("0.90-0.95", E[(E.cos >= .90) & (E.cos < .95)]), (">=0.95", E[E.cos >= .95]),
            ("cross-dataset >=0.80", E[E.cross])]
    sh = Image.new("RGB", (per_bin * 2 * tile + 6 * 2, len(bins) * (tile + 18)), (30, 30, 30))
    d = ImageDraw.Draw(sh)
    for r, (name, sub) in enumerate(bins):
        y = r * (tile + 18)
        d.text((4, y + 2), f"{name}   ({len(sub)} pairs)", fill=(255, 255, 0))
        if len(sub) == 0:
            continue
        pick = sub.iloc[rng.permutation(len(sub))[:per_bin]]
        for c, (_, q) in enumerate(pick.iterrows()):
            x = c * (2 * tile + 2)
            for k, ix in enumerate([int(q.i), int(q.j)]):
                sh.paste(Image.open(P.proc_path[ix]).resize((tile, tile)), (x + k * tile, y + 16))
            d.text((x + 2, y + 16), f"{q.cos:.2f}", fill=(0, 255, 0))
    sh.save(path)
    return sh


if len(E) > 0:
    sh = pair_sheet(E, f"{PROC}/dup_pairs_by_cosine.jpg")
    from IPython.display import display
    print("\neach row = random pairs from that cosine range (green number = cosine). Same image twice = duplicate.")
    display(sh)

if DUP_THR is None:
    print("\nDUP_THR is None: stopping here. Look at the sheet, pick the lowest cosine at which pairs are still the SAME image, set DUP_THR, run again.")
else:
    # -------------------------------------------------------------- duplicate components (links only, no patient info)
    thr_cross = DUP_THR if DUP_THR_CROSS is None else DUP_THR_CROSS
    D = E[np.where(E.cross.values, E.cos.values >= thr_cross, E.cos.values >= DUP_THR)]
    Ad = coo_matrix((np.ones(len(D)), (D.i.values, D.j.values)), shape=(N, N))
    n_d, comp_d = connected_components(Ad, directed=False)
    P["dgroup"] = comp_d
    dsz = P.groupby("dgroup").size().sort_values(ascending=False)
    print(f"\nthresholds: same dataset {DUP_THR}, cross dataset {thr_cross}: {len(D)} duplicate links | largest duplicate cluster: {dsz.iloc[0]} images")
    if dsz.iloc[0] > MAX_GROUP:
        raise RuntimeError(f"a duplicate cluster has {dsz.iloc[0]} images (> {MAX_GROUP}): threshold too low")
    lab_diff = P.label.values[D.i.values] != P.label.values[D.j.values]
    print(f"duplicate pairs with DIFFERENT labels: {int(lab_diff.sum())} of {len(D)}  (same dataset: {int((lab_diff & ~D.cross.values).sum())}, cross dataset: {int((lab_diff & D.cross.values).sum())})")

    # -------------------------------------------------------------- cross-dataset duplicates: drop only the duplicate copies
    nds = P.groupby("dgroup").dataset.nunique()
    multi = set(nds[nds > 1].index)
    rank = {d: i for i, d in enumerate(PRIORITY)}
    P["drop"] = False
    P["drop_reason"] = ""
    if DROP_EMPTY:
        emp = np.where(np.abs(V).sum(axis=1) == 0)[0]
        P.loc[emp, "drop"] = True
        P.loc[emp, "drop_reason"] = "unusable (near-black image)"
        print(f"near-black images dropped: {len(emp)}", pd.Series(P.dataset.values[emp]).value_counts().to_dict())
    for g in multi:
        sub = P[(P.dgroup == g) & (~P["drop"])]
        if sub.dataset.nunique() < 2:
            continue
        keep_ds = sorted(sub.dataset.unique(), key=lambda d: rank[d])[0]
        idx = sub.index[sub.dataset != keep_ds]
        P.loc[idx, "drop"] = True
        P.loc[idx, "drop_reason"] = f"cross-dataset duplicate (kept in {keep_ds})"
    print(f"duplicate clusters spanning several datasets: {len(multi)} | images dropped: {int(P['drop'].sum())}")
    print(P[P["drop"]].groupby("dataset").size().to_string() if P["drop"].any() else "  none dropped")

    # -------------------------------------------------------------- duplicates inside one dataset
    if DEDUP_WITHIN:
        n_conf = n_copy = 0
        for g, sub in P[~P["drop"]].groupby("dgroup"):
            if len(sub) < 2:
                continue
            if sub.label.nunique() > 1:
                P.loc[sub.index, "drop"] = True
                P.loc[sub.index, "drop_reason"] = "duplicate with conflicting labels"
                n_conf += len(sub)
            else:
                extra = sub.index[1:]
                P.loc[extra, "drop"] = True
                P.loc[extra, "drop_reason"] = "duplicate copy (same label)"
                n_copy += len(extra)
        print(f"within-dataset duplicates: dropped {n_copy} extra copies (labels agree) and {n_conf} images whose duplicates have conflicting labels")
        w = P[P.drop_reason.isin(["duplicate with conflicting labels", "duplicate copy (same label)"])]
        print(pd.crosstab(w.dataset, w.drop_reason).to_string())

    # -------------------------------------------------------------- groups for splitting = duplicate links + same patient (kept images only)
    K = P[~P["drop"]].reset_index(drop=True)
    pos = {iid: i for i, iid in enumerate(K.image_id)}
    id_of = P.image_id.values
    src, dst = [], []
    for i, j in zip(D.i.values, D.j.values):
        a_, b_ = pos.get(id_of[i]), pos.get(id_of[j])
        if a_ is not None and b_ is not None:
            src.append(a_); dst.append(b_)
    has_p = K.patient.notna()
    first = K[has_p].groupby("patient").apply(lambda g: g.index[0], include_groups=False)
    for ix, pat in K.patient[has_p].items():
        f = first[pat]
        if f != ix:
            src.append(f); dst.append(ix)
    Ak = coo_matrix((np.ones(len(src)), (src, dst)), shape=(len(K), len(K)))
    ncomp, comp = connected_components(Ak, directed=False)
    K["group"] = comp
    gs = K.groupby("group").size().sort_values(ascending=False)
    print(f"{len(K)} images kept -> {ncomp} groups (duplicates + same patient). largest groups: {gs.head(5).tolist()}")
    if gs.iloc[0] > MAX_GROUP:
        raise RuntimeError(f"largest group has {gs.iloc[0]} images (> {MAX_GROUP})")

    # -------------------------------------------------------------- folds per dataset, grouped by group
    K["fold"] = -1
    for name, sub in K.groupby("dataset"):
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for f, (_, te) in enumerate(sgkf.split(sub, sub.label, sub.group)):
            K.loc[sub.index[te], "fold"] = f
    # sanity: no group in two folds, every fold has several classes
    if (K.groupby("group").fold.nunique() > 1).any():
        raise RuntimeError("a group is split across folds")
    print("\nimages per dataset and fold:")
    print(pd.crosstab(K.dataset, K.fold).to_string())
    print("\nclasses present per dataset and fold (need all 5 where possible):")
    print(K.groupby(["dataset", "fold"]).label.nunique().unstack().to_string())

    cols = ["dataset", "image_id", "proc_path", "label", "group", "fold", "quality", "source", "orig_split"]
    K[cols].to_csv(f"{ROOT}/unified/final_table.csv", index=False)
    P[P["drop"]][["dataset", "image_id", "dgroup", "drop_reason"]].to_csv(f"{ROOT}/unified/dropped_duplicates.csv", index=False)
    json.dump({"dup_thr_same": DUP_THR, "dup_thr_cross": thr_cross, "fingerprint": {"G": G, "sigma": SIGMA, "erode": ERODE}, "images_checked": int(N),
               "groups": int(ncomp), "cross_dataset_clusters": len(multi), "dropped": int(P["drop"].sum()),
               "kept": int(len(K)), "drop_reasons": P[P["drop"]].drop_reason.str.split(" \\(").str[0].value_counts().to_dict(), "dup_pairs": int(len(D)), "dup_pairs_label_differs": int(lab_diff.sum())},
              open(f"{ROOT}/unified/dedup_report.json", "w"), indent=1)
    print("\nsaved: unified/final_table.csv, dropped_duplicates.csv, dedup_report.json  |  kept", len(K), "images")
