try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

import os, itertools
import numpy as np, pandas as pd

# Label agreement between repeated copies of the same image ("test-retest" agreement of the dataset labels).
# Uses datasets/unified/dropped_duplicates.csv (dataset, image_id, dgroup, drop_reason) and the per-dataset label files
# (aptos.csv, ddr.csv, deepdrid.csv, eyepacs.csv, idrid.csv). Near-black images are ignored.
U = os.environ.get("ROOT", "/content/drive/MyDrive/datasets") + "/unified"
FILES = {"APTOS": "aptos.csv", "DDR": "ddr.csv", "DeepDRiD": "deepdrid.csv", "EyePACS": "eyepacs.csv", "IDRiD": "idrid.csv"}
N_BOOT = 1000
rng = np.random.default_rng(0)

D = pd.read_csv(f"{U}/dropped_duplicates.csv")
D = D[D.drop_reason.str.startswith("duplicate")].copy()
L = pd.concat([pd.read_csv(f"{U}/{f}", usecols=["dataset", "image_id", "label"]) for f in FILES.values()], ignore_index=True)
D = D.merge(L, on=["dataset", "image_id"], how="left")
print("dropped duplicate rows:", len(D), " without a label after the merge:", int(D.label.isna().sum()))
D = D.dropna(subset=["label"])
D["label"] = D.label.astype(int)

# labels of every member of each duplicate group. A group dropped as "same label" also has one kept copy with that same label.
groups = []
for (ds, g), s in D.groupby(["dataset", "dgroup"]):
    labs = s.label.tolist()
    if s.drop_reason.iloc[0] == "duplicate copy (same label)":
        labs = labs + [labs[0]]
    groups.append((ds, g, labs))


def pair_table(glist):
    pairs = []
    for ds, g, labs in glist:
        for a, b in itertools.combinations(labs, 2):
            pairs.append((g, a, b))
    return pd.DataFrame(pairs, columns=["g", "a", "b"])


def qwk_pairs(a, b):
    a, b = np.concatenate([a, b]), np.concatenate([b, a])      # symmetrise: no rater order
    C = np.bincount(a * 5 + b, minlength=25).reshape(5, 5).astype(float)
    W = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16.0
    E = np.outer(C.sum(1), C.sum(0)) / C.sum()
    den = (W * E).sum()
    return float(1 - (W * C).sum() / den) if den > 0 else float("nan")


def stats(P):
    if len(P) == 0:
        return dict(pairs=0)
    d = (P.a - P.b).abs()
    return dict(pairs=len(P), exact=float((d == 0).mean()), diff1=float((d == 1).mean()), diff2plus=float((d >= 2).mean()), qwk=qwk_pairs(P.a.values, P.b.values))


rows = []
for ds in list(FILES) + ["ALL"]:
    gl = [x for x in groups if ds == "ALL" or x[0] == ds]
    if not gl:
        continue
    P = pair_table(gl)
    st = stats(P)
    n_conf = sum(len(set(l)) > 1 for _, _, l in gl)
    st.update(dataset=ds, groups=len(gl), groups_with_conflict=n_conf, conflict_rate=n_conf / len(gl))
    # cluster bootstrap over groups for the share of groups with a conflict and for pairwise exact agreement
    idx = np.arange(len(gl))
    bc, be, bq = [], [], []
    for _ in range(N_BOOT):
        pick = rng.choice(idx, len(idx))
        sub = [gl[i] for i in pick]
        bc.append(np.mean([len(set(l)) > 1 for _, _, l in sub]))
        Ps = pair_table([(a, k, l) for k, (a, _, l) in enumerate(sub)])
        be.append(float((Ps.a == Ps.b).mean())) if len(Ps) else None
        bq.append(qwk_pairs(Ps.a.values, Ps.b.values)) if len(Ps) else None
    st["conflict_ci"] = f"[{np.percentile(bc, 2.5):.3f}, {np.percentile(bc, 97.5):.3f}]"
    st["exact_ci"] = f"[{np.nanpercentile(be, 2.5):.3f}, {np.nanpercentile(be, 97.5):.3f}]"
    st["qwk_ci"] = f"[{np.nanpercentile(bq, 2.5):.3f}, {np.nanpercentile(bq, 97.5):.3f}]"
    rows.append(st)

R = pd.DataFrame(rows).set_index("dataset")
cols = ["groups", "groups_with_conflict", "conflict_rate", "conflict_ci", "pairs", "exact", "exact_ci", "diff1", "diff2plus", "qwk", "qwk_ci"]
print("\n=== agreement between repeated copies of the same image (groups = distinct duplicated images) ===")
print(R[cols].round(3).to_string())

# how far apart are conflicting grades, and which grade pairs
Pc = pair_table([x for x in groups if len(set(x[2])) > 1])
Pc = Pc[Pc.a != Pc.b]
print("\nconflicting pairs by grade difference:", (Pc.a - Pc.b).abs().value_counts().sort_index().to_dict())
out = f"{U}/../analysis_extra"
os.makedirs(out, exist_ok=True)
R[cols].to_csv(f"{out}/duplicate_label_agreement.csv")
print("saved:", f"{out}/duplicate_label_agreement.csv")
print("\nNote: only images that appear more than once are covered, a non-random subset; the rates describe label disagreement among repeated images, not a precise ceiling for every image.")
