# 16: dataset figures (fig7-fig10) and pipeline figures (fig1_overview, fig6_model_training, fig_design_matrix). CPU, about a minute.
# Two independent parts; the second needs no data.

# ==========================================================================================
# PART 1: dataset figures
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Dataset figures for the paper. Reads the unified table, the 384 px cache and the MESSIDOR-2 table from Drive.
#   fig7_dataset_overview   grade composition and referable prevalence per dataset (with n)
#   fig8_sample_images      one example fundus image per dataset and grade (seeded, reproducible)
#   fig9_split_sizes        images per dataset in train / validation / internal-test roles
#   fig10_preprocessing     original -> cropped -> padded -> 384 px for one image per dataset (skipped if originals are not found)
# Writes {ROOT}/figures/*.png (300 dpi), .pdf, .tiff

import os, warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
OUT = os.environ.get("OUT_DIR", f"{ROOT}/figures")
os.makedirs(OUT, exist_ok=True)
RES = 384
SEED = 1
ORDER = ["EyePACS", "APTOS", "DDR", "IDRiD", "DeepDRiD", "MESSIDOR2"]
NAME = {"EyePACS": "EyePACS", "APTOS": "APTOS 2019", "DDR": "DDR", "IDRiD": "IDRiD", "DeepDRiD": "DeepDRiD", "MESSIDOR2": "MESSIDOR-2"}
# one hue, light to dark: grade 0 (none) ... grade 4 (proliferative)
GRADE_COL = ["#DCE9F5", "#A9CBE8", "#6AA6D6", "#2F78B5", "#0B3D6E"]
GRADE_TXT = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "legend.frameon": False})


def save(fig, name):
    for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ data
T = pd.read_csv(f"{ROOT}/unified/final_table.csv")
cache_tab = next((f for f in [f"{ROOT}/cache/cache_table_{RES}.csv", f"{ROOT}/cache/cache_table.csv"] if os.path.exists(f)), None)
TC = pd.read_csv(cache_tab) if cache_tab else T.reset_index(drop=True)     # row i of the cache array = row i of this table
ARR_PATH = os.environ.get("ARR_PATH", f"{ROOT}/cache/img{RES}.u8")
ARR = np.memmap(ARR_PATH, dtype=np.uint8, mode="r", shape=(len(TC), RES, RES, 3))
MSF = f"{ROOT}/cache/messidor2_table.csv"
MS = pd.read_csv(MSF) if os.path.exists(MSF) else None
MS_ARR = None
if MS is not None and os.path.exists(f"{ROOT}/cache/img{RES}_messidor2.u8"):
    MS_ARR = np.memmap(f"{ROOT}/cache/img{RES}_messidor2.u8", dtype=np.uint8, mode="r", shape=(len(MS), RES, RES, 3))

counts = {}
for d in ORDER:
    s = (MS if d == "MESSIDOR2" else T[T.dataset == d]) if (d != "MESSIDOR2" or MS is not None) else None
    if s is None or len(s) == 0:
        continue
    counts[d] = np.bincount(s.label.astype(int), minlength=5)[:5]
ds = [d for d in ORDER if d in counts]
n = {d: int(counts[d].sum()) for d in ds}
print({d: counts[d].tolist() for d in ds})

# ------------------------------------------------------------------ Figure 7: composition and referable prevalence
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[2.6, 1]), sharey=True)
for yi, d in enumerate(ds):
    frac = counts[d] / counts[d].sum()
    left = 0.0
    for g in range(5):
        a.barh(yi, frac[g], left=left, color=GRADE_COL[g], edgecolor="white", lw=1.0, height=0.62)
        if frac[g] >= 0.07:
            a.text(left + frac[g] / 2, yi, f"{frac[g] * 100:.0f}%", ha="center", va="center", fontsize=6.5, color="white" if g >= 3 else "#222222")
        left += frac[g]
    a.text(1.015, yi, f"n = {n[d]:,}", va="center", fontsize=7, color="#444444")
a.set_xlim(0, 1)
a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
a.set_xticklabels(["0", "25", "50", "75", "100"])
a.set_xlabel("Share of images (%)")
a.set_yticks(range(len(ds)))
a.set_yticklabels([NAME[d] for d in ds])
a.invert_yaxis()
a.set_title("a  Grade composition", loc="left", fontsize=8.5, fontweight="bold")
for yi, d in enumerate(ds):
    ref = counts[d][2:].sum() / counts[d].sum() * 100
    b.barh(yi, ref, color="#555555", height=0.62)
    b.text(ref + 1.2, yi, f"{ref:.0f}%", va="center", fontsize=7, color="#444444")
b.set_xlim(0, 100)
b.set_xlabel("Referable DR (grade >= 2), %")
b.set_title("b  Referable prevalence", loc="left", fontsize=8.5, fontweight="bold")
handles = [plt.Rectangle((0, 0), 1, 1, fc=GRADE_COL[g], ec="white") for g in range(5)]
fig.legend(handles, [f"{g}  {GRADE_TXT[g]}" for g in range(5)], loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.45, -0.07))
fig.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "fig7_dataset_overview")

# ------------------------------------------------------------------ Figure 8: example images
_yy, _xx = np.mgrid[:RES, :RES]
DISPLAY_DISC = ((_yy - (RES - 1) / 2) ** 2 + (_xx - (RES - 1) / 2) ** 2) <= (RES / 2) ** 2
rng = np.random.RandomState(SEED)
fig, axes = plt.subplots(len(ds), 5, figsize=(7.4, 1.45 * len(ds) + 0.5))
for r, d in enumerate(ds):
    for g in range(5):
        ax = axes[r, g]
        ax.axis("off")
        if d == "MESSIDOR2":
            idx = np.where(MS.label.values == g)[0]
            arr = MS_ARR
        else:
            sub = TC[(TC.dataset == d) & (TC.label == g)]
            if "quality" in sub.columns:
                q = sub[sub.quality.astype(str).str.lower().isin(["good", "1", "1.0", "true", "gradable", "ok"])]
                sub = q if len(q) else sub
            idx = sub.index.values
            arr = ARR
        if len(idx) == 0:
            ax.text(0.5, 0.5, "none", ha="center", va="center", fontsize=6, color="#888888", transform=ax.transAxes)
            continue
        im = np.asarray(arr[int(rng.choice(idx))]).copy()
        im[~DISPLAY_DISC] = 0          # display only: blank the corners outside the fundus disc (DeepDRiD has burned-in text there)
        ax.imshow(im)
        if r == 0:
            ax.set_title(f"{g}  {GRADE_TXT[g]}", fontsize=7)
        if g == 0:
            ax.text(-0.06, 0.5, NAME[d], ha="right", va="center", fontsize=7.5, transform=ax.transAxes)
fig.subplots_adjust(wspace=0.03, hspace=0.04, left=0.14, right=0.995, top=0.95, bottom=0.01)
save(fig, "fig8_sample_images")

# ------------------------------------------------------------------ Figure 9: split sizes
role = {2: "Train", 3: "Train", 4: "Train", 0: "Validation", 1: "Internal test"}
cols = {"Train": "#0072B2", "Validation": "#E69F00", "Internal test": "#009E73"}
# shares per dataset (a count axis hides the small sets: IDRiD's validation and test folds are ~100 images each)
fig, ax = plt.subplots(figsize=(6.4, 2.8))
dsT = [d for d in ds if d != "MESSIDOR2"]
for yi, d in enumerate(dsT):
    f = T[T.dataset == d].fold.map(role).value_counts()
    tot = int(f.sum())
    left = 0.0
    for rl in ["Train", "Validation", "Internal test"]:
        v = int(f.get(rl, 0))
        ax.barh(yi, v / tot * 100, left=left, color=cols[rl], edgecolor="white", lw=1, height=0.62, label=rl if yi == 0 else None)
        ax.text(left + v / tot * 50, yi, f"{v:,}", ha="center", va="center", fontsize=6.5, color="white" if rl != "Validation" else "#222222")
        left += v / tot * 100
    ax.text(101.5, yi, f"n = {tot:,}", va="center", fontsize=7, color="#444444")
ax.set_xlim(0, 100)
ax.set_yticks(range(len(dsT)))
ax.set_yticklabels([NAME[d] for d in dsT])
ax.invert_yaxis()
ax.set_xlabel("Share of each dataset's images, % (numbers in the bars = images)")
ax.set_title("Folds 2-4 train, fold 0 validation, fold 1 internal test (patient- and duplicate-grouped)", loc="left", fontsize=7.5)
ax.legend(loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.22))
fig.tight_layout()
save(fig, "fig9_split_sizes")

# ------------------------------------------------------------------ Figure 10: preprocessing example (needs the original files)
try:
    from PIL import Image
    P = pd.read_csv(f"{ROOT}/processed_{RES}/processed.csv")
    pcol = next(c for c in ["path", "orig_path", "src_path", "raw_path"] if c in P.columns)
    pick = []
    for d in ["EyePACS", "DDR", "IDRiD"]:
        row = T[T.dataset == d].sample(1, random_state=SEED).iloc[0]
        m = P[(P.dataset == d) & (P.image_id.astype(str) == str(row.image_id))]
        if len(m) and os.path.exists(str(m.iloc[0][pcol])):
            pick.append((d, str(m.iloc[0][pcol]), row.proc_path))
    if not pick:
        raise RuntimeError("no original file found")

    def stages(path):
        a = np.asarray(Image.open(path).convert("RGB"))
        m = a.max(axis=2) > 10
        rows = np.where(m.mean(axis=1) > 0.02)[0]
        cols_ = np.where(m.mean(axis=0) > 0.02)[0]
        c = a[rows[0]:rows[-1] + 1, cols_[0]:cols_[-1] + 1]
        s = max(c.shape[:2])
        canvas = np.zeros((s, s, 3), np.uint8)
        y0, x0 = (s - c.shape[0]) // 2, (s - c.shape[1]) // 2
        canvas[y0:y0 + c.shape[0], x0:x0 + c.shape[1]] = c
        return a, c, canvas

    fig, axes = plt.subplots(len(pick), 4, figsize=(7.0, 1.9 * len(pick) + 0.4))
    axes = np.atleast_2d(axes)
    for r, (d, path, proc) in enumerate(pick):
        a, c, cv = stages(path)
        final = np.asarray(Image.open(proc).convert("RGB"))
        for k, (im, ttl) in enumerate([(a, f"original {a.shape[1]}x{a.shape[0]}"), (c, f"cropped {c.shape[1]}x{c.shape[0]}"), (cv, f"padded {cv.shape[1]}x{cv.shape[0]}"), (final, f"resized {RES}x{RES}")]):
            ax = axes[r, k]
            ax.set_box_aspect(1)            # square panels, so the titles line up whatever the image shape
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(ttl, fontsize=6.8)
        axes[r, 0].set_ylabel(NAME[d], fontsize=7.5, rotation=90)
    fig.tight_layout()
    save(fig, "fig10_preprocessing")
except Exception as e:
    print("fig10_preprocessing skipped:", repr(e)[:200])

# ------------------------------------------------------------------ Figure 11: data flow (STARD/CONSORT-style counts)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def fbox(ax, x, y, w, h, text, ec="#555555", fc="white", fs=6.6, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=0.9))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h - 2.2, lines[0], ha="center", va="top", fontsize=fs + 0.4, fontweight="bold", color="#222222")
        if len(lines) > 1:
            ax.text(x + w / 2, y + h - 5.6, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs, color="#333333", linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#333333", linespacing=1.35)


def farrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color="#666666", lw=1.0, shrinkA=0, shrinkB=0))


try:
    proc_csv = f"{ROOT}/processed_{RES}/processed.csv"
    Pn = pd.read_csv(proc_csv).dataset.value_counts() if os.path.exists(proc_csv) else None
    Tn = T.dataset.value_counts()
    dsT = [d for d in ORDER if d in Tn.index]
    n_col = int(Pn.sum()) if Pn is not None else None
    n_fin, n_grp = len(T), T.group.nunique()
    fold_role = T.fold.map({2: "tr", 3: "tr", 4: "tr", 0: "va", 1: "te"}).value_counts()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")
    per = lambda s: "\n".join(f"{NAME[d]}: {int(s.get(d, 0)):,}" for d in dsT)
    if Pn is not None:
        fbox(ax, 2, 44, 36, 19, f"Images collected: {n_col:,}\n" + per(Pn))
        farrow(ax, (20, 44), (20, 37.2))
        rem = {d: int(Pn.get(d, 0)) - int(Tn.get(d, 0)) for d in dsT}
        items = [f"{NAME[d]} {v}" for d, v in rem.items() if v]
        per_ex = "\n".join(", ".join(items[i:i + 3]) for i in range(0, len(items), 3))
        fbox(ax, 44, 44, 30, 19, f"Excluded: {n_col - n_fin:,}\nduplicates, unreadable or empty\nimages, conflicting labels\n" + per_ex, ec="#999999", fs=6.0)
        ax.annotate("", xy=(44, 53.5), xytext=(38, 53.5), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.0))
    fbox(ax, 2, 18, 36, 19, f"Analysed: {n_fin:,} images\n{n_grp:,} patient / duplicate groups\n" + per(Tn))
    farrow(ax, (20, 18), (20, 13.2))
    fbox(ax, 2, 1, 36, 12, "Grouped 5-fold split\n"
         f"train (folds 2-4): {int(fold_role.get('tr', 0)):,}\nvalidation (fold 0): {int(fold_role.get('va', 0)):,}   "
         f"internal test (fold 1): {int(fold_role.get('te', 0)):,}", fs=6.2)
    rep_f = f"{ROOT}/cache/messidor2_report.json"
    if os.path.exists(rep_f):
        import json
        rep = json.load(open(rep_f))
        n_ms, n_ung, n_pat = rep["n_images"], rep["dropped_ungradable"], rep["n_patients"]
        fbox(ax, 62, 30, 34, 12, f"MESSIDOR-2: {n_ms + n_ung + rep.get('dropped_cross_dup', 0):,} images\nadjudicated ICDR grades (Krause 2018)", ec="#D55E00")
        ax.annotate("", xy=(79, 21.5), xytext=(79, 30), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.0))
        fbox(ax, 62, 8, 34, 13.5, f"External test: {n_ms:,} images\n{n_pat:,} patients; {n_ung} ungradable removed\n"
             f"{rep.get('dropped_cross_dup', 0)} duplicates of the training pool", ec="#D55E00", fs=6.2)
        ax.text(79, 4.5, "never used for training or model selection", ha="center", fontsize=6.0, color="#666666")
    fig.tight_layout()
    save(fig, "fig11_data_flow")
except Exception as e:
    print("fig11_data_flow skipped:", repr(e)[:200])

# ------------------------------------------------------------------ Figure 12: image statistics per dataset (acquisition shift)
rng = np.random.RandomState(SEED)
stat_rows = []
for d in ds:
    if d == "MESSIDOR2":
        if MS_ARR is None:
            continue
        idx, arr = np.arange(len(MS)), MS_ARR
    else:
        idx, arr = TC.index[TC.dataset == d].values, ARR
    for i in rng.choice(idx, min(400, len(idx)), replace=False):
        im = np.asarray(arr[int(i)]).astype(np.float32) / 255.0
        m = im.max(axis=2) > 10 / 255.0
        if m.sum() < 100:
            continue
        lum = (0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2])[m]
        stat_rows.append(dict(dataset=d, brightness=float(lum.mean()), contrast=float(lum.std()),
                              red_green=float(im[..., 0][m].mean() / max(im[..., 1][m].mean(), 1e-3)), fill=float(m.mean())))
ST = pd.DataFrame(stat_rows)
ST.to_csv(f"{OUT}/image_statistics.csv", index=False)
panels = [("brightness", "Mean luminance in the fundus"), ("contrast", "Luminance SD (RMS contrast)"),
          ("red_green", "Red / green ratio"), ("fill", "Fundus area / image area")]
dsS = [d for d in ds if d in set(ST.dataset)]
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.7), sharey=True)
for ax, (col, ttl) in zip(axes, panels):
    data = [ST[ST.dataset == d][col].values for d in dsS]
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#0B3D6E", lw=1.4), boxprops=dict(fc="#DCE9F5", ec="#2F78B5", lw=0.8),
                    whiskerprops=dict(color="#2F78B5", lw=0.8), capprops=dict(color="#2F78B5", lw=0.8))
    ax.set_title(ttl, fontsize=7, loc="left")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.5)
axes[0].set_yticks(range(1, len(dsS) + 1))
axes[0].set_yticklabels([NAME[d] for d in dsS])
axes[0].invert_yaxis()
fig.suptitle("Image statistics after preprocessing (up to 400 random images per dataset)", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "fig12_image_statistics")

print("\nfigures in", OUT)


# ==========================================================================================
# PART 2: pipeline figures (no data needed)
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Pipeline figures (no data needed). Writes fig1_overview, fig6_model_training and fig_design_matrix as PNG (300 dpi), PDF and TIFF.
# Colab: ROOT is on Drive. Elsewhere: set OUT_DIR.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.environ.get("OUT_DIR", os.environ.get("ROOT", "/content/drive/MyDrive/datasets") + "/figures")
os.makedirs(OUT, exist_ok=True)
INK, MUTED, LINE = "#222222", "#666666", "#8a8a8a"
C = {"data": "#E8F1F8", "prep": "#EAF5EF", "train": "#FBEFE5", "eval": "#F6EAF1"}
EDGE = {"data": "#0072B2", "prep": "#009E73", "train": "#D55E00", "eval": "#CC79A7"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})


def save(fig, name):
    for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print("saved", name)


def box(ax, x, y, w, h, text="", fc="white", ec=LINE, lw=0.9, ls="-", fs=6.6, bold=False, color=INK, ha="center", pad=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={pad}", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        tx = x + w / 2 if ha == "center" else x + 1.0
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, shrinkA=0, shrinkB=0))


# ============================================================ Figure 1: study overview
LH = 2.35   # height of one text line in data units


def abox(ax, x, ytop, w, text, ec, fs=6.0, ls="-", fc="white", padv=1.9):
    """box whose height follows its number of lines; returns the y of its bottom edge"""
    n = text.count("\n") + 1
    h = n * LH + 2 * padv
    box(ax, x, ytop - h, w, h, text, fc=fc, ec=ec, fs=fs, ls=ls)
    return ytop - h


fig, ax = plt.subplots(figsize=(7.4, 5.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 76)
ax.axis("off")
cols = [("data", 0.5, "1  Data"), ("prep", 26.0, "2  Preprocessing and\nleakage control"), ("train", 51.5, "3  Protocols, models\nand training"), ("eval", 77.0, "4  Evaluation")]
W = 22.5
for key, x, title in cols:
    ax.add_patch(FancyBboxPatch((x, 1), W, 74, boxstyle="round,pad=0,rounding_size=1.2", fc=C[key], ec=EDGE[key], lw=1.0))
    ax.text(x + W / 2, 71.0, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, linespacing=1.2)
for i in range(3):
    arrow(ax, cols[i][1] + W + 0.3, 38, cols[i + 1][1] - 0.3, 38)

# column 1
x, e = cols[0][1], EDGE["data"]
ax.text(x + W / 2, 64.4, "Training pool (5 datasets)", ha="center", fontsize=6.2, color=MUTED)
y = 62.2
for nm in ["EyePACS", "APTOS 2019", "DDR", "IDRiD", "DeepDRiD"]:
    y = abox(ax, x + 1.8, y, W - 3.6, nm, e, padv=1.3) - 1.2
y = abox(ax, x + 1.8, y - 3.0, W - 3.6, "MESSIDOR-2", e, ls=(0, (3, 2)), padv=1.3)
ax.text(x + W / 2, y - 4.0, "external test only,\nnever used in training", ha="center", va="center", fontsize=6.0, color=MUTED, linespacing=1.25)
ax.text(x + W / 2, 8.0, "53,415 images collected;\n52,945 after duplicate\nremoval; MESSIDOR-2\nadds 1,744 images", ha="center", va="center", fontsize=6.0, color=INK, linespacing=1.3)

# column 2
x, e = cols[1][1], EDGE["prep"]
texts = ["Crop to retina, pad to\nsquare, resize to 384 px",
         "Fingerprint duplicate\ncheck (cosine >= 0.95):\n401 pairs within datasets,\n0 across datasets",
         "Groups = duplicate links\n+ same patient:\n34,291 groups",
         "StratifiedGroupKFold (5)\nfolds 2-4 train, fold 0\nval, fold 1 internal test"]
y = 65.0
for k, t in enumerate(texts):
    yb = abox(ax, x + 1.2, y, W - 2.4, t, e)
    if k < len(texts) - 1:
        arrow(ax, x + W / 2, yb, x + W / 2, yb - 2.6)
        y = yb - 2.7
    else:
        ylast = yb
ax.text(x + W / 2, ylast - 5.0, "no image of a group appears\nin more than one fold", ha="center", va="center", fontsize=6.0, color=MUTED, linespacing=1.25)

# column 3
x, e = cols[2][1], EDGE["train"]
y = abox(ax, x + 1.2, 65.0, W - 2.4, "Protocol A\ntrain on EyePACS only", e) - 1.4
y = abox(ax, x + 1.2, y, W - 2.4, "Protocol B (x5)\npool four datasets,\nhold the fifth out", e) - 1.0
ax.text(x + W / 2, y - 2.0, "20,000 training images per\nrun (equal budget, A and B)", ha="center", va="center", fontsize=5.9, color=MUTED, linespacing=1.25)
y -= 4.0
for m in ["M1  DeiT-B (ImageNet)", "M2  DINOv2 ViT-B/14", "M3  RETFound-MAE ViT-L", "M4  ViT-L MAE (ImageNet)", "M5  RETFound-DINOv2 (MEH)", "M6  RETFound-MAE (MEH)"]:
    y = abox(ax, x + 1.2, y, W - 2.4, m, e, fs=5.3, padv=0.7) - 0.6
ax.text(x + W / 2, 4.2, "ordinal head, 10 epochs,\n3 seeds; 72 runs (M1-M4)\n+ 6 runs (M5, M6: A only)", ha="center", va="center", fontsize=5.9, color=INK, linespacing=1.25)

# column 4
x, e = cols[3][1], EDGE["eval"]
y = abox(ax, x + 1.2, 65.0, W - 2.4, "6 test sets\ninternal EyePACS fold,\nAPTOS, DDR, DeepDRiD,\nIDRiD, MESSIDOR-2", e, padv=1.4) - 1.4
y = abox(ax, x + 1.2, y, W - 2.4, "Metrics\nQWK (primary),\nreferable-DR AUC,\nsens. at 90/95% spec.,\nmacro-F1, ECE", e, padv=1.4) - 1.4
y = abox(ax, x + 1.2, y, W - 2.4, "Statistics\npaired patient-level\nbootstrap, Holm\ncorrection, |diff| >= 0.02", e, padv=1.4) - 1.4
abox(ax, x + 1.2, y, W - 2.4, "Supporting analyses\nnaive vs grouped split\nlinear probe\ndataset-identity probing\nlr and 30-epoch checks\nGrad-CAM", e, fs=5.9, padv=1.4)
save(fig, "fig1_overview")

# ============================================================ Figure 6: model and training pipeline
fig, ax = plt.subplots(figsize=(7.4, 2.7))
ax.set_xlim(0, 100)
ax.set_ylim(0, 37)
ax.axis("off")
blocks = [("Fundus image\n384 px\n(378 px for\npatch-14\nmodels)", 1.0, "data", 11.0),
          ("GPU augmentation\nrotation (full circle),\nzoom 0.9-1.1, flip,\nbrightness and\ncontrast 0.8-1.2", 15.0, "prep", 18.0),
          ("ViT encoder\nlayer-wise lr decay\nM1, M2, M5: class token\nM3, M4, M6: mean of patch\ntokens + LayerNorm", 37.0, "train", 21.0),
          ("Linear layer\n4 outputs\n(zero-initialised)", 62.0, "train", 13.0),
          ("Cumulative sigmoids\np_k = P(y > k-1)\nmonotone via cummin", 78.5, "eval", 20.5)]
for t, x0, key, w in blocks:
    box(ax, x0, 20.0, w, 14.0, t, fc=C[key], ec=EDGE[key], fs=6.0, lw=1.0)
for (t0, x0, k0, w0), (t1, x1, k1, w1) in zip(blocks[:-1], blocks[1:]):
    arrow(ax, x0 + w0 + 0.2, 27.0, x1 - 0.2, 27.0)
box(ax, 66.0, 5.5, 16.0, 8.0, "grade =\nclip(round(\u03a3 p), 0, 4)", fc="white", ec=EDGE["eval"], fs=5.8, pad=0.5)
box(ax, 84.0, 5.5, 15.0, 8.0, "referable score\ns_ref = 2nd output", fc="white", ec=EDGE["eval"], fs=5.8, pad=0.5)
arrow(ax, 82.0, 19.8, 77.0, 13.7)
arrow(ax, 95.0, 19.8, 91.5, 13.7)
ax.text(1.0, 15.0, "Loss: binary cross-entropy on the 4 logits,\ntargets t_k = 1[y > k-1]", fontsize=6.0, color=INK, va="center", linespacing=1.3)
ax.text(1.0, 6.5, "AdamW (wd 0.05), 1 warm-up epoch then cosine decay,\nbatch 32, bf16, drop path 0.1, grad clip 1.0;\nbest epoch by validation QWK; no test-time augmentation", fontsize=6.0, color=INK, va="center", linespacing=1.3)
save(fig, "fig6_model_training")

# ============================================================ Experimental design matrix (which data each configuration trains and tests on)
from matplotlib.patches import Rectangle
DS_COLS = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD", "MESSIDOR-2"]
ROWS = ["A", "B_EyePACS", "B_APTOS", "B_DDR", "B_DeepDRiD", "B_IDRiD"]
ROWLAB = {"A": "A   (EyePACS only)", "B_EyePACS": "B   EyePACS held out", "B_APTOS": "B   APTOS held out", "B_DDR": "B   DDR held out",
          "B_DeepDRiD": "B   DeepDRiD held out", "B_IDRiD": "B   IDRiD held out"}
TRAIN_FC, EXT_EC = "#0072B2", "#D55E00"
fig, ax = plt.subplots(figsize=(7.4, 3.2))
cw, ch = 1.55, 0.78
for r, cfg in enumerate(ROWS):
    held = None if cfg == "A" else cfg.split("_", 1)[1]
    for c, d in enumerate(DS_COLS):
        x, y = c * cw, -r * ch
        if d == "MESSIDOR-2":
            kind = "ext"
        elif cfg == "A":
            kind = "train" if d == "EyePACS" else "ext"
        else:
            kind = "ext" if d == held else "train"
        if kind == "train":
            ax.add_patch(Rectangle((x + 0.06, y + 0.08), cw - 0.12, ch - 0.16, fc=TRAIN_FC, ec="white", lw=0))
            ax.text(x + cw / 2, y + ch / 2, "train", ha="center", va="center", fontsize=6.4, color="white", linespacing=1.15)
        else:
            ax.add_patch(Rectangle((x + 0.06, y + 0.08), cw - 0.12, ch - 0.16, fc="white", ec=EXT_EC, lw=1.4,
                                   ls=(0, (3, 2)) if d == "MESSIDOR-2" else "-"))
            ax.text(x + cw / 2, y + ch / 2, "external test", ha="center", va="center", fontsize=6.0, color=INK, linespacing=1.15)
for c, d in enumerate(DS_COLS):
    ax.text(c * cw + cw / 2, ch + 0.08, d, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=INK)
for r, cfg in enumerate(ROWS):
    ax.text(-0.12, -r * ch + ch / 2, ROWLAB[cfg], ha="right", va="center", fontsize=6.8, color=INK)
ax.plot([-3.0, len(DS_COLS) * cw], [0.0, 0.0], color=LINE, lw=0.6)    # separates protocol A from the five B rows
ax.set_xlim(-3.1, len(DS_COLS) * cw + 0.05)
ax.set_ylim(-(len(ROWS) - 1) * ch - 0.95, ch + 0.45)
ax.axis("off")
ax.set_aspect("equal")
ax.text(-3.1, -(len(ROWS) - 1) * ch - 0.2, "Train = folds 2-4 of that dataset enter the 20,000-image training pool; fold 0 is used for validation and fold 1 as an\n"
        "internal test. External test = the whole dataset is unseen in training. MESSIDOR-2 (dashed) is never trained on.\n"
        "M1-M4 run all six configurations; M5 (RETFound-DINOv2) and M6 (RETFound-MAE, MEH) run protocol A only.", fontsize=5.8, color=MUTED, va="top")
save(fig, "fig_design_matrix")
