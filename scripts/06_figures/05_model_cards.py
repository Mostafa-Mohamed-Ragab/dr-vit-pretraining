try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Figure 28: one "card" per backbone (M1-M6): architecture, pretraining, pooling, cost, and its Protocol A results
# (QWK, mean of the seeds found) on the internal and external test sets. CPU only, seconds.
# Reads {ROOT}/runs_384_20k/M*_A_s*/metrics.json; models without finished runs show "results pending".
# Re-run after M6 has finished to fill its card. Output: {ROOT}/figures/fig28_model_cards.(png|pdf|tiff)
import os, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
OUT = os.environ.get("OUT_DIR", f"{ROOT}/figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
COL = {"M1": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "M4": "#CC79A7", "M5": "#E69F00", "M6": "#56B4E9"}
TESTS = [("int_EyePACS", "EyePACS\n(internal)"), ("ext_APTOS", "APTOS"), ("ext_DDR", "DDR"), ("ext_DeepDRiD", "DeepDRiD"),
         ("ext_IDRiD", "IDRiD"), ("ext_MESSIDOR2", "MESSIDOR-2")]
CARD = {
    "M1": dict(title="M1  DeiT-B/16", arch="ViT-B/16 | 86 M params | 577 tokens | 111 GFLOPs",
               pre="ImageNet-1k (1.28 M), supervised labels", pool="class token", res="384 px"),
    "M2": dict(title="M2  DINOv2 ViT-B/14", arch="ViT-B/14 | 86 M params | 730 tokens | 144 GFLOPs",
               pre="LVD-142M (142 M web images), DINOv2;\ndistilled from ViT-g/14", pool="class token", res="378 px"),
    "M3": dict(title="M3  RETFound-MAE (original)", arch="ViT-L/16 | 304 M params | 577 tokens | 382 GFLOPs",
               pre="0.9 M fundus (MEH-MIDAS + Kaggle EyePACS),\nMAE; initialised from ImageNet MAE", pool="mean of patch tokens", res="384 px"),
    "M4": dict(title="M4  MAE ViT-L/16 (ImageNet)", arch="ViT-L/16 | 304 M params | 577 tokens | 382 GFLOPs",
               pre="ImageNet-1k (1.28 M), MAE, no labels", pool="mean of patch tokens", res="384 px"),
    "M5": dict(title="M5  RETFound-DINOv2 (MEH)", arch="ViT-L/14 | 304 M params | 730 tokens | 494 GFLOPs",
               pre="0.9 M fundus (MEH-AlzEye), DINOv2;\ninitialised from DINOv2 (LVD-142M)", pool="class token", res="378 px"),
    "M6": dict(title="M6  RETFound-MAE (MEH)", arch="ViT-L/16 | 304 M params | 577 tokens | 382 GFLOPs",
               pre="0.9 M fundus (MEH-AlzEye), MAE;\ninitialised from ImageNet MAE", pool="mean of patch tokens", res="384 px"),
}


def results(m):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{ROOT}/runs_384_20k/{m}_A_s*/metrics.json"))]
    if not runs:
        return None, 0
    return {t: float(np.mean([r["evals"][t]["qwk"] for r in runs if t in r["evals"]])) for t, _ in TESTS
            if any(t in r["evals"] for r in runs)}, len(runs)


fig = plt.figure(figsize=(7.4, 6.4))
gs = fig.add_gridspec(2, 3, left=0.02, right=0.98, top=0.95, bottom=0.04, wspace=0.12, hspace=0.32)
for k, m in enumerate(["M1", "M2", "M3", "M4", "M5", "M6"]):
    c = CARD[m]
    sub = gs[k // 3, k % 3].subgridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.05)
    tx = fig.add_subplot(sub[0])
    tx.axis("off")
    tx.add_patch(plt.Rectangle((0, 0.84), 1, 0.16, transform=tx.transAxes, fc=COL[m], ec="none"))
    tx.text(0.03, 0.92, c["title"], transform=tx.transAxes, color="white", fontweight="bold", fontsize=8, va="center")
    tx.text(0.03, 0.74, c["arch"], transform=tx.transAxes, fontsize=6.4, va="top")
    tx.text(0.03, 0.55, "Pretraining:", transform=tx.transAxes, fontsize=6.4, va="top", fontweight="bold")
    tx.text(0.03, 0.42, c["pre"], transform=tx.transAxes, fontsize=6.4, va="top", linespacing=1.2)
    tx.text(0.03, 0.08, f"Pooling: {c['pool']}  |  input {c['res']}", transform=tx.transAxes, fontsize=6.4, va="bottom")
    ax = fig.add_subplot(sub[1])
    r, n = results(m)
    if r is None:
        ax.axis("off")
        ax.text(0.5, 0.5, "results pending", ha="center", va="center", fontsize=8, color="#888888", transform=ax.transAxes)
        continue
    labs = [lab for t, lab in TESTS if t in r]
    vals = [r[t] for t, _ in TESTS if t in r]
    xs = np.arange(len(vals))
    ax.bar(xs, vals, 0.65, color=COL[m])
    ax.bar(xs[:1], vals[:1], 0.65, color="white", ec=COL[m], hatch="////", lw=0.8)        # internal test set drawn hatched
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.004, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6)
    ax.set_ylim(0.6, 0.92)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9])
    ax.tick_params(labelsize=5.8, length=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=5.4, rotation=35, ha="right")
    ax.grid(axis="y", color="#eeeeee", lw=0.5)
    ax.set_axisbelow(True)
    if k % 3 == 0:
        ax.set_ylabel("QWK, protocol A", fontsize=6.2)
    ax.text(0.99, 0.97, f"{n} seed{'s' if n != 1 else ''}", transform=ax.transAxes, ha="right", va="top", fontsize=5.6, color="#666666")
fig.suptitle("The six backbones: architecture, pretraining and results (trained on EyePACS only; hatched bar = internal test)",
             x=0.02, ha="left", fontsize=8, fontweight="bold")
for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
    fig.savefig(f"{OUT}/fig28_model_cards.{ext}", bbox_inches="tight", facecolor="white", **kw)
plt.close(fig)
print("saved fig28_model_cards in", OUT)
