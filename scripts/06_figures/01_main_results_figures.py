try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# 14: main result figures (Figures 2-5 and 5b of the paper). Run AFTER 09_final_analysis_cell.py. CPU, seconds.
#   fig2_protocolA         QWK and referable AUC, all six models, protocol A (patient-level 95% intervals)
#   fig3_pooling           protocol B versus A: (a) on the held-out dataset, (b) on MESSIDOR-2 (M1-M4)
#   fig4_messidor2         MESSIDOR-2, A and mean of B
#   fig5_M3_vs_M4          RETFound-MAE minus its ImageNet MAE control, paired differences
#   fig5b_objective_vs_data  objective (M5-M6), data (M3-M6), retinal vs ImageNet MAE (M6-M4), M5-M2
# Reads  {ROOT}/analysis_final/summary_final.csv  and  paired_final.csv
# Writes {OUT}/fig*.png (300 dpi), .pdf and .tiff   (BMC accepts TIFF, EPS and high-resolution PNG)

import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
SUM = f"{ROOT}/analysis_final/summary_final.csv"
PAIR = f"{ROOT}/analysis_final/paired_final.csv"
OUT = f"{ROOT}/figures"
os.makedirs(OUT, exist_ok=True)

MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]
LABEL = {"M1": "M1 DeiT-B (ImageNet)", "M2": "M2 DINOv2 ViT-B", "M3": "M3 RETFound-MAE ViT-L", "M4": "M4 ViT-L MAE (ImageNet)",
         "M5": "M5 RETFound-DINOv2 ViT-L (MEH)", "M6": "M6 RETFound-MAE ViT-L (MEH)"}
# Okabe-Ito colour-blind-safe palette, plus a marker per model so colour is never the only cue
COL = {"M1": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "M4": "#CC79A7", "M5": "#E69F00", "M6": "#56B4E9"}
MRK = {"M1": "o", "M2": "s", "M3": "D", "M4": "^", "M5": "P", "M6": "v"}
TESTS_A = [("int_EyePACS", "EyePACS\n(internal)"), ("ext_APTOS", "APTOS"), ("ext_DDR", "DDR"),
           ("ext_DeepDRiD", "DeepDRiD"), ("ext_IDRiD", "IDRiD"), ("ext_MESSIDOR2", "MESSIDOR-2")]
HELD = ["APTOS", "DDR", "DeepDRiD", "IDRiD", "EyePACS"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "axes.labelsize": 9, "legend.frameon": False, "figure.dpi": 100})


def save(fig, name):
    for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print("saved", name)


S = pd.read_csv(SUM)


def get(model, cfg, test, metric):
    r = S[(S.model == model) & (S.config == cfg) & (S.test == test) & (S.metric == metric)]
    return None if len(r) == 0 else r.iloc[0]


def forest(ax, rows, metric, xlabel):
    """rows = list of (label, cfg, test). One dot + 95% interval per model per row."""
    n = len(MODELS)
    off = np.linspace(-0.32, 0.32, n)
    for yi, (lab, cfg, test) in enumerate(rows):
        for k, m in enumerate(MODELS):
            r = get(m, cfg, test, metric)
            if r is None:
                continue
            y = yi + off[k]
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=COL[m], lw=1.4, solid_capstyle="round")
            ax.plot(r["mean"], y, MRK[m], color=COL[m], ms=4.5, mec="white", mew=0.5, zorder=3,
                    label=LABEL[m] if yi == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    (None if ax.yaxis_inverted() else ax.invert_yaxis())
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- Figure 2: Protocol A, QWK and referable AUC
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.4), sharey=True)
rows = [(lab, "A", t) for t, lab in TESTS_A]
forest(axes[0], rows, "qwk", "Quadratic weighted kappa")
forest(axes[1], rows, "auc_ref", "AUC, referable DR (grade >= 2)")
axes[0].set_title("a  QWK", loc="left", fontsize=9, fontweight="bold")
axes[1].set_title("b  Referable-DR AUC", loc="left", fontsize=9, fontweight="bold")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.1))
fig.suptitle("Protocol A: trained on EyePACS; mean of 3 seeds, 95% patient-level interval", x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
save(fig, "fig2_protocolA")

# ---------------------------------------------------------------- Figure 3: pooled (B) versus single source (A)
# (a) on the held-out dataset itself, (b) on MESSIDOR-2 for each B configuration (labelled by the dataset held out).
# Protocol B MESSIDOR-2 predictions exist for seeds 1 and 2 only, so those means are over two seeds.
fig, axes = plt.subplots(2, 4, figsize=(7.4, 5.6), gridspec_kw=dict(height_ratios=[4, 5]))
for j, m in enumerate(MODELS[:4]):     # pooled runs exist for M1-M4 only
    for row, hs in enumerate([HELD[:4], HELD]):
        ax = axes[row, j]
        for yi, h in enumerate(hs):
            test = f"ext_{h}" if row == 0 else "ext_MESSIDOR2"
            ra, rb = get(m, "A", test, "qwk"), get(m, f"B_{h}", test, "qwk")
            if ra is None or rb is None:
                continue
            ax.plot([ra["mean"], rb["mean"]], [yi, yi], color="#999999", lw=1, zorder=1)
            ax.plot(ra["mean"], yi, "o", color="white", mec=COL[m], mew=1.4, ms=6, zorder=2, label="A: EyePACS only" if yi == 0 else None)
            ax.plot(rb["mean"], yi, "o", color=COL[m], ms=6, zorder=3, label="B: pooled, named dataset held out" if yi == 0 else None)
        ax.set_yticks(range(len(hs)))
        ax.set_yticklabels(hs if j == 0 else [])
        ax.set_ylim(len(hs) - 0.5, -0.5)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("QWK")
        ax.margins(x=0.1)
        if row == 0:
            ax.set_title(m, fontsize=9, fontweight="bold", color=COL[m])
axes[0, 0].set_ylabel("Held-out dataset", fontsize=8.5)
axes[1, 0].set_ylabel("MESSIDOR-2, by dataset\nheld out in B", fontsize=8.5)
fig.text(0.01, 0.975, "(a) QWK on the held-out dataset", fontweight="bold", fontsize=9.5)
fig.text(0.01, 0.535, "(b) QWK on MESSIDOR-2", fontweight="bold", fontsize=9.5)
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.04, 1, 0.965), h_pad=3.2)
save(fig, "fig3_pooling")

# ---------------------------------------------------------------- Figure 4: MESSIDOR-2 (clean external test), A and B
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
for ax, metric, ttl in [(axes[0], "qwk", "QWK"), (axes[1], "auc_ref", "AUC, referable DR")]:
    for k, m in enumerate(MODELS):
        ra = get(m, "A", "ext_MESSIDOR2", metric)
        bs = [get(m, f"B_{h}", "ext_MESSIDOR2", metric) for h in HELD]
        bs = [b for b in bs if b is not None]
        if ra is not None:
            ax.errorbar(ra["mean"], k - 0.12, xerr=[[ra["mean"] - ra.ci_lo], [ra.ci_hi - ra["mean"]]], fmt=MRK[m], color=COL[m], ms=5, capsize=2,
                        label="A: EyePACS only" if k == 0 else None)
        if bs:
            v = np.mean([b["mean"] for b in bs])
            ax.plot(v, k + 0.12, MRK[m], color="white", mec=COL[m], mew=1.3, ms=5, label="B: mean of the five pooled configurations" if k == 0 else None)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([LABEL[m] for m in MODELS], fontsize=8)
    (None if ax.yaxis_inverted() else ax.invert_yaxis())
    ax.set_xlabel(ttl)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
from matplotlib.lines import Line2D
hh = [Line2D([], [], marker="o", color="#555555", ms=5, lw=1.2, label="A: trained on EyePACS only (mean, 95% interval)"),
      Line2D([], [], marker="o", color="white", mec="#555555", mew=1.3, ms=5, lw=0, label="B: mean over the five pooled configurations")]
fig.legend(handles=hh, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("MESSIDOR-2: external test never used in training (1,744 images)", x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0.02, 1, 0.93))
save(fig, "fig4_messidor2")

# ---------------------------------------------------------------- Figure 5: does retinal pretraining beat the size-matched control? (M3 minus M4, paired)
if os.path.exists(PAIR):
    P = pd.read_csv(PAIR)
    P = P[(P.metric == "qwk") & P.a.str.startswith("M4/") & P.b.str.startswith("M3/") & P.family.str.startswith("model pair, protocol")
          & P.a.str.endswith("@_384_20k")]
    if len(P):
        P = P.copy()
        def _lab(r):
            c = r.a.split("/")[1].split("@")[0]
            t = r.test.replace("ext_", "").replace("int_", "").replace("MESSIDOR2", "MESSIDOR-2")
            if c == "A":
                return f"A: {t}" + (" (internal)" if r.test.startswith("int_") else "")
            h = c[2:]
            return f"B, {h} held out" if h == t else f"B, {h} held out: tested on {t}"
        def _key(r):
            c = r.a.split("/")[1].split("@")[0]
            order = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD", "MESSIDOR2"]
            t = r.test.replace("ext_", "").replace("int_", "")
            held = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD"]
            h = c[2:] if c != "A" else ""
            return (0 if c == "A" else 1, order.index(t) if t in order else 9, held.index(h) if h in held else 0)
        P["label"] = P.apply(_lab, axis=1)
        P["_k"] = P.apply(_key, axis=1)
        P = P.sort_values("_k").reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(P) + 1.4))
        for yi, r in P.iterrows():
            sig = bool(r.meaningful)
            ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color="#D55E00", lw=1.5)
            ax.plot(r.diff_b_minus_a, yi, "D", color="#D55E00" if sig else "white", mec="#D55E00", ms=5.5, zorder=3)
        ax.axvline(0, color="#333333", lw=0.8)
        ax.set_yticks(range(len(P)))
        ax.set_yticklabels(P.label)
        (None if ax.yaxis_inverted() else ax.invert_yaxis())
        ax.set_xlabel("QWK difference (M3 minus M4)")
        ax.set_title("Right of zero favours RETFound; bars = 95% paired interval;\nfilled = meaningful (Holm p < 0.05, |diff| >= 0.02)", loc="left", fontsize=8)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        fig.suptitle("Retinal versus general pretraining at equal size", x=0.01, ha="left", fontsize=10, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save(fig, "fig5_M3_vs_M4")

# ---------------------------------------------------------------- Figure 5b: objective versus data (controlled pairs, protocol A)
    P0 = pd.read_csv(PAIR)
    P0 = P0[(P0.metric == "qwk") & (P0.family == "model pair, protocol A")]
    # (first, second, sign, title): the plotted value is sign x (second minus first)
    PANELS = [("M6", "M5", 1, "a  Objective: M5 - M6\nDINOv2 vs MAE,\nsame MEH images"),
              ("M3", "M6", -1, "b  Data: M3 - M6\nMAE; MEH + Kaggle\nvs MEH only"),
              ("M4", "M6", 1, "c  Domain: M6 - M4\nMAE; retinal vs\nImageNet images"),
              ("M2", "M5", 1, "d  M5 - M2\nDINOv2; retinal ViT-L\nvs generalist ViT-B")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.3), sharey=True, sharex=True)
    for ax, (ma, mb, sg, ttl) in zip(axes, PANELS):
        g = P0[P0.a.str.startswith(f"{ma}/") & P0.b.str.startswith(f"{mb}/")]
        ax.axvspan(-0.02, 0.02, color="#f0f0f0", lw=0, zorder=0)
        ax.axvline(0, color="#333333", lw=0.8)
        for yi, (t, lab) in enumerate(TESTS_A):
            r = g[g.test == t]
            if not len(r):
                continue
            r = r.iloc[0]
            d, lo, hi = sg * r.diff_b_minus_a, min(sg * r.ci_lo, sg * r.ci_hi), max(sg * r.ci_lo, sg * r.ci_hi)
            c = COL[mb if sg == 1 else ma]
            ax.plot([lo, hi], [yi, yi], color=c, lw=1.5, solid_capstyle="round")
            ax.plot(d, yi, "o", color=c if r.meaningful else "white", mec=c, mew=1.2, ms=5, zorder=3)
        ax.set_yticks(range(len(TESTS_A)))
        ax.set_yticklabels([lab.replace("\n", " ") for _, lab in TESTS_A], fontsize=7)
        (None if ax.yaxis_inverted() else ax.invert_yaxis())
        ax.set_title(ttl, loc="left", fontsize=6.6, fontweight="bold")
        ax.set_xlabel("QWK difference", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("Pretraining objective versus pretraining data (protocol A, paired patient-level 95% intervals)", x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.text(0.01, -0.03, "Filled = meaningful (Holm p < 0.05, interval excludes 0, |difference| >= 0.02); grey band = +/-0.02.", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig5b_objective_vs_data")
else:
    print("paired_final.csv not found: run 09_final_analysis_cell.py first; figures 5 and 5b skipped")

print(f"\nfigures in {OUT}")
