# Architecture figures for the paper (no data or GPU needed; runs anywhere in seconds).
#   fig25_vit_pipeline        : ViT backbone + our ordinal head, with the per-model numbers (patch, grid, depth, width, pooling)
#   fig26_pretraining         : the three pretraining objectives (supervised, MAE, DINOv2) as schematics
#   fig27_design_grid         : pretraining data x objective grid with the six backbones and the controlled comparisons
# Output: {ROOT}/figures on Drive (same folder as the other figures) as png (300 dpi), pdf and tiff.
import os
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle

OUT = os.environ.get("OUT_DIR", os.environ.get("ROOT", "/content/drive/MyDrive/datasets") + "/figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
INK, MUTED, LINE, FILL = "#222222", "#666666", "#9a9a9a", "#f3f3f3"
COL = {"M1": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "M4": "#CC79A7", "M5": "#E69F00", "M6": "#56B4E9"}


def save(fig, name):
    for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print("saved", name)


def box(ax, x, y, w, h, text, fc=FILL, ec=LINE, fs=7.5, bold=False, color=INK, r=0.02, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.0, style="-|>", ms=8, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


# ================================================================== Figure 25: ViT pipeline with ordinal head
fig = plt.figure(figsize=(7.4, 4.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.2)
ax.axis("off")

# input image as a disc split into a patch grid
cx, cy, R = 0.85, 4.35, 0.62
ax.add_patch(Circle((cx, cy), R, fc="#c9763a", ec="#7a3d14", lw=0.8))
ax.add_patch(Circle((cx + 0.22, cy + 0.05), 0.13, fc="#f2d08a", ec="none"))
for t in [-0.45, -0.15, 0.15, 0.45]:
    ax.plot([cx - R * 0.95, cx + R * 0.95], [cy + t, cy + t], color="white", lw=0.5, alpha=0.8)
    ax.plot([cx + t, cx + t], [cy - R * 0.95, cy + R * 0.95], color="white", lw=0.5, alpha=0.8)
ax.text(cx, cy - 0.85, "fundus image\n384 x 384 (M2, M5: 378)", ha="center", va="top", fontsize=7, color=MUTED)

# patch tokens
arrow(ax, 1.55, cy, 2.05, cy)
ax.text(1.8, cy + 0.12, "split", ha="center", fontsize=6.5, color=MUTED)
for i in range(6):
    ax.add_patch(Rectangle((2.1 + i * 0.2, cy - 0.09), 0.17, 0.18, fc="#e7b48d", ec="#7a3d14", lw=0.5))
ax.text(2.1 + 0.6, cy + 0.22, "patches", ha="center", fontsize=7)
ax.text(2.1 + 0.6, cy - 0.3, "16 px: 24 x 24 = 576\n14 px: 27 x 27 = 729", ha="center", va="top", fontsize=6.5, color=MUTED)

arrow(ax, 3.35, cy, 3.75, cy)
box(ax, 3.8, cy - 0.38, 1.25, 0.76, "linear patch\nembedding\n+ position\nembedding", fs=7)
ax.text(4.43, cy + 0.55, "+ [CLS] token", ha="center", fontsize=6.8, color=INK)
arrow(ax, 5.1, cy, 5.5, cy)

# encoder stack
ex, ew = 5.55, 1.75
for k in range(3):
    ax.add_patch(FancyBboxPatch((ex + 0.07 * k, cy - 0.55 - 0.07 * k), ew, 1.1, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="white" if k < 2 else "#eef3f8", ec=LINE, lw=0.9))
ax.text(ex + 0.14 + ew / 2, cy - 0.14, "Transformer\nencoder block", ha="center", va="center", fontsize=7.5, fontweight="bold")
ax.text(ex + 0.14 + ew / 2, cy - 0.5, "x L", ha="center", va="center", fontsize=8, color=MUTED)
ax.text(ex + 0.14 + ew / 2, cy + 0.85, "L = 12, width 768, 12 heads (ViT-B)\nL = 24, width 1024, 16 heads (ViT-L)", ha="center", fontsize=6.6, color=MUTED)
arrow(ax, ex + ew + 0.25, cy, ex + ew + 0.6, cy)

# pooling
px = 7.95
box(ax, px, cy + 0.08, 1.85, 0.5, "[CLS] token output\nM1, M2, M5", fs=6.8)
box(ax, px, cy - 0.58, 1.85, 0.5, "mean of patch tokens + LN\nM3, M4, M6 (MAE)", fs=6.8)
ax.text(px + 0.93, cy + 0.75, "pooling -> feature (768 / 1024)", ha="center", fontsize=6.8, fontweight="bold")

# encoder block detail (bottom left)
dy = 1.2
ax.text(0.15, 2.45, "a. Inside one encoder block (pre-norm, residual)", fontsize=7.5, fontweight="bold")
seq = [("Layer\nNorm", 0.62), ("multi-head\nself-attention", 0.98), ("+", 0.34), ("Layer\nNorm", 0.62), ("MLP\n4x width, GELU", 1.0), ("+", 0.34)]
x = 0.4
xs = []
for lab, w in seq:
    box(ax, x, dy, w, 0.62, lab, fs=6.4 if lab != "+" else 9, fc="#eef3f8" if lab != "+" else "white")
    xs.append((x, w))
    x += w + 0.2
arrow(ax, 0.1, dy + 0.31, xs[0][0], dy + 0.31, ms=6)
for (x0, w0), (x1, _) in zip(xs[:-1], xs[1:]):
    arrow(ax, x0 + w0, dy + 0.31, x1, dy + 0.31, ms=6)
arrow(ax, xs[5][0] + xs[5][1], dy + 0.31, xs[5][0] + xs[5][1] + 0.25, dy + 0.31, ms=6)
for xa, xb in [(0.22, xs[2][0] + xs[2][1] / 2), (xs[2][0] + xs[2][1] + 0.1, xs[5][0] + xs[5][1] / 2)]:   # residual paths
    ax.plot([xa, xa, xb], [dy + 0.31, dy + 0.92, dy + 0.92], color=MUTED, lw=0.8)
    arrow(ax, xb, dy + 0.92, xb, dy + 0.62, ms=6)
ax.text(0.15, dy - 0.25, "DINOv2 models (M2, M5) also scale each branch by a learned LayerScale vector before the addition.", fontsize=6.4, color=MUTED, va="top")

# ordinal head (bottom right)
hx = 6.15
ax.text(9.85, 2.45, "b. Ordinal head (all models)", fontsize=7.5, fontweight="bold", ha="right")
box(ax, hx, 1.45, 1.15, 0.7, "linear layer\nD -> 4 logits\n(zero init)", fs=6.5, fc="#fff4e6", ec="#e0a060")
arrow(ax, hx + 1.15, 1.8, hx + 1.35, 1.8, ms=6)
box(ax, hx + 1.35, 1.45, 1.25, 0.7, "sigmoid +\nrunning minimum\np(y > k), k = 0..3", fs=6.5, fc="#fff4e6", ec="#e0a060")
arrow(ax, hx + 2.6, 1.8, hx + 2.8, 1.8, ms=6)
box(ax, hx + 2.8, 1.45, 0.9, 0.7, "grade =\nround(sum p)\n0 to 4", fs=6.5, fc="#fff4e6", ec="#e0a060")
ax.text(hx, 1.25, "p(y >= 2) is the referable-DR score (AUC, sensitivity).\nLoss: binary cross-entropy on the 4 cumulative targets.", fontsize=6.4, color=MUTED, va="top")
arrow(ax, px + 0.4, cy - 0.6, hx + 0.57, 2.17, ls="--", ms=7)

# spec strip
ax.text(0.15, 0.3, "Per image, forward pass at our input size:  ViT-B/16 86 M parameters, 577 tokens, 111 GFLOPs (M1)  |  ViT-B/14 86 M, 730 tokens, 144 GFLOPs (M2)  |\n"
        "ViT-L/16 304 M, 577 tokens, 382 GFLOPs (M3, M4, M6)  |  ViT-L/14 304 M, 730 tokens, 494 GFLOPs (M5)", fontsize=6.4, color=INK, va="center")
save(fig, "fig25_vit_pipeline")


# ================================================================== Figure 26: pretraining objectives
fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.1))
for a in axes:
    a.set_xlim(0, 4)
    a.set_ylim(0, 4)
    a.axis("off")

# a. supervised (DeiT)
a = axes[0]
a.set_title("a. Supervised (M1)", fontsize=8, fontweight="bold", loc="left")
box(a, 0.15, 2.7, 1.0, 0.7, "labelled\nimage", fs=7)
arrow(a, 1.15, 3.05, 1.45, 3.05, ms=6)
box(a, 1.45, 2.7, 1.0, 0.7, "ViT", fs=7.5, fc="#e6f0f8", ec=COL["M1"], bold=True)
arrow(a, 2.45, 3.05, 2.75, 3.05, ms=6)
box(a, 2.75, 2.7, 1.1, 0.7, "1000 class\nscores", fs=7)
box(a, 1.0, 1.55, 2.4, 0.6, "cross-entropy with the\nImageNet class label", fs=6.8, fc="white")
arrow(a, 3.3, 2.7, 2.9, 2.15, ms=6)
a.text(0.15, 0.95, "Learns what separates the\n1000 object classes; needs\n1.28 M human labels.", fontsize=6.6, color=MUTED, va="top")

# b. MAE
a = axes[1]
a.set_title("b. Masked autoencoder (M3, M4, M6)", fontsize=8, fontweight="bold", loc="left")
for i in range(4):
    for j in range(4):
        vis = (i * 4 + j) % 4 == 1
        a.add_patch(Rectangle((0.15 + j * 0.24, 2.65 + i * 0.2), 0.22, 0.18, fc="#e7b48d" if vis else "#d9d9d9", ec="white", lw=0.4))
a.text(0.63, 2.45, "75% of patches\nmasked", ha="center", va="top", fontsize=6.3, color=MUTED)
arrow(a, 1.15, 3.05, 1.4, 3.05, ms=6)
box(a, 1.4, 2.7, 0.95, 0.7, "ViT\nencoder\n(visible\npatches)", fs=6.0, fc="#fbeee6", ec=COL["M3"], bold=False)
arrow(a, 2.35, 3.05, 2.6, 3.05, ms=6)
box(a, 2.6, 2.7, 0.75, 0.7, "light\ndecoder", fs=6.5)
arrow(a, 3.35, 3.05, 3.55, 3.05, ms=6)
for i in range(4):
    for j in range(2):
        a.add_patch(Rectangle((3.57 + j * 0.2, 2.65 + i * 0.2), 0.18, 0.18, fc="#e7b48d", ec="white", lw=0.4))
box(a, 1.0, 1.55, 2.4, 0.6, "pixel error on the\nmasked patches only", fs=6.8, fc="white")
arrow(a, 3.7, 2.62, 3.1, 2.15, ms=6)
a.text(0.15, 0.95, "Learns to reconstruct local\nimage content; no labels; the\ndecoder is discarded afterwards.", fontsize=6.6, color=MUTED, va="top")

# c. DINOv2
a = axes[2]
a.set_title("c. Self-distillation, DINOv2 (M2, M5)", fontsize=8, fontweight="bold", loc="left")
box(a, 0.1, 3.0, 0.8, 0.5, "view 1", fs=6.6)
box(a, 0.1, 2.2, 0.8, 0.5, "view 2\n+ mask", fs=6.2)
a.text(0.5, 3.62, "two augmented\ncrops of 1 image", ha="center", fontsize=6.2, color=MUTED)
arrow(a, 0.9, 3.25, 1.25, 3.25, ms=6)
arrow(a, 0.9, 2.45, 1.25, 2.45, ms=6)
box(a, 1.25, 3.0, 1.05, 0.5, "teacher ViT", fs=6.6, fc="#e6f4ee", ec=COL["M2"])
box(a, 1.25, 2.2, 1.05, 0.5, "student ViT", fs=6.6, fc="#e6f4ee", ec=COL["M2"], lw=1.6)
arrow(a, 1.78, 2.7, 1.78, 3.0, ms=6, ls="--")
a.text(1.9, 2.82, "EMA", fontsize=6, color=MUTED)
arrow(a, 2.3, 3.25, 2.65, 3.25, ms=6)
arrow(a, 2.3, 2.45, 2.65, 2.45, ms=6)
box(a, 2.65, 2.2, 1.25, 1.3, "match the\nprototype\ndistributions\n(image and\nmasked-patch\nlevel)", fs=6.3, fc="white")
a.text(0.1, 1.85, "Learns features that stay the same\nacross views and fill in masked\ntokens; no labels. The student is\nkept; the teacher is its moving\naverage. DINOv2 ViT-B (M2) is\ndistilled from a larger ViT-g.", fontsize=6.4, color=MUTED, va="top")
fig.tight_layout()
save(fig, "fig26_pretraining")


# ================================================================== Figure 27: data x objective grid
fig = plt.figure(figsize=(7.4, 3.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.4)
ax.axis("off")
cols = ["Supervised", "Masked autoencoder (MAE)", "Self-distillation (DINOv2)"]
rows = ["ImageNet-1k\n1.28 M natural images", "LVD-142M\n142 M curated web images",
        "Retinal: MEH-MIDAS\n+ Kaggle EyePACS (0.9 M)", "Retinal: MEH-AlzEye\n(0.9 M)"]
x0, y0, cw, rh = 2.35, 0.45, 2.45, 1.0
for j, c in enumerate(cols):
    ax.text(x0 + j * cw + cw / 2, y0 + 4 * rh + 0.2, c, ha="center", fontsize=8, fontweight="bold")
for i, r in enumerate(rows):
    yy = y0 + (3 - i) * rh
    ax.text(x0 - 0.12, yy + rh / 2, r, ha="right", va="center", fontsize=7.2)
    for j in range(3):
        ax.add_patch(Rectangle((x0 + j * cw, yy), cw, rh, fc="#fafafa" if (i + j) % 2 else "white", ec="#dddddd", lw=0.8))
ax.text(x0 - 0.12, y0 + 4 * rh + 0.2, "Pretraining data", ha="right", fontsize=8, fontweight="bold")
CELL = {"M1": (0, 0, "M1  DeiT-B/16"), "M4": (0, 1, "M4  MAE ViT-L/16"), "M2": (1, 2, "M2  DINOv2 ViT-B/14"),
        "M3": (2, 1, "M3  RETFound-MAE ViT-L/16"), "M6": (3, 1, "M6  RETFound-MAE ViT-L/16"), "M5": (3, 2, "M5  RETFound-DINOv2 ViT-L/14")}
centre = {}
for m, (i, j, lab) in CELL.items():
    yy = y0 + (3 - i) * rh
    bx, by, bw, bh = x0 + j * cw + 0.12, yy + 0.36, cw - 0.24, 0.46
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=COL[m], lw=1.6))
    ax.text(bx + bw / 2, by + bh / 2, lab, ha="center", va="center", fontsize=7, color=INK)
    centre[m] = (bx + bw / 2, by, by + bh, bx, bx + bw)
# controlled comparisons: arcs on the left edge of the MAE column (labels in the empty supervised cells) and one horizontal link
LBL = dict(fontsize=6.6, color=INK, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5))
def vlink(a_, b_, text, row):
    xa = centre[a_][3] + 0.15
    top, bot = centre[a_][1], centre[b_][2]                    # bottom of the upper box -> top of the lower box
    ax.add_patch(FancyArrowPatch((xa, top), (xa, bot), arrowstyle="<|-|>", mutation_scale=8, color=INK, lw=1.0, connectionstyle="arc3,rad=0.45"))
    ax.text(x0 + cw / 2, (top + bot) / 2, text, va="center", ha="center", **LBL)   # label in the empty supervised column, level with the arc
vlink("M4", "M3", "only the pretraining\ndata changes:\nImageNet vs retina", 1)
vlink("M3", "M6", "only the retinal\nimages change", 3)
yo = centre["M6"][2] + 0.04
ax.add_patch(FancyArrowPatch((centre["M6"][4], (centre["M6"][1] + centre["M6"][2]) / 2), (centre["M5"][3], (centre["M5"][1] + centre["M5"][2]) / 2),
                             arrowstyle="<|-|>", mutation_scale=9, color=INK, lw=1.2))
ax.text(x0 + 2 * cw, y0 + 0.18, "same images; recipe changes: MAE vs DINOv2", ha="center", va="center", **LBL)
ax.text(0.15, 0.12, "Each arrow joins two ViT-L backbones fine-tuned with the identical recipe that differ in one pretraining factor; patch size (14 vs 16 px) and pooling follow each\nmodel's pretraining recipe. M1 and M2 are reference points for supervised and generalist self-supervised pretraining. "
        "M3 and M6 start from ImageNet MAE weights, M5 from DINOv2 (LVD-142M) weights.", fontsize=6.2, color=MUTED, va="bottom")
save(fig, "fig27_design_grid")
print("saved fig25-fig27 in", OUT)
