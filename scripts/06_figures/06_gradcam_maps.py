try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Where does each fine-tuned backbone look? (Figures 29 and 30)
#   - loads the selected weights of each model, Protocol A, seed 0 ({ROOT}/runs_384_20k/M*_A_s0/best_weights_fp16.pt)
#   - Grad-CAM on the patch tokens entering the LAST encoder block (output of the second-to-last block), for the referable-DR
#     score (logit of p(y >= 2)). At this point patch tokens still feed the class token through the last attention layer, so the
#     map works identically for class-token and mean-pooled models (after the last block, class-token models ignore patch tokens).
#   - images from MESSIDOR-2 (never used for training or selection), fixed choice: 4 referable + 1 grade 0
#   - quantitative: share of the map that falls on the black frame or the outer rim of the field of view (a non-retinal cue),
#     averaged over N_QUANT referable MESSIDOR-2 images. High share = the model uses acquisition/frame cues.
# Runs on CPU (about 1-2 min per model for the figure, N_QUANT images add ~2-4 s each per ViT-L) or much faster on a GPU.
# Safe to run in a SEPARATE notebook while training continues. Run after M6 (04b) has finished; models without weights are skipped.
# Outputs: {ROOT}/figures/fig29_attention_maps, fig30_border_attention ; {ROOT}/analysis_extra/border_attention.csv
import os, json, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
OUT = os.environ.get("OUT_DIR", f"{ROOT}/figures")
OUT_CSV = f"{ROOT}/analysis_extra"
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT_CSV, exist_ok=True)
RES = 384
SEED = 0
N_QUANT = int(os.environ.get("N_QUANT", 0)) or (200 if torch.cuda.is_available() else 40)
RIM_PX = 20                    # width of the outer rim of the field of view counted as "border" (at 384 px)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]
NAME = {"M1": "M1 DeiT-B", "M2": "M2 DINOv2 ViT-B", "M3": "M3 RETFound-MAE", "M4": "M4 MAE ImageNet", "M5": "M5 RETFound-DINOv2", "M6": "M6 RETFound-MAE (MEH)"}
COL = {"M1": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "M4": "#CC79A7", "M5": "#E69F00", "M6": "#56B4E9"}
m5_json = f"{ROOT}/weights/RETFound_dinov2_meh.json"
M5_TIMM = json.load(open(m5_json))["timm"] if os.path.exists(m5_json) else "vit_large_patch14_dinov2"
ARCH = {"M1": ("deit_base_patch16_224", 384, "token"), "M2": ("vit_base_patch14_dinov2", 378, "token"),
        "M3": ("vit_large_patch16_224", 384, "avg"), "M4": ("vit_large_patch16_224", 384, "avg"),
        "M5": (M5_TIMM, 378, "token"), "M6": ("vit_large_patch16_224", 384, "avg")}
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


class Net(nn.Module):                            # same structure as in the training files, built without downloading weights
    def __init__(self, arch, res, pool):
        super().__init__()
        self.res = res
        b = timm.create_model(arch, pretrained=False, num_classes=0, img_size=res)
        if pool == "avg":
            b.fc_norm = b.norm
            b.norm = nn.Identity()
            b.global_pool = "avg"
            b.use_fc_norm = True
        self.backbone = b
        self.head = nn.Linear(b.num_features, 4)

    def forward(self, x):
        if x.shape[-1] != self.res:
            x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False, antialias=True)
        return self.head(self.backbone(x))


def load_model(m):
    f = f"{ROOT}/runs_384_20k/{m}_A_s{SEED}/best_weights_fp16.pt"
    if not os.path.exists(f):
        return None
    net = Net(*ARCH[m])
    sd = torch.load(f, map_location="cpu")
    res = net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, strict=True)
    return net.to(DEVICE).eval()


def gradcam(net, img_u8):
    """img_u8: (384, 384, 3) uint8. Returns (cam 384x384 in [0, 1], p(referable))."""
    store = {}
    blk = net.backbone.blocks[-2]
    h = blk.register_forward_hook(lambda mod, i, o: store.__setitem__("t", o))
    x = torch.from_numpy(np.array(img_u8)).to(DEVICE).permute(2, 0, 1)[None].float() / 255.0
    x = (x - MEAN) / STD
    net.zero_grad(set_to_none=True)
    lg = net(x)
    tok = store["t"]
    tok.retain_grad()
    lg[0, 1].backward()                                   # logit of p(y >= 2): the referable score
    h.remove()
    npre = getattr(net.backbone, "num_prefix_tokens", 1)
    a, g = tok[0, npre:].detach(), tok.grad[0, npre:]
    w = g.mean(0)                                         # channel weights = mean gradient over patch tokens
    cam = F.relu(a @ w)
    gh, gw = net.backbone.patch_embed.grid_size
    cam = cam.reshape(1, 1, gh, gw)
    cam = F.interpolate(cam, size=(RES, RES), mode="bilinear", align_corners=False)[0, 0]
    p = torch.cummin(torch.sigmoid(lg.detach().float()), 1).values[0, 1].item()
    if float(cam.max()) <= 0:
        return None, p                                    # no positive evidence for "referable": no map, but keep the prediction
    cam = cam / cam.max()
    return cam.cpu().numpy(), p


def fov_masks(img_u8):
    fov = img_u8.max(axis=2) > 10
    inner = binary_erosion(fov, iterations=RIM_PX)
    return fov, inner


# ------------------------------------------------------------------ MESSIDOR-2 images
ms = pd.read_csv(f"{ROOT}/cache/messidor2_table.csv")
loc = "/content/cache/img384_messidor2.u8"
arr_path = loc if os.path.exists(loc) and os.path.getsize(loc) == len(ms) * RES * RES * 3 else f"{ROOT}/cache/img{RES}_messidor2.u8"
MS = np.memmap(arr_path, dtype=np.uint8, mode="r", shape=(len(ms), RES, RES, 3))
y = ms.label.values.astype(int)
rng = np.random.RandomState(7)
show = [int(rng.choice(np.where(y == g)[0])) for g in [2, 2, 3, 4]] + [int(rng.choice(np.where(y == 0)[0]))]
quant = rng.choice(np.where(y >= 2)[0], min(N_QUANT, int((y >= 2).sum())), replace=False)
print(f"figure images (MESSIDOR-2 rows): {show}; {len(quant)} referable images for the border share; device {DEVICE}")

maps, probs, rows = {}, {}, []
for m in MODELS:
    t0 = time.time()
    net = load_model(m)
    if net is None:
        print(f"{m}: no best_weights_fp16.pt for seed {SEED}, skipped")
        continue
    out = [gradcam(net, np.asarray(MS[i])) for i in show]
    maps[m] = [c if c is not None else np.zeros((RES, RES)) for c, _ in out]
    empty_fig = [c is None for c, _ in out]
    maps[m + "_empty"] = empty_fig
    probs[m] = [p if p is not None else float("nan") for _, p in out]
    shares, empty = [], 0
    for i in quant:
        img = np.asarray(MS[i])
        cam, _ = gradcam(net, img)
        if cam is None:                                   # no positive evidence for "referable" anywhere: no map
            empty += 1
            continue
        fov, inner = fov_masks(img)
        shares.append(float(cam[~inner].sum() / (cam.sum() + 1e-8)))     # frame + outer rim
    area = float(np.mean([(~fov_masks(np.asarray(MS[i]))[1]).mean() for i in quant[:20]]))
    rows.append(dict(model=m, n_images=len(shares), n_empty_maps=empty, border_share=float(np.mean(shares)), border_share_se=float(np.std(shares, ddof=1) / np.sqrt(len(shares))),
                     border_area_share=area))
    print(f"{m}: map mass on frame + rim {np.mean(shares) * 100:.1f}% (area {area * 100:.1f}%)  [{time.time() - t0:.0f} s]")
    del net
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
B = pd.DataFrame(rows)
B.to_csv(f"{OUT_CSV}/border_attention.csv", index=False)

# ------------------------------------------------------------------ Figure 29: maps
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
ms_ = [m for m in MODELS if m in maps]
fig, axes = plt.subplots(len(ms_) + 1, len(show), figsize=(7.4, 1.42 * (len(ms_) + 1)))
for j, i in enumerate(show):
    img = np.asarray(MS[i])
    axes[0, j].imshow(img)
    axes[0, j].set_title(f"grade {y[i]}", fontsize=7)
    for r, m in enumerate(ms_, 1):
        ax = axes[r, j]
        ax.imshow(img)
        ax.imshow(maps[m][j], cmap="inferno", alpha=0.55, vmin=0, vmax=1)
        ax.text(0.03, 0.04, f"p={probs[m][j]:.2f}" + ("  (no positive map)" if maps[m + "_empty"][j] else ""), transform=ax.transAxes,
                fontsize=5.8, color="white", bbox=dict(fc="black", ec="none", alpha=0.55, pad=1))
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
axes[0, 0].set_ylabel("MESSIDOR-2\nimage", fontsize=6.8)
for r, m in enumerate(ms_, 1):
    axes[r, 0].set_ylabel(NAME[m].replace(" ", "\n", 1), fontsize=6.6, color=COL[m], fontweight="bold")
fig.suptitle("Where the fine-tuned models look: Grad-CAM for the referable-DR score (protocol A, seed 0; p = predicted probability of grade >= 2)",
             x=0.01, ha="left", fontsize=7.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.985))
for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
    fig.savefig(f"{OUT}/fig29_attention_maps.{ext}", bbox_inches="tight", facecolor="white", **kw)
plt.close(fig)

# ------------------------------------------------------------------ Figure 30: share of the map on the frame / rim
fig, ax = plt.subplots(figsize=(6.4, 2.6))
xs = np.arange(len(B))
ax.bar(xs, B.border_share * 100, 0.62, color=[COL[m] for m in B.model], yerr=B.border_share_se * 100, error_kw=dict(lw=0.8, capsize=2))
for x, v, se in zip(xs, B.border_share * 100, B.border_share_se * 100):
    ax.text(x, v + se + 1.5, f"{v:.0f}%", ha="center", fontsize=6.5)
ax.axhline(B.border_area_share.mean() * 100, color="#555555", ls="--", lw=0.8)
ax.text(len(B) - 0.6, B.border_area_share.mean() * 100 + 0.8, "share of image area", fontsize=6.2, color="#555555", ha="right")
ax.set_xticks(xs)
ax.set_xticklabels([{"M1": "M1\nDeiT-B", "M2": "M2\nDINOv2 ViT-B", "M3": "M3\nRETFound-MAE", "M4": "M4\nMAE ImageNet",
                    "M5": "M5\nRETFound-\nDINOv2", "M6": "M6\nRETFound-\nMAE (MEH)"}.get(m, m) for m in B.model], fontsize=6.3)
ax.set_ylabel("Grad-CAM mass on frame\nand outer rim, %", fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#eeeeee", lw=0.5)
ax.set_axisbelow(True)
ax.set_title(f"Reliance on non-retinal regions, {N_QUANT} referable MESSIDOR-2 images (mean, SE; empty maps excluded)",
             fontsize=7.5, loc="left", fontweight="bold")
fig.tight_layout()
for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
    fig.savefig(f"{OUT}/fig30_border_attention.{ext}", bbox_inches="tight", facecolor="white", **kw)
plt.close(fig)
print(B.round(3).to_string(index=False))
print("saved fig29_attention_maps, fig30_border_attention and border_attention.csv")
