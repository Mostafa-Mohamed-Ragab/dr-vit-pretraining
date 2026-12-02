try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# TMIL with a stronger backbone: the TMILv4 multiple-instance design (896 px image cut into 16 tiles of 224 px, one
# feature per tile, position embedding + two attention blocks (GICB) + a linear layer over the 16 tile scores), with the
# tile encoder ViT-Small/16 (ImageNet-21k) replaced by RETFound-DINOv2 ViT-L/14 (retinal DINOv2 weights,
# YukunZhou/RETFound_dinov2_meh; position embedding resampled to 16 x 16 patches per tile, class-token feature).
# Trained on our clean APTOS split with the pipeline of train_retfound_clean.py: ordinal head (4 outputs), AdamW with
# encoder LR 5e-5 and layer-wise decay 0.8, aggregator LR 1e-4, weight decay 0.05, drop path 0.1, 5 warm-up epochs then
# cosine over 110 epochs, batch 16, flips/rotation/colour jitter at 896 px, 4-view flip TTA, best epoch = highest
# validation accuracy, 5 seeds. Settings fixed in advance. GPU: A100. Needs the Colab secret HF_TOKEN.
import os, glob, json, math, time, random, shutil
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm
from timm.optim import create_optimizer_v2
import sklearn.metrics as metrics

import torch as _t
if not _t.cuda.is_available():
    raise SystemExit("No GPU: Runtime > Change runtime type > L4 GPU, then run this cell again.")
ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
SPLIT = os.environ.get("SPLIT", f"{ROOT}/APTOS_clean")
IMG = int(os.environ.get("IMG", 896))           # whole image; cut into 4 x 4 tiles of IMG // 4
TILE = IMG // 4
AGG_LR = 1e-4
RES = os.environ.get("RES", f"{ROOT}/APTOS_clean_results/RETFound-MIL_ViT-L_{IMG}_e110")
LOCAL = os.environ.get("LOCAL", "/content/APTOS_clean")
SEEDS = [1, 2, 3, 4, 5]

MODEL = os.environ.get("ARCH", "vit_large_patch14_dinov2")
WEIGHTS = os.environ.get("WEIGHTS", "RETFound_dinov2_meh")
EPOCHS = int(os.environ.get("EPOCHS", 110))      # same epoch budget as TMIL
PATIENCE = int(os.environ.get("PATIENCE", 0))    # 0 = no early stopping: all 110 epochs, as TMIL
BATCH = int(os.environ.get("BATCH", 16))
LR, LAYER_DECAY, WD, WARMUP_EPOCHS, DROP_PATH = 5e-5, 0.8, 0.05, 5, 0.1
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"
SYNC = int(os.environ.get("SYNC", 25))         # Drive snapshot every 25 epochs (Drive allows about 750 GB of uploads a day)
LOCAL_CK = os.environ.get("LOCAL_CK", "/content/ckpt_retfound_mil")
WORKERS = min(8, os.cpu_count() or 2)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(RES, exist_ok=True)

# ------------------------------------------------------------------ data (same folders as the TMIL run)
for s in ["train", "val", "test"]:
    if not os.path.isdir(f"{LOCAL}/{s}"):
        shutil.rmtree(f"{LOCAL}/{s}_partial", ignore_errors=True)   # a copy cut off half-way is never used
        shutil.copytree(f"{SPLIT}/{s}", f"{LOCAL}/{s}_partial")
        os.rename(f"{LOCAL}/{s}_partial", f"{LOCAL}/{s}")


def listing(split):
    rows = [(p, int(os.path.basename(os.path.dirname(p)))) for p in sorted(glob.glob(f"{LOCAL}/{split}/*/*"))]
    return [r[0] for r in rows], np.array([r[1] for r in rows])


DATA = {s: listing(s) for s in ["train", "val", "test"]}
print({s: len(DATA[s][0]) for s in DATA}, "| test grades:", np.bincount(DATA["test"][1], minlength=5).tolist())

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
T_TRAIN = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(180),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
T_EVAL = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class DS(Dataset):
    def __init__(self, paths, labels, tf):
        self.p, self.y, self.tf = paths, labels, tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), int(self.y[i])


# ------------------------------------------------------------------ RETFound-DINOv2 weights
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception as e:
        print("Colab secret HF_TOKEN could not be read:", type(e).__name__, "-", e)


def load_retfound(img=None):
    img = img or TILE
    import re
    from huggingface_hub import hf_hub_download
    from timm.layers import resample_abs_pos_embed
    model = timm.create_model(MODEL, pretrained=False, num_classes=4, img_size=img, drop_path_rate=DROP_PATH,
                              global_pool="token")
    if not PRETRAINED:
        return model
    path = os.environ.get("WEIGHTS_FILE")
    if not path:
        if not HF_TOKEN:
            raise SystemExit("No Hugging Face token: add a Colab secret named HF_TOKEN (key icon, left bar), switch on "
                             "'Notebook access' for this notebook, then run the cell again.")
        print("HF token found (not shown); downloading", WEIGHTS)
        path = hf_hub_download(f"YukunZhou/{WEIGHTS}", f"{WEIGHTS}.pth", token=HF_TOKEN)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ck = ck.get("teacher", ck)
    sd = {}
    for k, v in ck.items():
        if not k.startswith("backbone."):
            continue                                            # drops the DINO / iBOT projection heads
        k = k[len("backbone."):]
        k = re.sub(r"^blocks\.\d+\.(\d+)\.", r"blocks.\1.", k)  # chunked blocks (blocks.<chunk>.<i>.) -> blocks.<i>.
        k = k.replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2.")
        if k == "mask_token":
            continue
        sd[k] = v
    if sd["pos_embed"].shape != model.pos_embed.shape:
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=model.patch_embed.grid_size, num_prefix_tokens=1)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if set(missing) - {"head.weight", "head.bias"} or unexpected:
        raise SystemExit(f"RETFound weights did not match the model: missing {missing}, unexpected {unexpected}")
    print(f"loaded {WEIGHTS}: {len(sd)} tensors, {tuple(model.patch_embed.grid_size)} patches")
    return model



# ------------------------------------------------------------------ TMIL design with a RETFound tile encoder
class Attention(nn.Module):
    # same as the Attention block in the TMIL code (model/MILv4.py)
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        self.num_heads, self.scale = num_heads, (dim // num_heads) ** -0.5
        self.qkv, self.proj = nn.Linear(dim, dim * 3, bias=qkv_bias), nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        a = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((a @ v).transpose(1, 2).reshape(B, N, C))


class TileMIL(nn.Module):
    # TMILv4 (MILv4.py): 16 tiles -> class token of each -> + position embedding -> attention (dim) -> linear to 128
    # -> attention (128) -> linear to 1 per tile -> linear over the 16 tile scores. Output: 4 ordinal logits.
    def __init__(self, vit):
        super().__init__()
        vit.reset_classifier(0)
        self.vit, d = vit, vit.num_features
        self.pos_embed = nn.Parameter(torch.zeros(1, 16, d))
        self.norm1, self.att1, self.MLP1 = nn.LayerNorm(d), Attention(d, 8), nn.Linear(d, 128)
        self.norm2, self.att2, self.MLP2 = nn.LayerNorm(128), Attention(128, 4), nn.Linear(128, 1)
        self.cls = nn.Linear(16, 4)

    def forward(self, x):
        B, C = x.shape[:2]
        t = x.unfold(2, TILE, TILE).unfold(3, TILE, TILE)            # B, C, 4 rows, 4 cols, TILE, TILE
        t = t.permute(0, 2, 3, 1, 4, 5).reshape(B * 16, C, TILE, TILE)  # tile order row by row, as TMIL's patchify
        y = self.vit.forward_features(t)[:, 0].reshape(B, 16, -1)
        y = y + self.pos_embed
        y = y + self.att1(self.norm1(y))
        y = self.MLP1(y)
        y = y + self.att2(self.norm2(y))
        return self.cls(self.MLP2(y).squeeze(-1))


def make_optimizer(model):
    from timm.optim import param_groups_layer_decay
    groups = param_groups_layer_decay(model.vit, weight_decay=WD, layer_decay=LAYER_DECAY)
    for gr in groups:
        gr["lr"] = LR * gr.pop("lr_scale")
    agg = [p for n, p in model.named_parameters() if not n.startswith("vit.")]
    groups.append({"params": agg, "lr": AGG_LR, "weight_decay": WD})
    return torch.optim.AdamW(groups, lr=LR, weight_decay=WD)

# ------------------------------------------------------------------ ordinal head: 4 logits = P(grade > k), k = 0..3
def ordinal_targets(y):
    return (y[:, None] > torch.arange(4, device=y.device)[None, :]).float()


def ordinal_outputs(c):
    # c: P(grade > k) for k = 0..3 (averaged over the test-time views)
    c = torch.cummin(c, dim=1).values                      # P(>0) >= P(>1) >= P(>2) >= P(>3)
    p = torch.cat([1 - c[:, :1], c[:, :-1] - c[:, 1:], c[:, -1:]], dim=1).clamp_min(0)
    p = p / p.sum(1, keepdim=True)                         # 5-class probabilities (for AUC)
    pred = (c > 0.5).sum(1)                                # predicted grade
    return pred, p


@torch.no_grad()
def predict(model, split):
    paths, y = DATA[split]
    dl = DataLoader(DS(paths, y, T_EVAL), batch_size=32, shuffle=False, num_workers=WORKERS, pin_memory=True)
    model.eval()
    P, PR = [], []
    for x, _ in dl:
        x = x.to(DEV, non_blocking=True)
        c = 0
        for v in (x, x.flip(3), x.flip(2), x.flip(2, 3)):       # 4-view flip test-time augmentation
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                c = c + torch.sigmoid(model(v).float()) / 4
        pr, p = ordinal_outputs(c)
        PR.append(pr.cpu().numpy()); P.append(p.cpu().numpy())
    return y, np.concatenate(PR), np.concatenate(P)


def tmil_metrics(y, pred, prob):
    # identical to model_test() in the TMIL code
    c = metrics.confusion_matrix(y, pred, labels=[0, 1, 2, 3, 4])
    return {"ACC": 100 * float((pred == y).mean()),
            "AUC": 100 * float(metrics.roc_auc_score(y, prob, multi_class="ovo")),
            "Kappa_quadratic": float(metrics.cohen_kappa_score(y, pred, weights="quadratic")),
            "Kappa_linear": float(metrics.cohen_kappa_score(y, pred, weights="linear")),
            "Sen": 100 * float(metrics.recall_score(y, pred, average="macro")),
            "confusion_matrix": c.tolist(), "n_test": int(len(y))}


def run(seed):
    out = f"{RES}/seed{seed}"
    if os.path.exists(f"{out}/test_metrics.json"):
        print("done already:", out)
        return
    os.makedirs(out, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = TileMIL(load_retfound()).to(DEV)
    if DEV == "cuda":
        model.vit.set_grad_checkpointing(True)
    opt = make_optimizer(model)
    paths, y = DATA["train"]
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(DS(paths, y, T_TRAIN), batch_size=BATCH, shuffle=True, drop_last=True, generator=g,
                    num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)
    steps, warm = EPOCHS * len(dl), WARMUP_EPOCHS * len(dl)
    base = [gr["lr"] for gr in opt.param_groups]
    best, log, step, t0, start = -1.0, [], 0, time.time(), 1
    # Checkpoints: written to the local disk after every epoch (fast, no Drive traffic) and mirrored to Drive every
    # SYNC epochs together with the best weights at that moment, so the Drive copy is always a consistent snapshot.
    # A failed Drive write only prints a warning; training goes on.
    loc = f"{LOCAL_CK}/seed{seed}"; os.makedirs(loc, exist_ok=True)
    l_ck, l_best = f"{loc}/ckpt_last.pt", f"{loc}/best_weights_fp16.pt"
    d_ck, d_best = f"{out}/ckpt_last.pt", f"{out}/ckpt_best_fp16.pt"
    for junk in [f"{out}/ckpt_tmp.pt", f"{out}/ckpt_best_tmp.pt"]:
        try:
            os.remove(junk)
        except OSError:
            pass
    src = None
    if os.path.exists(l_ck):
        src = l_ck                                       # same runtime: local checkpoint is the newest
    elif os.path.exists(d_ck):
        src = d_ck                                       # new runtime: last Drive snapshot
        b = d_best if os.path.exists(d_best) else f"{out}/best_weights_fp16.pt"   # (older version kept it here)
        try:
            shutil.copy(b, l_best)
        except OSError:
            pass
    if src:
        try:
            ck = torch.load(src, map_location="cpu", weights_only=False)
        except Exception as e:                           # e.g. a checkpoint cut off when Drive was full
            print(f"seed {seed}: checkpoint {src} is unreadable ({type(e).__name__}); starting this seed from epoch 1")
            for p in [src, l_best, d_best, f"{out}/best_weights_fp16.pt"]:
                try:
                    os.remove(p)
                except OSError:
                    pass
            src = None
    if src:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, step, best, log = ck["epoch"] + 1, ck["step"], ck["best"], ck["log"]
        t0 = time.time() - ck["seconds"]
        g.set_state(ck["rng_loader"]); torch.set_rng_state(ck["rng_torch"]); torch.cuda.set_rng_state_all(ck["rng_cuda"])
        np.random.set_state(ck["rng_np"]); random.setstate(ck["rng_py"])
        print(f"seed {seed}: resuming after epoch {ck['epoch']} (best val ACC so far {best:.2f})")
        del ck
        if not os.path.exists(l_best):
            best = -1.0                                  # best weights missing: the next epoch becomes the best so far

    def to_drive():
        try:
            shutil.copy(l_ck, f"{out}/ckpt_tmp.pt"); shutil.copy(l_best, f"{out}/ckpt_best_tmp.pt")
            os.replace(f"{out}/ckpt_best_tmp.pt", d_best); os.replace(f"{out}/ckpt_tmp.pt", d_ck)
            pd.DataFrame(log).to_csv(f"{out}/log.csv", index=False)
        except Exception as e:
            print(f"  warning: Drive snapshot failed ({type(e).__name__}: {e}); training continues, will retry")

    for ep in range(start, EPOCHS + 1):
        if PATIENCE and log and (ep - 1) - int(pd.DataFrame(log).val_ACC.idxmax() + 1) >= PATIENCE:
            print(f"seed {seed}: early stop after epoch {ep - 1} (no better val ACC for {PATIENCE} epochs)")
            break
        model.train()
        tl = 0.0
        for x, t in dl:
            f = step / max(1, warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * f
            x, t = x.to(DEV, non_blocking=True), t.to(DEV, non_blocking=True)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                lo = model(x)
            loss = F.binary_cross_entropy_with_logits(lo.float(), ordinal_targets(t))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item(); step += 1
        yv, pv, probv = predict(model, "val")
        acc = 100 * float((pv == yv).mean())
        kap = float(metrics.cohen_kappa_score(yv, pv, weights="quadratic"))
        log.append({"epoch": ep, "train_loss": tl / len(dl), "val_ACC": acc, "val_Kappa": kap})
        print(f"seed {seed} epoch {ep}/{EPOCHS}  loss {tl / len(dl):.4f}  val ACC {acc:.2f}  val kappa {kap:.4f}  "
              f"{(time.time() - t0) / 60:.1f} min")
        if acc > best:
            best = acc
            torch.save({k: v.half() for k, v in model.state_dict().items()}, l_best)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "step": step, "best": best,
                    "log": log, "seconds": time.time() - t0, "rng_loader": g.get_state(),
                    "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
                    "rng_np": np.random.get_state(), "rng_py": random.getstate()}, f"{loc}/ckpt_tmp.pt")
        os.replace(f"{loc}/ckpt_tmp.pt", l_ck)
        if ep % SYNC == 0:
            to_drive()
    model.load_state_dict({k: v.float() for k, v in torch.load(l_best).items()})
    yt, pt, probt = predict(model, "test")
    m = tmil_metrics(yt, pt, probt)
    m.update({"best_val_ACC": best, "best_epoch": int(pd.DataFrame(log).val_ACC.idxmax() + 1), "epochs_run": len(log),
              "minutes": (time.time() - t0) / 60})
    for tries in range(5):                               # results must reach Drive; retry a few times
        try:
            shutil.copy(l_best, f"{out}/best_weights_fp16.pt")
            pd.DataFrame(log).to_csv(f"{out}/log.csv", index=False)
            np.savez(f"{out}/test_predictions.npz", y=yt, pred=pt, prob=probt, paths=np.array(DATA["test"][0]))
            json.dump(m, open(f"{out}/test_metrics.json", "w"), indent=1)
            break
        except Exception as e:
            print(f"  warning: writing results to Drive failed ({e}); retrying in 60 s"); time.sleep(60)
    else:
        json.dump(m, open(f"{loc}/test_metrics.json", "w"), indent=1)
        raise SystemExit(f"Could not write results to Drive; they are in {loc}. Free Drive space and run the cell again.")
    for p in [d_ck, d_best, l_ck]:
        try:
            os.remove(p)                                 # seed finished: resume checkpoints no longer needed
        except OSError:
            pass
    print(f"seed {seed} TEST: ACC {m['ACC']:.2f}  AUC {m['AUC']:.2f}  Kappa {100 * m['Kappa_quadratic']:.2f}  Sen {m['Sen']:.2f}")


for s in SEEDS:
    run(s)


def summary(folder, pattern):
    rows = []
    for f in sorted(glob.glob(f"{folder}/{pattern}")):
        m = json.load(open(f))
        rows.append({"ACC": m["ACC"], "AUC": m["AUC"], "Kappa": 100 * m["Kappa_quadratic"], "Sen": m["Sen"]})
    if not rows:
        return None
    T = pd.DataFrame(rows)
    return T.agg(["mean", "std"]).T.apply(lambda r: f"{r['mean']:.1f} +/- {r['std']:.1f}", axis=1), len(T)


lines = [("TMILv4, published (random split)", pd.Series({"ACC": "85.6 +/- 1.4", "AUC": "95.6 +/- 0.7", "Kappa": "90.7 +/- 0.6", "Sen": "73.7 +/- 1.6"}), 5)]
tm = summary(f"{ROOT}/APTOS_clean_results/TMILv4", "TMILv4_clean_*/result/test_metrics.json")
if tm:
    lines.append(("TMILv4, clean split", *tm))
dv = summary(f"{ROOT}/APTOS_clean_results/DINOv2_ViT-B_518_e110", "seed*/test_metrics.json")
if dv:
    lines.append(("DINOv2 ViT-B 518 (110 ep), clean split", *dv))
rf = summary(RES, "seed*/test_metrics.json")
if rf:
    lines.append((f"TMIL design + RETFound-DINOv2 ViT-L tiles, {IMG} px (110 ep), clean split", *rf))
r1 = summary(f"{ROOT}/APTOS_clean_results/RETFound-DINOv2_ViT-L_518_e110", "seed*/test_metrics.json")
if r1:
    lines.insert(2, ("RETFound-DINOv2 ViT-L 518 (110 ep), clean split", *r1))
ef = summary(f"{ROOT}/APTOS_clean_results/EfficientNet-B5_456", "seed*/test_metrics.json")
if ef:
    lines.append(("EfficientNet-B5 456, clean split", *ef))
S = pd.DataFrame({name: s for name, s, n in lines}).T
S["runs"] = [n for _, _, n in lines]
print("\nAPTOS 2019, five grades (unit %, mean +/- SD over runs):")
print(S.to_string())
os.makedirs(f"{ROOT}/APTOS_clean_results", exist_ok=True)
S.to_csv(f"{ROOT}/APTOS_clean_results/comparison.csv")
