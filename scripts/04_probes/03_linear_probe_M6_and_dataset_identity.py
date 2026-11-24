# 13: M6 (RETFound-MAE, Moorfields data) frozen-feature analyses, so M6 joins the linear-probe table and the dataset-identity tables.
# GPU, about 20-30 min in total. Runs five parts in order, each one complete on its own:
#   part 1  linear probe for M6 (features once, 3 seeds)       -> runs_linprobe/M6_A_s*, features/M6_384.npz
#   part 2  dataset-identity probe, now M1-M6                  -> analysis_extra/dataset_identity.csv, fig23, fig24
#   part 3  + simple image statistics baseline                  -> dataset_identity_with_baseline.csv, fig23b
#   part 4  + untrained networks control                        -> dataset_identity_all.csv, fig23_dataset_identity_final
#   part 5  common circular mask, M1-M6 (M1-M5 from cache)      -> dataset_identity_masked.csv, fig23c
# M1-M5 are not recomputed: their saved features are reused. After this, re-run 09 so probe_final.csv includes M6.


# ====================================================================================================
# PART 1: linear probe M6
# ====================================================================================================
print("\n===== PART 1: linear probe M6 =====")
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

import os, re, json, time, math, shutil, copy, gc
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # only effective in a fresh runtime
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import threading, queue
import timm
from sklearn.metrics import cohen_kappa_score, roc_auc_score

# ------------------------------------------------------------------ settings
ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
CACHE_LOCAL = "/content/cache"
RES = 384
RETFOUND_PATH = f"{ROOT}/weights/RETFound_cfp.pth"
RETFOUND_DINOV2_PATH = f"{ROOT}/weights/RETFound_dinov2_meh.pth"   # prepared by m5_setup_weights_cell.py
EVAL_CAP = 10000        # max images per test set (fixed subsample, same as the main experiments)
BS = 32
LR_OVERRIDE = {}
DECAY_OVERRIDE = {}
RES_OVERRIDE = {}
COMPILE = False
CKPT_EVERY_MIN = 15
TEST = False            # CPU smoke test with tiny random models (not for real use)
# placeholders, set per plan item below
SPLIT_NOW = "grouped"
EPOCHS = 1

TAG = "_linprobe"
RUNS = f"{ROOT}/runs{TAG}"
FEAT_DIR = f"{ROOT}/features"
MODELS = ["M6"]   # M6 only: M1-M5 are already done
SEEDS = [0, 1, 2]
BUDGET, VAL_CAP = 20000, 2500          # same training pool as protocol A
WDS = [0.0, 1e-3, 1e-2, 1e-1]          # weight decay grid for the linear head, chosen on validation QWK
PROBE_EPOCHS, PROBE_BS, PROBE_LR = 40, 256, 1e-3
DATASETS = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD"]
CONFIGS = ["A", "B_EyePACS", "B_APTOS", "B_DDR", "B_DeepDRiD", "B_IDRiD"]
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = [2, 3, 4], 0, 1

# lr = peak learning rate of the top layer; decay = layer-wise lr decay
SPECS = {
    "M1": dict(name="DeiT-B (ImageNet, supervised)", timm="deit_base_patch16_224.fb_in1k", lr=1e-4, decay=0.75, ckpt=False, pool="token"),
    "M2": dict(name="DINOv2 ViT-B/14 (self-supervised)", timm="vit_base_patch14_dinov2.lvd142m", res=378, lr=1e-4, decay=0.75, ckpt=False, pool="token"),
    "M3": dict(name="RETFound ViT-L (retinal MAE)", timm="vit_large_patch16_224", lr=5e-5, decay=0.8, ckpt=False, pool="avg", retfound=True),
    "M4": dict(name="ViT-L MAE (ImageNet)", timm="vit_large_patch16_224.mae", lr=5e-5, decay=0.8, ckpt=False, pool="avg"),
    "M5": dict(name="RETFound-DINOv2 ViT-L/14 (retinal)", timm=json.load(open(f"{ROOT}/weights/RETFound_dinov2_meh.json"))["timm"] if os.path.exists(f"{ROOT}/weights/RETFound_dinov2_meh.json") else "vit_large_patch14_dinov2",
               res=378, lr=5e-5, decay=0.8, ckpt=False, pool="token", retfound_dinov2=True),
    "M6": dict(name="RETFound-MAE ViT-L (MEH data)", timm="vit_large_patch16_224", lr=5e-5, decay=0.8, ckpt=False, pool="avg", retfound=True,
               weights=f"{ROOT}/weights/RETFound_mae_meh.pth"),
}

for _k, _v in LR_OVERRIDE.items():
    SPECS[_k]["lr"] = _v
for _k, _v in DECAY_OVERRIDE.items():
    SPECS[_k]["decay"] = _v
for _k, _v in RES_OVERRIDE.items():
    SPECS[_k]["res"] = _v

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
if TEST:
    DEVICE = "cpu"

# ------------------------------------------------------------------ data
T = pd.read_csv(f"{CACHE_LOCAL}/cache_table.csv")
N = len(T)
ARR = np.memmap(f"{CACHE_LOCAL}/img{RES}.u8", dtype=np.uint8, mode="r", shape=(N, RES, RES, 3))
LABEL = T.label.values.astype(int)
DS = T.dataset.values
FOLD_GROUPED = T.fold.values
FOLD = FOLD_GROUPED.copy()
GROUP = T.group.values
print(f"{N} images in cache")

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def idx_of(ds, folds):
    return np.where((DS == ds) & np.isin(FOLD, folds))[0]


def waterfill(sizes, budget):
    # share the budget as equally as possible; small pools are used completely
    alloc = {k: 0 for k in sizes}
    left = dict(sizes)
    b = budget
    while len(left) > 0 and b > 0:
        share = b // len(left)
        small = [k for k, v in left.items() if v <= share]
        if len(small) == 0:
            for k in left:
                alloc[k] = share
            rem = b - share * len(left)
            for k in list(left)[:rem]:
                alloc[k] += 1
            break
        for k in small:
            alloc[k] = left[k]
            b -= left[k]
            del left[k]
    return alloc


def sample_pool(pools, budget, rng):
    # pools: {dataset: index array}. Returns a combined random sample following the water-filling rule
    alloc = waterfill({k: len(v) for k, v in pools.items()}, budget)
    out = []
    for k, v in pools.items():
        out.append(rng.choice(v, size=alloc[k], replace=False))
    return np.sort(np.concatenate(out)), alloc


def fixed_subset(idx, cap):
    # same subset for every run, whatever the seed
    if len(idx) <= cap:
        return np.sort(idx)
    r = np.random.default_rng(12345)
    return np.sort(r.choice(idx, size=cap, replace=False))


def make_split(cfg, seed):
    rng = np.random.default_rng(1000 + seed)
    if cfg == "A":
        train_ds = ["EyePACS"]
        held = None
    else:
        held = cfg.split("_", 1)[1]
        train_ds = [d for d in DATASETS if d != held]
    tr, tr_alloc = sample_pool({d: idx_of(d, TRAIN_FOLDS) for d in train_ds}, BUDGET, rng)
    va, _ = sample_pool({d: idx_of(d, [VAL_FOLD]) for d in train_ds}, VAL_CAP, rng)
    tests = {}
    for d in train_ds:
        tests[f"int_{d}"] = fixed_subset(idx_of(d, [TEST_FOLD]), EVAL_CAP)
    ext = [held] if held is not None else [d for d in DATASETS if d != "EyePACS"]
    for d in ext:
        tests[f"ext_{d}"] = fixed_subset(np.where(DS == d)[0], EVAL_CAP)
    return tr, va, tests, tr_alloc


# ------------------------------------------------------------------ model
import torch


def _pick_state_dict(ck):
    sd = ck
    for key in ["teacher", "model", "state_dict", "student"]:
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    return sd


def retfound_dinov2_keys(path):
    """Read the checkpoint and convert its keys to timm names. Returns (state_dict, has_registers)."""
    sd = _pick_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    new = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        changed = True
        while changed:                                   # strip wrapper prefixes in any order
            changed = False
            for pre in ["module.", "backbone.", "encoder.", "model.", "_orig_mod."]:
                if k.startswith(pre):
                    k, changed = k[len(pre):], True
        if k.startswith(("dino_head", "ibot_head", "head", "mask_token", "decoder", "fc_norm")):
            continue
        k = re.sub(r"^blocks\.\d+\.(\d+)\.", r"blocks.\1.", k)     # DINOv2 BlockChunk: blocks.<chunk>.<global index>.
        k = k.replace("register_tokens", "reg_token")
        k = k.replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2.")
        new[k] = v
    return new, "reg_token" in new


def load_retfound_dinov2(model, path):
    from timm.layers import resample_abs_pos_embed
    new, _ = retfound_dinov2_keys(path)
    if "pos_embed" in new and new["pos_embed"].shape != model.pos_embed.shape:
        g = model.patch_embed.grid_size
        n_old = new["pos_embed"].shape[1]
        n_pre = 1 if int(round((n_old - 1) ** 0.5)) ** 2 == n_old - 1 else 0     # class-token position kept apart
        print(f"resampling RETFound-DINOv2 pos_embed {tuple(new['pos_embed'].shape)} -> grid {g}")
        new["pos_embed"] = resample_abs_pos_embed(new["pos_embed"], new_size=g, num_prefix_tokens=n_pre)
    res = model.load_state_dict(new, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith("head")]
    print(f"RETFound-DINOv2 weights: {len(new)} tensors loaded, missing {bad[:8]}, unexpected {list(res.unexpected_keys)[:8]}")
    if bad or res.unexpected_keys:
        raise RuntimeError("RETFound-DINOv2 checkpoint does not match the timm model (see keys above)")


def load_retfound(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck
    for key in ["model", "state_dict", "teacher"]:
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    new = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        k = k.replace("module.", "")
        for pre in ["backbone.", "encoder.", "model.", "_orig_mod."]:
            if k.startswith(pre):
                k = k[len(pre):]
        if k.startswith("decoder") or k.startswith("mask_token") or k.startswith("head"):
            continue
        if k.startswith("fc_norm."):
            k = "norm." + k[len("fc_norm."):]
        new[k] = v
    if "pos_embed" in new and new["pos_embed"].shape != model.pos_embed.shape:
        from timm.layers import resample_abs_pos_embed
        g = model.patch_embed.grid_size
        print(f"resampling RETFound pos_embed {tuple(new['pos_embed'].shape)} -> grid {g}")
        new["pos_embed"] = resample_abs_pos_embed(new["pos_embed"], new_size=g, num_prefix_tokens=1)
    res = model.load_state_dict(new, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith("head")]
    print(f"RETFound weights: {len(new)} tensors loaded, missing {bad}, unexpected {list(res.unexpected_keys)[:5]}")
    if len(bad) > 0:
        raise RuntimeError("RETFound checkpoint does not match the ViT-L model (see missing keys above)")


class Net(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.res = spec.get("res", RES)
        if TEST:
            b = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, img_size=self.res)
        elif spec.get("retfound_dinov2"):
            b = timm.create_model(spec["timm"], pretrained=False, num_classes=0, img_size=self.res, drop_path_rate=0.1)
            load_retfound_dinov2(b, RETFOUND_DINOV2_PATH)
        elif spec.get("retfound"):
            b = timm.create_model(spec["timm"], pretrained=False, num_classes=0, img_size=self.res, drop_path_rate=0.1)
            wpath = spec.get("weights", RETFOUND_PATH)
            if not os.path.exists(wpath):
                raise FileNotFoundError(f"RETFound weights not found: {wpath}")
            load_retfound(b, wpath)
        else:
            kw = dict(pretrained=True, num_classes=0, img_size=self.res, drop_path_rate=0.1)
            b = timm.create_model(spec["timm"], **kw)
        if spec["pool"] == "avg":
            # MAE-style: mean of patch tokens, then the final norm (applied after pooling)
            b.fc_norm = b.norm
            b.norm = nn.Identity()
            b.global_pool = "avg"
            b.use_fc_norm = True
        self.backbone = b
        self.head = nn.Linear(b.num_features, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        if x.shape[-1] != self.res:
            x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False, antialias=True)
        return self.head(self.backbone(x))


def param_groups(net, lr, decay, wd=0.05):
    depth = len(net.backbone.blocks)
    groups = {}
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("head."):
            lid = depth + 1
        elif ".blocks." in n:
            lid = int(n.split(".blocks.")[1].split(".")[0]) + 1
        elif n.startswith("backbone.") and any(t in n for t in ["cls_token", "pos_embed", "patch_embed", "reg_token"]):
            lid = 0
        else:
            lid = depth + 1
        no_wd = p.ndim == 1 or "pos_embed" in n or "cls_token" in n
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = dict(params=[], lr_scale=decay ** (depth + 1 - lid), weight_decay=0.0 if no_wd else wd)
        groups[key]["params"].append(p)
    return list(groups.values())


# ------------------------------------------------------------------ augmentation and loss
def to_input(xb, aug):
    xb = xb if torch.is_tensor(xb) else torch.from_numpy(xb)
    x = xb.to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if aug:
        B = x.shape[0]
        ang = (torch.rand(B, device=DEVICE) * 2 - 1) * math.pi
        sc = 1.0 / (0.9 + 0.2 * torch.rand(B, device=DEVICE))
        fx = (torch.rand(B, device=DEVICE) < 0.5).float() * 2 - 1
        c, s = torch.cos(ang) * sc, torch.sin(ang) * sc
        theta = torch.stack([torch.stack([c * fx, -s, torch.zeros_like(c)], 1),
                             torch.stack([s * fx, c, torch.zeros_like(c)], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        br = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=DEVICE)
        ct = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=DEVICE)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * ct + m) * br
        x = x.clamp(0, 1)
    return (x - MEAN) / STD


def ordinal_targets(y):
    k = torch.arange(4, device=y.device).view(1, 4)
    return (y.view(-1, 1) > k).float()


def probs_from_logits(lg):
    p = torch.sigmoid(lg.float())
    return torch.cummin(p, dim=1).values


# ------------------------------------------------------------------ metrics
def ece_binary(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if m.sum() > 0:
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def metrics_from(p, y):
    grade = np.clip(np.rint(p.sum(axis=1)), 0, 4).astype(int)
    ref = (y >= 2).astype(int)
    pref = p[:, 1]
    out = dict(n=int(len(y)),
               qwk=float(cohen_kappa_score(y, grade, weights="quadratic", labels=[0, 1, 2, 3, 4])),
               acc=float((grade == y).mean()),
               ece_ref=ece_binary(pref, ref))
    out["auc_ref"] = float(roc_auc_score(ref, pref)) if 0 < ref.sum() < len(ref) else float("nan")
    return out


def prefetch(make_batch, n, depth=4):
    # runs make_batch(i) for i in range(n) in a background thread so the GPU does not wait for the CPU
    q = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.5)
                return
            except queue.Full:
                pass

    def work():
        try:
            for i in range(n):
                if stop.is_set():
                    return
                put(make_batch(i))
        except Exception as e:
            put(e)

    threading.Thread(target=work, daemon=True).start()
    try:
        for _ in range(n):
            item = q.get()
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()


def to_cpu_tensor(a):
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t.pin_memory() if DEVICE == "cuda" else t


def mem_available():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 4e9


@torch.no_grad()
def predict(net, idx, bs=128):
    net.eval()
    out = []
    nb = (len(idx) + bs - 1) // bs
    for xb in prefetch(lambda i: to_cpu_tensor(ARR[idx[i * bs:(i + 1) * bs]]), nb):
        x = to_input(xb, False)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
            lg = net(x)
        out.append(probs_from_logits(lg).cpu().numpy())
    return np.concatenate(out) if len(out) > 0 else np.zeros((0, 4))


# ------------------------------------------------------------------ one run
def train_one(mkey, cfg, seed, spec, pilot_steps=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, tests, alloc = make_split(cfg, seed)
    net = Net(spec).to(DEVICE)
    if spec["ckpt"] and hasattr(net.backbone, "set_grad_checkpointing"):
        net.backbone.set_grad_checkpointing(True)
    groups = param_groups(net, spec["lr"], spec["decay"])
    for g in groups:
        g["base_lr"] = spec["lr"] * g["lr_scale"]
        g["lr"] = g["base_lr"]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), fused=(DEVICE == "cuda"))
    fwd = torch.compile(net) if COMPILE else net
    # small training sets are loaded into RAM; big ones (high resolution) are read from the disk cache per batch
    Xtr = ARR[tr] if len(tr) * RES * RES * 3 < 0.4 * mem_available() else None
    ytr = LABEL[tr]
    steps_per_epoch = len(tr) // BS
    total = steps_per_epoch * EPOCHS
    warm = steps_per_epoch
    best = (-9, -1, None)
    hist = []
    step = 0
    t_train = 0.0
    n_img = 0
    before = 0.0
    start_ep = 0
    ckpt_path = f"{RUNS}/ckpt/{mkey}_{cfg}_s{seed}.pt"
    if pilot_steps is None and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start_ep, step, best, hist = ck["epoch"], ck["step"], ck["best"], ck["hist"]
        t_train, n_img, before = ck["t_train"], ck["n_img"], ck["elapsed"]
        print(f"    resuming from epoch {start_ep} (checkpoint found)")
        del ck
    t_start = time.time()
    last_save = time.time()
    for ep in range(start_ep, EPOCHS):
        net.train()
        perm = np.random.default_rng(seed * 1000 + ep).permutation(len(tr))
        tl = torch.zeros((), device=DEVICE)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        te = time.time()

        def make_train_batch(b, perm=perm):
            sel = np.sort(perm[b * BS:(b + 1) * BS])
            xb = Xtr[sel] if Xtr is not None else ARR[tr[sel]]
            return to_cpu_tensor(xb), to_cpu_tensor(ytr[sel])

        for b, (xb, yb) in enumerate(prefetch(make_train_batch, steps_per_epoch)):
            mult = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult
            x = to_input(xb, True)
            y = yb.to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                lg = fwd(x)
            loss = F.binary_cross_entropy_with_logits(lg.float(), ordinal_targets(y))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tl += loss.detach()
            step += 1
            if pilot_steps is not None:
                if step == 5:
                    if DEVICE == "cuda":
                        torch.cuda.synchronize()
                    tp = time.time()
                if step == 5 + pilot_steps:
                    if DEVICE == "cuda":
                        torch.cuda.synchronize()
                    rate = pilot_steps * BS / (time.time() - tp)
                    return dict(train_img_s=rate)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - te
        tl = float(tl)
        n_img += steps_per_epoch * BS
        pv = predict(net, va)
        mv = metrics_from(pv, LABEL[va])
        hist.append(dict(epoch=ep + 1, loss=tl / steps_per_epoch, val_qwk=mv["qwk"], val_auc=mv["auc_ref"]))
        print(f"    ep {ep + 1}/{EPOCHS}  loss {tl / steps_per_epoch:.4f}  val QWK {mv['qwk']:.4f}  val AUC {mv['auc_ref']:.4f}")
        if mv["qwk"] > best[0]:
            best = (mv["qwk"], ep + 1, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        if pilot_steps is None and ep + 1 < EPOCHS and time.time() - last_save > CKPT_EVERY_MIN * 60:
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), epoch=ep + 1, step=step, best=best, hist=hist,
                            t_train=t_train, n_img=n_img, elapsed=before + time.time() - t_start), ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            last_save = time.time()
    net.load_state_dict(best[2])
    run_dir = f"{RUNS}/{mkey}_{cfg}_s{seed}"
    os.makedirs(run_dir, exist_ok=True)
    evals = {}
    t_eval0 = time.time()
    for name, idx in tests.items():
        p = predict(net, idx)
        evals[name] = metrics_from(p, LABEL[idx])
        np.savez_compressed(f"{run_dir}/preds_{name}.npz", idx=idx, y=LABEL[idx], p=p.astype(np.float32))
    res = dict(model=mkey, model_name=spec["name"], config=cfg, seed=seed, epochs=EPOCHS, budget=BUDGET, res=RES, split=SPLIT_NOW, val_cap=VAL_CAP, model_res=spec.get("res", RES), lr=spec["lr"], decay=spec["decay"],
               n_train=int(len(tr)), n_val=int(len(va)), train_alloc={k: int(v) for k, v in alloc.items()},
               best_epoch=int(best[1]), best_val_qwk=float(best[0]), history=hist, evals=evals,
               train_img_s=n_img / t_train, train_min=(before + time.time() - t_start) / 60, eval_s=time.time() - t_eval0)
    tmp = f"{run_dir}/metrics.json.tmp"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, f"{run_dir}/metrics.json")
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    del net, opt, best
    return res


def run_safe(mkey, cfg, seed, pilot_steps=None):
    spec = copy.deepcopy(SPECS[mkey])
    try:
        return train_one(mkey, cfg, seed, spec, pilot_steps)
    except torch.cuda.OutOfMemoryError:
        pass
    # the retry is outside the except block so the failed attempt's memory can be freed first
    print("    out of memory: retrying with gradient checkpointing (slower)")
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    SPECS[mkey]["ckpt"] = True
    spec["ckpt"] = True
    return train_one(mkey, cfg, seed, spec, pilot_steps)




# ------------------------------------------------------------------ split variants and leakage report
def naive_folds():
    # same fold sizes as the real split, but images are assigned at random: patients / duplicate groups are NOT kept together
    from sklearn.model_selection import StratifiedKFold
    f = np.zeros(N, dtype=int)
    for d in DATASETS:
        ii = np.where(DS == d)[0]
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        for k, (_, te) in enumerate(skf.split(ii, LABEL[ii])):
            f[ii[te]] = k
    return f


def leak_flags(fold_arr):
    # for every image of the test fold: does another image of the same group (same patient or duplicate link) sit in the training folds?
    out = {}
    for d in DATASETS:
        trg = set(GROUP[(DS == d) & np.isin(fold_arr, TRAIN_FOLDS)].tolist())
        te = np.where((DS == d) & (fold_arr == TEST_FOLD))[0]
        fl = np.array([g in trg for g in GROUP[te].tolist()], dtype=bool)
        out[d] = (te, fl)
    return out


# ------------------------------------------------------------------ linear probe: frozen backbone, features extracted once
if TEST:
    EVAL_CAP = 40
    BUDGET, VAL_CAP, PROBE_EPOCHS = 64, 32, 3
os.makedirs(RUNS, exist_ok=True)
os.makedirs(FEAT_DIR, exist_ok=True)


@torch.no_grad()
def extract(net, idx, bs=128):
    net.eval()
    out = []
    nb = (len(idx) + bs - 1) // bs
    for xb in prefetch(lambda i: to_cpu_tensor(ARR[idx[i * bs:(i + 1) * bs]]), nb):
        x = to_input(xb, False)
        if x.shape[-1] != net.res:
            x = F.interpolate(x, size=(net.res, net.res), mode="bilinear", align_corners=False, antialias=True)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
            f = net.backbone(x)
        out.append(f.float().cpu().numpy())
    return np.concatenate(out)


def needed_indices():
    # every image any seed can use: EyePACS folds 0,2,3,4 (training pool + validation) and all test sets of protocol A
    need = set(idx_of("EyePACS", TRAIN_FOLDS + [VAL_FOLD]).tolist())
    _, _, tests, _ = make_split("A", 0)
    for v in tests.values():
        need |= set(v.tolist())
    return np.array(sorted(need))


def train_head(Xtr, ytr, Xva, yva, wd, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    D = Xtr.shape[1]
    head = nn.Linear(D, 4).to(DEVICE)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=PROBE_LR, weight_decay=wd)
    n = Xtr.shape[0]
    spe = max(1, n // PROBE_BS)
    total = spe * PROBE_EPOCHS
    step = 0
    best = (-9, None)
    for ep in range(PROBE_EPOCHS):
        perm = torch.randperm(n, generator=g).to(DEVICE)
        for b in range(spe):
            sel = perm[b * PROBE_BS:(b + 1) * PROBE_BS]
            for gr in opt.param_groups:
                gr["lr"] = PROBE_LR * 0.5 * (1 + math.cos(math.pi * step / total))
            loss = F.binary_cross_entropy_with_logits(head(Xtr[sel]), ordinal_targets(ytr[sel]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        with torch.no_grad():
            pv = probs_from_logits(head(Xva)).cpu().numpy()
        q = metrics_from(pv, yva.cpu().numpy())["qwk"]
        if q > best[0]:
            best = (q, {k: v.detach().clone() for k, v in head.state_dict().items()})
    head.load_state_dict(best[1])
    return head, best[0]


for mkey in MODELS:
    todo = [s_ for s_ in SEEDS if not os.path.exists(f"{RUNS}/{mkey}_A_s{s_}/metrics.json")]
    if not todo:
        print(f"{mkey}: all seeds done")
        continue
    fpath = f"{FEAT_DIR}/{mkey}_{RES}{'_test' if TEST else ''}.npz"
    need = needed_indices()
    if os.path.exists(fpath):
        z = np.load(fpath)
        ok = np.array_equal(z["idx"], need)
    else:
        ok = False
    if ok:
        feats = z["feat"]
        print(f"{mkey}: features loaded from {fpath}")
    else:
        print(f"{mkey}: extracting features for {len(need)} images")
        t0 = time.time()
        net = Net(SPECS[mkey]).to(DEVICE)
        feats = extract(net, need)
        del net
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        np.savez(fpath, idx=need, feat=feats.astype(np.float32))
        print(f"  features {feats.shape} in {(time.time() - t0) / 60:.1f} min")
    pos = np.full(N, -1, dtype=np.int64)
    pos[need] = np.arange(len(need))
    for seed in todo:
        tr, va, tests, alloc = make_split("A", seed)
        Ftr = torch.tensor(feats[pos[tr]], device=DEVICE)
        mu, sd = Ftr.mean(0, keepdim=True), Ftr.std(0, keepdim=True) + 1e-6
        norm = lambda a: (torch.tensor(feats[pos[a]], device=DEVICE) - mu) / sd
        Xtr, Xva = (Ftr - mu) / sd, norm(va)
        ytr, yva = torch.tensor(LABEL[tr], device=DEVICE), torch.tensor(LABEL[va], device=DEVICE)
        best = (-9, None, None)
        for wd in WDS:
            head, q = train_head(Xtr, ytr, Xva, yva, wd, seed)
            if q > best[0]:
                best = (q, wd, head)
        run_dir = f"{RUNS}/{mkey}_A_s{seed}"
        os.makedirs(run_dir, exist_ok=True)
        evals = {}
        with torch.no_grad():
            for name, idx in tests.items():
                p = probs_from_logits(best[2](norm(idx))).cpu().numpy()
                evals[name] = metrics_from(p, LABEL[idx])
                np.savez_compressed(f"{run_dir}/preds_{name}.npz", idx=idx, y=LABEL[idx], p=p.astype(np.float32))
        res = dict(model=mkey, model_name=SPECS[mkey]["name"] + " [linear probe]", config="A", seed=seed, probe=True, best_wd=best[1],
                   epochs=PROBE_EPOCHS, budget=BUDGET, res=RES, n_train=int(len(tr)), n_val=int(len(va)), best_val_qwk=float(best[0]), evals=evals)
        json.dump(res, open(f"{run_dir}/metrics.json", "w"), indent=1)
        print(f"  {mkey} seed {seed}: wd {best[1]}, val QWK {best[0]:.3f}.  " + "  ".join(f"{n}: QWK {v['qwk']:.3f}" for n, v in evals.items()))
print("linear probe finished")


# ====================================================================================================
# PART 2: dataset-identity probe
# ====================================================================================================
print("\n===== PART 2: dataset-identity probe =====")
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Dataset-identity probing on FROZEN features (no GPU needed). Reuses the features saved by linear_probe_cell.py
# ({ROOT}/features/M*_384.npz). Question: how easily can each pretrained backbone tell which dataset an image came from?
# High accuracy = strong acquisition/dataset signature in the representation (a plausible cause of poor transfer).
#   - balanced sample of up to 600 images per dataset, grouped 5-fold CV (no patient/duplicate group in train and test)
#   - logistic regression on standardised features; balanced accuracy (chance = 1/5)
#   - repeated on grade-0 images only, so that differences in grade composition cannot explain the result
# Outputs: {ROOT}/analysis_extra/dataset_identity.csv, figures fig23_dataset_identity and fig24_tsne

import os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
warnings.filterwarnings("ignore")

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
RES = 384
FEAT_DIR = f"{ROOT}/features"
OUT_CSV = f"{ROOT}/analysis_extra"
OUT = os.environ.get("OUT_DIR", f"{ROOT}/figures")
os.makedirs(OUT_CSV, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]   # M5 is skipped until its features exist (linear_probe_m5_cell.py)
LABEL = {"M1": "M1 DeiT-B (ImageNet)", "M2": "M2 DINOv2 ViT-B", "M3": "M3 RETFound-MAE ViT-L", "M4": "M4 ViT-L MAE (ImageNet)", "M5": "M5 RETFound-DINOv2 ViT-L", "M6": "M6 RETFound-MAE ViT-L (MEH)"}
COL = {"M1": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "M4": "#CC79A7", "M5": "#E69F00", "M6": "#56B4E9"}
DATASETS = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD"]
DCOL = {"EyePACS": "#0072B2", "APTOS": "#E69F00", "DDR": "#009E73", "DeepDRiD": "#CC79A7", "IDRiD": "#D55E00"}
DMRK = {"EyePACS": "o", "APTOS": "s", "DDR": "^", "DeepDRiD": "D", "IDRiD": "v"}
PER_DS, PER_DS_TSNE, SEED = 600, 300, 0

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "legend.frameon": False})


def save(fig, name):
    for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print("saved", name)


tab = next(f for f in [f"{ROOT}/cache/cache_table_{RES}.csv", f"{ROOT}/cache/cache_table.csv", f"{ROOT}/unified/final_table.csv"] if os.path.exists(f))
T = pd.read_csv(tab).reset_index(drop=True)
print("table:", tab, len(T))


def balanced_sample(idx, n_per, rng, grade0=False):
    sub = T.iloc[idx]
    if grade0:
        sub = sub[sub.label == 0]
    pick = []
    for d in DATASETS:
        ii = sub.index[sub.dataset == d].values
        if len(ii):
            pick.append(rng.choice(ii, min(n_per, len(ii)), replace=False))
    return np.concatenate(pick)


def probe(F, rows):
    y = T.dataset.values[rows]
    g = T.group.values[rows]
    k = min(5, pd.Series(y).value_counts().min())
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    pred = np.empty(len(rows), dtype=object)
    for tr, te in cv.split(F, y, g):
        sc = StandardScaler().fit(F[tr])
        clf = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(F[tr]), y[tr])
        pred[te] = clf.predict(sc.transform(F[te]))
    labs = [d for d in DATASETS if d in set(y)]
    return balanced_accuracy_score(y, pred), confusion_matrix(y, pred, labels=labs, normalize="true"), labs


res, feats_cache = [], {}
for m in MODELS:
    f = f"{FEAT_DIR}/{m}_{RES}.npz"
    if not os.path.exists(f):
        print(f"{m}: no features at {f} (run linear_probe_cell.py first)")
        continue
    z = np.load(f)
    idx, F = z["idx"], z["feat"]
    pos = {int(i): k for k, i in enumerate(idx)}
    feats_cache[m] = (idx, F, pos)
    for subset, g0 in [("all grades", False), ("grade 0 only", True)]:
        accs = []
        for rep in range(3):
            rng = np.random.RandomState(SEED + rep)
            rows = balanced_sample(idx, PER_DS, rng, grade0=g0)
            acc, cm, labs = probe(F[[pos[int(r)] for r in rows]], rows)
            accs.append(acc)
            if rep == 0:
                cm0 = cm
        res.append(dict(model=m, subset=subset, balanced_acc=float(np.mean(accs)), sd=float(np.std(accs)), n_per_dataset=PER_DS,
                        **{f"recall_{d}": float(cm0[i, i]) for i, d in enumerate(labs)}))
        print(f"{m} {subset}: balanced accuracy {np.mean(accs):.3f} (chance 0.200)")

R = pd.DataFrame(res)
if not len(R):
    raise SystemExit("no features found")
R.to_csv(f"{OUT_CSV}/dataset_identity.csv", index=False)
print(R.round(3).to_string(index=False))

# ------------------------------------------------------------------ Figure 23: probe accuracy
fig, ax = plt.subplots(figsize=(5.6, 2.8))
ms = [m for m in MODELS if m in set(R.model)]
w = 0.36
for k, (subset, hatch) in enumerate([("all grades", None), ("grade 0 only", "////")]):
    for i, m in enumerate(ms):
        r = R[(R.model == m) & (R.subset == subset)]
        if not len(r):
            continue
        v, sd = r.balanced_acc.iloc[0] * 100, r.sd.iloc[0] * 100
        ax.bar(i + (k - 0.5) * w, v, w * 0.92, color=COL[m] if k == 0 else "white", ec=COL[m], lw=1.0, hatch=hatch,
               yerr=sd, error_kw=dict(lw=0.8, capsize=2), label=subset if i == 0 else None)
        ax.text(i + (k - 0.5) * w, v + sd + 1.5, f"{v:.0f}", ha="center", fontsize=6.5)
ax.axhline(20, color="#555555", lw=0.8, ls="--", label="chance (5 datasets)")
ax.set_xticks(range(len(ms)))
ax.set_xticklabels([LABEL[m].replace(" ", "\n", 1).replace(" (", "\n(") for m in ms], fontsize=6.8)   # wrapped: five labels do not fit on one line
ax.set_ylabel("Balanced accuracy, %")
ax.set_ylim(0, 108)
ax.legend(fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.14))
ax.set_title("How well frozen features identify the source dataset (grouped 5-fold CV)", fontsize=8, loc="left", fontweight="bold")
ax.grid(axis="y", color="#eeeeee", lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "fig23_dataset_identity")

# ------------------------------------------------------------------ Figure 24: t-SNE of frozen features coloured by dataset
fig, axes = plt.subplots(1, len(feats_cache), figsize=(7.4, 2.3))
axes = np.atleast_1d(axes)
for ax, (m, (idx, F, pos)) in zip(axes, feats_cache.items()):
    rows = balanced_sample(idx, PER_DS_TSNE, np.random.RandomState(SEED))
    X = StandardScaler().fit_transform(F[[pos[int(r)] for r in rows]])
    X = PCA(n_components=min(50, X.shape[1], len(X) - 1), random_state=SEED).fit_transform(X)
    E = TSNE(n_components=2, perplexity=min(30, len(X) // 4), init="pca", random_state=SEED).fit_transform(X)
    dd = T.dataset.values[rows]
    for d in DATASETS:
        s = dd == d
        ax.scatter(E[s, 0], E[s, 1], s=3, c=DCOL[d], marker=DMRK[d], alpha=0.75, lw=0, label=d)
    acc = R[(R.model == m) & (R.subset == "all grades")].balanced_acc
    ax.set_title(f"{m}" + (f"  (probe {acc.iloc[0] * 100:.0f}%)" if len(acc) else ""), fontsize=7.5, color="#222222", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, markerscale=3, bbox_to_anchor=(0.5, -0.08))
fig.suptitle("t-SNE of frozen pretrained features, 300 images per dataset", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
save(fig, "fig24_tsne")


# ====================================================================================================
# PART 3: image-statistics baseline
# ====================================================================================================
print("\n===== PART 3: image-statistics baseline =====")
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Baseline for the dataset-identity probe: can SIMPLE image statistics alone tell the datasets apart?
# Same protocol as dataset_identity_probe_cell.py (balanced 600 images per dataset, grouped 5-fold CV,
# logistic regression, 3 resamples, all grades and grade 0 only). CPU only, a few minutes.
#   stats4  : mean luminance, luminance SD, red/green ratio, fundus area fraction
#   stats12 : per-channel mean, SD, 10th and 90th percentile inside the fundus (colour profile)
# Run AFTER dataset_identity_probe_cell.py. Outputs:
#   {ROOT}/analysis_extra/dataset_identity_with_baseline.csv  and figure fig23b_dataset_identity_baseline

import os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings("ignore")

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
RES = 384
OUT_CSV = f"{ROOT}/analysis_extra"
OUT = os.environ.get("OUT_DIR", f"{ROOT}/figures")
DATASETS = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD"]
MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]
LABEL = {"M1": "M1 DeiT-B\n(ImageNet)", "M2": "M2 DINOv2\nViT-B", "M3": "M3 RETFound\nMAE ViT-L", "M4": "M4 ViT-L MAE\n(ImageNet)", "M5": "M5 RETFound\nDINOv2 ViT-L", "M6": "M6 RETFound\nMAE (MEH)",
         "stats4": "4 image\nstatistics", "stats12": "12 colour\nstatistics"}
COL = {"M1": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "M4": "#CC79A7", "M5": "#E69F00", "M6": "#56B4E9", "stats4": "#9a9a9a", "stats12": "#5a5a5a"}
PER_DS, SEED = 600, 0

tab = next(f for f in [f"{ROOT}/cache/cache_table_{RES}.csv", f"{ROOT}/cache/cache_table.csv", f"{ROOT}/unified/final_table.csv"] if os.path.exists(f))
T = pd.read_csv(tab).reset_index(drop=True)
arr_path = next(f for f in ["/content/cache/img384.u8", f"{ROOT}/cache/img{RES}.u8"] if os.path.exists(f))   # local copy is much faster
ARR = np.memmap(arr_path, dtype=np.uint8, mode="r", shape=(len(T), RES, RES, 3))
print("table:", tab, "| images:", arr_path)

# the same image pool the feature probe used (indices with saved features), so the comparison is like for like
fz = f"{ROOT}/features/M1_{RES}.npz"
POOL = np.load(fz)["idx"] if os.path.exists(fz) else np.arange(len(T))


def balanced_sample(n_per, rng, grade0=False):
    sub = T.iloc[POOL]
    if grade0:
        sub = sub[sub.label == 0]
    return np.concatenate([rng.choice(sub.index[sub.dataset == d].values, min(n_per, int((sub.dataset == d).sum())), replace=False)
                           for d in DATASETS if (sub.dataset == d).any()])


_cache = {}


def stats(i):
    if i in _cache:
        return _cache[i]
    im = np.asarray(ARR[i]).astype(np.float32) / 255.0
    m = im.max(axis=2) > 10 / 255.0
    if m.sum() < 100:
        m = np.ones(im.shape[:2], bool)
    px = im[m]                                   # (n, 3) pixels inside the fundus
    lum = px @ np.array([0.299, 0.587, 0.114], np.float32)
    s4 = [lum.mean(), lum.std(), px[:, 0].mean() / max(px[:, 1].mean(), 1e-3), m.mean()]
    s12 = list(px.mean(0)) + list(px.std(0)) + list(np.percentile(px, 10, axis=0)) + list(np.percentile(px, 90, axis=0))
    _cache[i] = (np.array(s4, np.float32), np.array(s12, np.float32))
    return _cache[i]


def probe(F, rows):
    y = T.dataset.values[rows]
    g = T.group.values[rows]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    pred = np.empty(len(rows), dtype=object)
    for tr, te in cv.split(F, y, g):
        sc = StandardScaler().fit(F[tr])
        pred[te] = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(F[tr]), y[tr]).predict(sc.transform(F[te]))
    return balanced_accuracy_score(y, pred)


rows_out = []
for subset, g0 in [("all grades", False), ("grade 0 only", True)]:
    acc = {"stats4": [], "stats12": []}
    for rep in range(3):
        rows = balanced_sample(PER_DS, np.random.RandomState(SEED + rep), grade0=g0)
        S = [stats(int(i)) for i in rows]
        acc["stats4"].append(probe(np.stack([s[0] for s in S]), rows))
        acc["stats12"].append(probe(np.stack([s[1] for s in S]), rows))
        print(f"  {subset}, resample {rep + 1}/3 done ({len(_cache)} images read)")
    for k, v in acc.items():
        rows_out.append(dict(model=k, subset=subset, balanced_acc=float(np.mean(v)), sd=float(np.std(v)), n_per_dataset=PER_DS))
        print(f"{k} {subset}: balanced accuracy {np.mean(v):.3f} (chance 0.200)")

B = pd.DataFrame(rows_out)
prev = f"{OUT_CSV}/dataset_identity.csv"
R = pd.concat([pd.read_csv(prev), B], ignore_index=True) if os.path.exists(prev) else B
R.to_csv(f"{OUT_CSV}/dataset_identity_with_baseline.csv", index=False)
print(R[["model", "subset", "balanced_acc", "sd"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ Figure 23b: deep features vs simple statistics
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
order = [m for m in ["stats4", "stats12"] + MODELS if m in set(R.model)]
fig, ax = plt.subplots(figsize=(7.0, 2.9))
w = 0.36
for k, (subset, hatch) in enumerate([("all grades", None), ("grade 0 only", "////")]):
    for i, m in enumerate(order):
        r = R[(R.model == m) & (R.subset == subset)]
        if not len(r):
            continue
        v, sd = r.balanced_acc.iloc[0] * 100, r.sd.iloc[0] * 100
        ax.bar(i + (k - 0.5) * w, v, w * 0.92, color=COL[m] if k == 0 else "white", ec=COL[m], lw=1.0, hatch=hatch,
               yerr=sd, error_kw=dict(lw=0.8, capsize=2))
        ax.text(i + (k - 0.5) * w, v + sd + 1.5, f"{v:.0f}", ha="center", fontsize=6.3)
ax.axvline(1.5, color="#bbbbbb", lw=0.8)
ax.axhline(20, color="#555555", lw=0.8, ls="--")
ax.set_xticks(range(len(order)))
ax.set_xticklabels([LABEL[m] for m in order], fontsize=6.8)
ax.set_ylabel("Balanced accuracy, %")
ax.set_ylim(0, 108)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(fc="#777777", ec="#777777", label="all grades"), Patch(fc="white", ec="#777777", hatch="////", label="grade 0 only"),
                   Line2D([], [], color="#555555", ls="--", lw=0.8, label="chance (5 datasets)")],
          fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.2))
ax.set_title("Source-dataset identification: simple image statistics (left) vs frozen deep features (right)", fontsize=8, loc="left", fontweight="bold")
ax.grid(axis="y", color="#eeeeee", lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
    fig.savefig(f"{OUT}/fig23b_dataset_identity_baseline.{ext}", bbox_inches="tight", facecolor="white", **kw)
plt.close(fig)
print("saved fig23b_dataset_identity_baseline")


# ====================================================================================================
# PART 4: untrained-network control
# ====================================================================================================
print("\n===== PART 4: untrained-network control =====")
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Negative control for the dataset-identity probe: do networks with RANDOM weights (no pretraining at all)
# already identify the source dataset? If yes, the signature is in the images and pretraining does not add it.
# Same protocol as dataset_identity_probe_cell.py (balanced 600 per dataset, grouped 5-fold CV, logistic regression,
# 3 resamples, all grades and grade 0 only). Needs a GPU for a few minutes (feature extraction only).
# Run AFTER dataset_identity_probe_cell.py and identity_baseline_stats_cell.py. Outputs:
#   {ROOT}/analysis_extra/dataset_identity_all.csv   and the final figure fig23_dataset_identity_final

import os, warnings
import numpy as np, pandas as pd
import torch, torch.nn.functional as F
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings("ignore")

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
RES = 384
OUT_CSV = f"{ROOT}/analysis_extra"
OUT = os.environ.get("OUT_DIR", f"{ROOT}/figures")
DATASETS = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD"]
PER_DS, SEED = 600, 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_NETS = {"rand_vitb": "vit_base_patch16_224", "rand_vitl": "vit_large_patch16_224"}   # same architectures as M1 and M3/M4, untrained

tab = next(f for f in [f"{ROOT}/cache/cache_table_{RES}.csv", f"{ROOT}/cache/cache_table.csv", f"{ROOT}/unified/final_table.csv"] if os.path.exists(f))
T = pd.read_csv(tab).reset_index(drop=True)
arr_path = next(f for f in ["/content/cache/img384.u8", f"{ROOT}/cache/img{RES}.u8"] if os.path.exists(f))
ARR = np.memmap(arr_path, dtype=np.uint8, mode="r", shape=(len(T), RES, RES, 3))
fz = f"{ROOT}/features/M1_{RES}.npz"
POOL = np.load(fz)["idx"] if os.path.exists(fz) else np.arange(len(T))
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def balanced_sample(n_per, rng, grade0=False):
    sub = T.iloc[POOL]
    if grade0:
        sub = sub[sub.label == 0]
    return np.concatenate([rng.choice(sub.index[sub.dataset == d].values, min(n_per, int((sub.dataset == d).sum())), replace=False)
                           for d in DATASETS if (sub.dataset == d).any()])


def probe(F_, rows):
    y = T.dataset.values[rows]
    g = T.group.values[rows]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    pred = np.empty(len(rows), dtype=object)
    for tr, te in cv.split(F_, y, g):
        sc = StandardScaler().fit(F_[tr])
        pred[te] = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(F_[tr]), y[tr]).predict(sc.transform(F_[te]))
    return balanced_accuracy_score(y, pred)


# the exact rows the probe will use (same seeds as the other identity cells), so features are extracted once
plan = [(subset, g0, rep, balanced_sample(PER_DS, np.random.RandomState(SEED + rep), grade0=g0))
        for subset, g0 in [("all grades", False), ("grade 0 only", True)] for rep in range(3)]
need = np.unique(np.concatenate([p[3] for p in plan]))
print(f"{len(need)} images to embed with each random network")


@torch.no_grad()
def embed(net, idx, bs=64):
    out = []
    for s in range(0, len(idx), bs):
        x = torch.from_numpy(np.stack([np.asarray(ARR[int(i)]) for i in idx[s:s + bs]])).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
            out.append(net(x).float().cpu().numpy())
    return np.concatenate(out)


rows_out = []
for key, arch in RANDOM_NETS.items():
    torch.manual_seed(SEED)
    net = timm.create_model(arch, pretrained=False, num_classes=0, img_size=RES, global_pool="avg").to(DEVICE).eval()   # mean of patch tokens
    feats = embed(net, need)
    del net
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    pos = {int(i): k for k, i in enumerate(need)}
    for subset in ["all grades", "grade 0 only"]:
        accs = [probe(feats[[pos[int(r)] for r in rows]], rows) for s_, g0, rep, rows in plan if s_ == subset]
        rows_out.append(dict(model=key, subset=subset, balanced_acc=float(np.mean(accs)), sd=float(np.std(accs)), n_per_dataset=PER_DS))
        print(f"{key} ({arch}, random weights) {subset}: balanced accuracy {np.mean(accs):.3f} (chance 0.200)")

U = pd.DataFrame(rows_out)
prev = next((f for f in [f"{OUT_CSV}/dataset_identity_with_baseline.csv", f"{OUT_CSV}/dataset_identity.csv"] if os.path.exists(f)), None)
R = pd.concat([pd.read_csv(prev), U], ignore_index=True) if prev else U
R = R.drop_duplicates(["model", "subset"], keep="last")
R.to_csv(f"{OUT_CSV}/dataset_identity_all.csv", index=False)
print(R[["model", "subset", "balanced_acc", "sd"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ final figure: statistics | untrained networks | pretrained networks
LABEL = {"stats4": "4 image\nstatistics", "stats12": "12 colour\nstatistics", "rand_vitb": "ViT-B/16\nrandom", "rand_vitl": "ViT-L/16\nrandom",
         "M1": "M1 DeiT-B\n(ImageNet)", "M2": "M2 DINOv2\nViT-B", "M3": "M3 RETFound\nMAE ViT-L", "M4": "M4 MAE ViT-L\n(ImageNet)", "M5": "M5 RETFound\nDINOv2 ViT-L", "M6": "M6 RETFound\nMAE (MEH)"}
COL = {"stats4": "#9a9a9a", "stats12": "#5a5a5a", "rand_vitb": "#b9b9b9", "rand_vitl": "#7a7a7a",
       "M1": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "M4": "#CC79A7", "M5": "#E69F00", "M6": "#56B4E9"}
groups = [["stats4", "stats12"], ["rand_vitb", "rand_vitl"], ["M1", "M2", "M3", "M4", "M5", "M6"]]
order = [m for g in groups for m in g if m in set(R.model)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
fig, ax = plt.subplots(figsize=(7.4, 3.0))
w = 0.36
for k, (subset, hatch) in enumerate([("all grades", None), ("grade 0 only", "////")]):
    for i, m in enumerate(order):
        r = R[(R.model == m) & (R.subset == subset)]
        if not len(r):
            continue
        v, sd = r.balanced_acc.iloc[0] * 100, r.sd.iloc[0] * 100
        ax.bar(i + (k - 0.5) * w, v, w * 0.92, color=COL[m] if k == 0 else "white", ec=COL[m], lw=1.0, hatch=hatch, yerr=sd, error_kw=dict(lw=0.8, capsize=2))
        ax.text(i + (k - 0.5) * w, v + sd + 1.5, f"{v:.0f}", ha="center", fontsize=6)
bounds, pos_ = [], 0
for g in groups:
    n = sum(m in order for m in g)
    if n:
        ax.text(pos_ + (n - 1) / 2, 113, {0: "no network", 1: "untrained networks", 2: "pretrained networks (frozen)"}[groups.index(g)],
                ha="center", fontsize=7, color="#444444")
        pos_ += n
        bounds.append(pos_ - 0.5)
for b in bounds[:-1]:
    ax.axvline(b, color="#bbbbbb", lw=0.8)
ax.axhline(20, color="#555555", lw=0.8, ls="--")
ax.set_xticks(range(len(order)))
ax.set_xticklabels([LABEL[m] for m in order], fontsize=6.3)
ax.set_ylabel("Balanced accuracy, %")
ax.set_ylim(0, 118)
ax.set_yticks([0, 20, 40, 60, 80, 100])
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(fc="#777777", ec="#777777", label="all grades"), Patch(fc="white", ec="#777777", hatch="////", label="grade 0 only"),
                   Line2D([], [], color="#555555", ls="--", lw=0.8, label="chance (5 datasets)")],
          fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.22))
ax.set_title("Identifying the source dataset from image statistics, untrained and pretrained networks", fontsize=8, loc="left", fontweight="bold", pad=16)
ax.grid(axis="y", color="#eeeeee", lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
    fig.savefig(f"{OUT}/fig23_dataset_identity_final.{ext}", bbox_inches="tight", facecolor="white", **kw)
plt.close(fig)
print("saved fig23_dataset_identity_final")


# ====================================================================================================
# PART 5: masked identity probe
# ====================================================================================================
print("\n===== PART 5: masked identity probe =====")
# Dataset-identity probe with a COMMON CIRCULAR MASK: every image is cut to the same centred disc (radius 0.38 x 384 px),
# so the shape of the field of view and the black border can no longer reveal the source dataset.
# If accuracy stays high, the signature lies inside the retina image (colour, texture, sharpness); if it drops a lot,
# much of it came from the frame. Same rows, protocol and classifier as the other identity cells.
# Needs a GPU (about 15-25 min in total). Run AFTER dataset_identity_probe_cell.py (and ideally the baseline and untrained cells).
# Outputs: {ROOT}/analysis_extra/dataset_identity_masked.csv, figures fig23c_identity_masked and figS_mask_examples.
# The model-building code below is the same as in linear_probe_m5_cell.py (and the training cells).
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

import os, re, json, time, math, shutil, copy, gc
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # only effective in a fresh runtime
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import threading, queue
import timm
from sklearn.metrics import cohen_kappa_score, roc_auc_score

# ------------------------------------------------------------------ settings
ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
CACHE_LOCAL = "/content/cache"
RES = 384
RETFOUND_PATH = f"{ROOT}/weights/RETFound_cfp.pth"
RETFOUND_DINOV2_PATH = f"{ROOT}/weights/RETFound_dinov2_meh.pth"   # prepared by m5_setup_weights_cell.py
EVAL_CAP = 10000        # max images per test set (fixed subsample, same as the main experiments)
BS = 32
LR_OVERRIDE = {}
DECAY_OVERRIDE = {}
RES_OVERRIDE = {}
COMPILE = False
CKPT_EVERY_MIN = 15
TEST = False            # CPU smoke test with tiny random models (not for real use)
# placeholders, set per plan item below
SPLIT_NOW = "grouped"
EPOCHS = 1

TAG = "_linprobe"
RUNS = f"{ROOT}/runs{TAG}"
FEAT_DIR = f"{ROOT}/features"
MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]   # M5 is skipped if its weights are missing
SEEDS = [0, 1, 2]
BUDGET, VAL_CAP = 20000, 2500          # same training pool as protocol A
WDS = [0.0, 1e-3, 1e-2, 1e-1]          # weight decay grid for the linear head, chosen on validation QWK
PROBE_EPOCHS, PROBE_BS, PROBE_LR = 40, 256, 1e-3
DATASETS = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD"]
CONFIGS = ["A", "B_EyePACS", "B_APTOS", "B_DDR", "B_DeepDRiD", "B_IDRiD"]
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = [2, 3, 4], 0, 1

# lr = peak learning rate of the top layer; decay = layer-wise lr decay
SPECS = {
    "M1": dict(name="DeiT-B (ImageNet, supervised)", timm="deit_base_patch16_224.fb_in1k", lr=1e-4, decay=0.75, ckpt=False, pool="token"),
    "M2": dict(name="DINOv2 ViT-B/14 (self-supervised)", timm="vit_base_patch14_dinov2.lvd142m", res=378, lr=1e-4, decay=0.75, ckpt=False, pool="token"),
    "M3": dict(name="RETFound ViT-L (retinal MAE)", timm="vit_large_patch16_224", lr=5e-5, decay=0.8, ckpt=False, pool="avg", retfound=True),
    "M4": dict(name="ViT-L MAE (ImageNet)", timm="vit_large_patch16_224.mae", lr=5e-5, decay=0.8, ckpt=False, pool="avg"),
    "M5": dict(name="RETFound-DINOv2 ViT-L/14 (retinal)", timm=json.load(open(f"{ROOT}/weights/RETFound_dinov2_meh.json"))["timm"] if os.path.exists(f"{ROOT}/weights/RETFound_dinov2_meh.json") else "vit_large_patch14_dinov2",
               res=378, lr=5e-5, decay=0.8, ckpt=False, pool="token", retfound_dinov2=True),
    "M6": dict(name="RETFound-MAE ViT-L (MEH data)", timm="vit_large_patch16_224", lr=5e-5, decay=0.8, ckpt=False, pool="avg", retfound=True,
               weights=f"{ROOT}/weights/RETFound_mae_meh.pth"),
}

for _k, _v in LR_OVERRIDE.items():
    SPECS[_k]["lr"] = _v
for _k, _v in DECAY_OVERRIDE.items():
    SPECS[_k]["decay"] = _v
for _k, _v in RES_OVERRIDE.items():
    SPECS[_k]["res"] = _v

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
if TEST:
    DEVICE = "cpu"

# ------------------------------------------------------------------ data
_loc = os.path.exists(f"{CACHE_LOCAL}/img{RES}.u8") and os.path.exists(f"{CACHE_LOCAL}/cache_table.csv")
_tab = f"{CACHE_LOCAL}/cache_table.csv" if _loc else next(f for f in [f"{ROOT}/cache/cache_table_{RES}.csv", f"{ROOT}/cache/cache_table.csv"] if os.path.exists(f))
T = pd.read_csv(_tab)
N = len(T)
ARR = np.memmap(f"{CACHE_LOCAL}/img{RES}.u8" if _loc else f"{ROOT}/cache/img{RES}.u8", dtype=np.uint8, mode="r", shape=(N, RES, RES, 3))
print("images from", "local cache" if _loc else "Drive (slower, only the needed images are read)")
LABEL = T.label.values.astype(int)
DS = T.dataset.values
FOLD_GROUPED = T.fold.values
FOLD = FOLD_GROUPED.copy()
GROUP = T.group.values
print(f"{N} images in cache")

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def idx_of(ds, folds):
    return np.where((DS == ds) & np.isin(FOLD, folds))[0]


def waterfill(sizes, budget):
    # share the budget as equally as possible; small pools are used completely
    alloc = {k: 0 for k in sizes}
    left = dict(sizes)
    b = budget
    while len(left) > 0 and b > 0:
        share = b // len(left)
        small = [k for k, v in left.items() if v <= share]
        if len(small) == 0:
            for k in left:
                alloc[k] = share
            rem = b - share * len(left)
            for k in list(left)[:rem]:
                alloc[k] += 1
            break
        for k in small:
            alloc[k] = left[k]
            b -= left[k]
            del left[k]
    return alloc


def sample_pool(pools, budget, rng):
    # pools: {dataset: index array}. Returns a combined random sample following the water-filling rule
    alloc = waterfill({k: len(v) for k, v in pools.items()}, budget)
    out = []
    for k, v in pools.items():
        out.append(rng.choice(v, size=alloc[k], replace=False))
    return np.sort(np.concatenate(out)), alloc


def fixed_subset(idx, cap):
    # same subset for every run, whatever the seed
    if len(idx) <= cap:
        return np.sort(idx)
    r = np.random.default_rng(12345)
    return np.sort(r.choice(idx, size=cap, replace=False))


def make_split(cfg, seed):
    rng = np.random.default_rng(1000 + seed)
    if cfg == "A":
        train_ds = ["EyePACS"]
        held = None
    else:
        held = cfg.split("_", 1)[1]
        train_ds = [d for d in DATASETS if d != held]
    tr, tr_alloc = sample_pool({d: idx_of(d, TRAIN_FOLDS) for d in train_ds}, BUDGET, rng)
    va, _ = sample_pool({d: idx_of(d, [VAL_FOLD]) for d in train_ds}, VAL_CAP, rng)
    tests = {}
    for d in train_ds:
        tests[f"int_{d}"] = fixed_subset(idx_of(d, [TEST_FOLD]), EVAL_CAP)
    ext = [held] if held is not None else [d for d in DATASETS if d != "EyePACS"]
    for d in ext:
        tests[f"ext_{d}"] = fixed_subset(np.where(DS == d)[0], EVAL_CAP)
    return tr, va, tests, tr_alloc


# ------------------------------------------------------------------ model
import torch


def _pick_state_dict(ck):
    sd = ck
    for key in ["teacher", "model", "state_dict", "student"]:
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    return sd


def retfound_dinov2_keys(path):
    """Read the checkpoint and convert its keys to timm names. Returns (state_dict, has_registers)."""
    sd = _pick_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    new = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        changed = True
        while changed:                                   # strip wrapper prefixes in any order
            changed = False
            for pre in ["module.", "backbone.", "encoder.", "model.", "_orig_mod."]:
                if k.startswith(pre):
                    k, changed = k[len(pre):], True
        if k.startswith(("dino_head", "ibot_head", "head", "mask_token", "decoder", "fc_norm")):
            continue
        k = re.sub(r"^blocks\.\d+\.(\d+)\.", r"blocks.\1.", k)     # DINOv2 BlockChunk: blocks.<chunk>.<global index>.
        k = k.replace("register_tokens", "reg_token")
        k = k.replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2.")
        new[k] = v
    return new, "reg_token" in new


def load_retfound_dinov2(model, path):
    from timm.layers import resample_abs_pos_embed
    new, _ = retfound_dinov2_keys(path)
    if "pos_embed" in new and new["pos_embed"].shape != model.pos_embed.shape:
        g = model.patch_embed.grid_size
        n_old = new["pos_embed"].shape[1]
        n_pre = 1 if int(round((n_old - 1) ** 0.5)) ** 2 == n_old - 1 else 0     # class-token position kept apart
        print(f"resampling RETFound-DINOv2 pos_embed {tuple(new['pos_embed'].shape)} -> grid {g}")
        new["pos_embed"] = resample_abs_pos_embed(new["pos_embed"], new_size=g, num_prefix_tokens=n_pre)
    res = model.load_state_dict(new, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith("head")]
    print(f"RETFound-DINOv2 weights: {len(new)} tensors loaded, missing {bad[:8]}, unexpected {list(res.unexpected_keys)[:8]}")
    if bad or res.unexpected_keys:
        raise RuntimeError("RETFound-DINOv2 checkpoint does not match the timm model (see keys above)")


def load_retfound(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck
    for key in ["model", "state_dict", "teacher"]:
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    new = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        k = k.replace("module.", "")
        for pre in ["backbone.", "encoder.", "model.", "_orig_mod."]:
            if k.startswith(pre):
                k = k[len(pre):]
        if k.startswith("decoder") or k.startswith("mask_token") or k.startswith("head"):
            continue
        if k.startswith("fc_norm."):
            k = "norm." + k[len("fc_norm."):]
        new[k] = v
    if "pos_embed" in new and new["pos_embed"].shape != model.pos_embed.shape:
        from timm.layers import resample_abs_pos_embed
        g = model.patch_embed.grid_size
        print(f"resampling RETFound pos_embed {tuple(new['pos_embed'].shape)} -> grid {g}")
        new["pos_embed"] = resample_abs_pos_embed(new["pos_embed"], new_size=g, num_prefix_tokens=1)
    res = model.load_state_dict(new, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith("head")]
    print(f"RETFound weights: {len(new)} tensors loaded, missing {bad}, unexpected {list(res.unexpected_keys)[:5]}")
    if len(bad) > 0:
        raise RuntimeError("RETFound checkpoint does not match the ViT-L model (see missing keys above)")


class Net(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.res = spec.get("res", RES)
        if TEST:
            b = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, img_size=self.res)
        elif spec.get("retfound_dinov2"):
            b = timm.create_model(spec["timm"], pretrained=False, num_classes=0, img_size=self.res, drop_path_rate=0.1)
            load_retfound_dinov2(b, RETFOUND_DINOV2_PATH)
        elif spec.get("retfound"):
            b = timm.create_model(spec["timm"], pretrained=False, num_classes=0, img_size=self.res, drop_path_rate=0.1)
            wpath = spec.get("weights", RETFOUND_PATH)
            if not os.path.exists(wpath):
                raise FileNotFoundError(f"RETFound weights not found: {wpath}")
            load_retfound(b, wpath)
        else:
            kw = dict(pretrained=True, num_classes=0, img_size=self.res, drop_path_rate=0.1)
            b = timm.create_model(spec["timm"], **kw)
        if spec["pool"] == "avg":
            # MAE-style: mean of patch tokens, then the final norm (applied after pooling)
            b.fc_norm = b.norm
            b.norm = nn.Identity()
            b.global_pool = "avg"
            b.use_fc_norm = True
        self.backbone = b
        self.head = nn.Linear(b.num_features, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        if x.shape[-1] != self.res:
            x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False, antialias=True)
        return self.head(self.backbone(x))


def param_groups(net, lr, decay, wd=0.05):
    depth = len(net.backbone.blocks)
    groups = {}
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("head."):
            lid = depth + 1
        elif ".blocks." in n:
            lid = int(n.split(".blocks.")[1].split(".")[0]) + 1
        elif n.startswith("backbone.") and any(t in n for t in ["cls_token", "pos_embed", "patch_embed", "reg_token"]):
            lid = 0
        else:
            lid = depth + 1
        no_wd = p.ndim == 1 or "pos_embed" in n or "cls_token" in n
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = dict(params=[], lr_scale=decay ** (depth + 1 - lid), weight_decay=0.0 if no_wd else wd)
        groups[key]["params"].append(p)
    return list(groups.values())


# ------------------------------------------------------------------ augmentation and loss
def to_input(xb, aug):
    xb = xb if torch.is_tensor(xb) else torch.from_numpy(xb)
    x = xb.to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if aug:
        B = x.shape[0]
        ang = (torch.rand(B, device=DEVICE) * 2 - 1) * math.pi
        sc = 1.0 / (0.9 + 0.2 * torch.rand(B, device=DEVICE))
        fx = (torch.rand(B, device=DEVICE) < 0.5).float() * 2 - 1
        c, s = torch.cos(ang) * sc, torch.sin(ang) * sc
        theta = torch.stack([torch.stack([c * fx, -s, torch.zeros_like(c)], 1),
                             torch.stack([s * fx, c, torch.zeros_like(c)], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        br = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=DEVICE)
        ct = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=DEVICE)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * ct + m) * br
        x = x.clamp(0, 1)
    return (x - MEAN) / STD


def ordinal_targets(y):
    k = torch.arange(4, device=y.device).view(1, 4)
    return (y.view(-1, 1) > k).float()


def probs_from_logits(lg):
    p = torch.sigmoid(lg.float())
    return torch.cummin(p, dim=1).values


# ------------------------------------------------------------------ metrics
def ece_binary(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if m.sum() > 0:
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def metrics_from(p, y):
    grade = np.clip(np.rint(p.sum(axis=1)), 0, 4).astype(int)
    ref = (y >= 2).astype(int)
    pref = p[:, 1]
    out = dict(n=int(len(y)),
               qwk=float(cohen_kappa_score(y, grade, weights="quadratic", labels=[0, 1, 2, 3, 4])),
               acc=float((grade == y).mean()),
               ece_ref=ece_binary(pref, ref))
    out["auc_ref"] = float(roc_auc_score(ref, pref)) if 0 < ref.sum() < len(ref) else float("nan")
    return out


def prefetch(make_batch, n, depth=4):
    # runs make_batch(i) for i in range(n) in a background thread so the GPU does not wait for the CPU
    q = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.5)
                return
            except queue.Full:
                pass

    def work():
        try:
            for i in range(n):
                if stop.is_set():
                    return
                put(make_batch(i))
        except Exception as e:
            put(e)

    threading.Thread(target=work, daemon=True).start()
    try:
        for _ in range(n):
            item = q.get()
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()


def to_cpu_tensor(a):
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t.pin_memory() if DEVICE == "cuda" else t


def mem_available():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 4e9


@torch.no_grad()
def predict(net, idx, bs=128):
    net.eval()
    out = []
    nb = (len(idx) + bs - 1) // bs
    for xb in prefetch(lambda i: to_cpu_tensor(ARR[idx[i * bs:(i + 1) * bs]]), nb):
        x = to_input(xb, False)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
            lg = net(x)
        out.append(probs_from_logits(lg).cpu().numpy())
    return np.concatenate(out) if len(out) > 0 else np.zeros((0, 4))


# ------------------------------------------------------------------ one run
def train_one(mkey, cfg, seed, spec, pilot_steps=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, tests, alloc = make_split(cfg, seed)
    net = Net(spec).to(DEVICE)
    if spec["ckpt"] and hasattr(net.backbone, "set_grad_checkpointing"):
        net.backbone.set_grad_checkpointing(True)
    groups = param_groups(net, spec["lr"], spec["decay"])
    for g in groups:
        g["base_lr"] = spec["lr"] * g["lr_scale"]
        g["lr"] = g["base_lr"]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), fused=(DEVICE == "cuda"))
    fwd = torch.compile(net) if COMPILE else net
    # small training sets are loaded into RAM; big ones (high resolution) are read from the disk cache per batch
    Xtr = ARR[tr] if len(tr) * RES * RES * 3 < 0.4 * mem_available() else None
    ytr = LABEL[tr]
    steps_per_epoch = len(tr) // BS
    total = steps_per_epoch * EPOCHS
    warm = steps_per_epoch
    best = (-9, -1, None)
    hist = []
    step = 0
    t_train = 0.0
    n_img = 0
    before = 0.0
    start_ep = 0
    ckpt_path = f"{RUNS}/ckpt/{mkey}_{cfg}_s{seed}.pt"
    if pilot_steps is None and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start_ep, step, best, hist = ck["epoch"], ck["step"], ck["best"], ck["hist"]
        t_train, n_img, before = ck["t_train"], ck["n_img"], ck["elapsed"]
        print(f"    resuming from epoch {start_ep} (checkpoint found)")
        del ck
    t_start = time.time()
    last_save = time.time()
    for ep in range(start_ep, EPOCHS):
        net.train()
        perm = np.random.default_rng(seed * 1000 + ep).permutation(len(tr))
        tl = torch.zeros((), device=DEVICE)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        te = time.time()

        def make_train_batch(b, perm=perm):
            sel = np.sort(perm[b * BS:(b + 1) * BS])
            xb = Xtr[sel] if Xtr is not None else ARR[tr[sel]]
            return to_cpu_tensor(xb), to_cpu_tensor(ytr[sel])

        for b, (xb, yb) in enumerate(prefetch(make_train_batch, steps_per_epoch)):
            mult = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult
            x = to_input(xb, True)
            y = yb.to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                lg = fwd(x)
            loss = F.binary_cross_entropy_with_logits(lg.float(), ordinal_targets(y))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tl += loss.detach()
            step += 1
            if pilot_steps is not None:
                if step == 5:
                    if DEVICE == "cuda":
                        torch.cuda.synchronize()
                    tp = time.time()
                if step == 5 + pilot_steps:
                    if DEVICE == "cuda":
                        torch.cuda.synchronize()
                    rate = pilot_steps * BS / (time.time() - tp)
                    return dict(train_img_s=rate)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - te
        tl = float(tl)
        n_img += steps_per_epoch * BS
        pv = predict(net, va)
        mv = metrics_from(pv, LABEL[va])
        hist.append(dict(epoch=ep + 1, loss=tl / steps_per_epoch, val_qwk=mv["qwk"], val_auc=mv["auc_ref"]))
        print(f"    ep {ep + 1}/{EPOCHS}  loss {tl / steps_per_epoch:.4f}  val QWK {mv['qwk']:.4f}  val AUC {mv['auc_ref']:.4f}")
        if mv["qwk"] > best[0]:
            best = (mv["qwk"], ep + 1, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        if pilot_steps is None and ep + 1 < EPOCHS and time.time() - last_save > CKPT_EVERY_MIN * 60:
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), epoch=ep + 1, step=step, best=best, hist=hist,
                            t_train=t_train, n_img=n_img, elapsed=before + time.time() - t_start), ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            last_save = time.time()
    net.load_state_dict(best[2])
    run_dir = f"{RUNS}/{mkey}_{cfg}_s{seed}"
    os.makedirs(run_dir, exist_ok=True)
    evals = {}
    t_eval0 = time.time()
    for name, idx in tests.items():
        p = predict(net, idx)
        evals[name] = metrics_from(p, LABEL[idx])
        np.savez_compressed(f"{run_dir}/preds_{name}.npz", idx=idx, y=LABEL[idx], p=p.astype(np.float32))
    res = dict(model=mkey, model_name=spec["name"], config=cfg, seed=seed, epochs=EPOCHS, budget=BUDGET, res=RES, split=SPLIT_NOW, val_cap=VAL_CAP, model_res=spec.get("res", RES), lr=spec["lr"], decay=spec["decay"],
               n_train=int(len(tr)), n_val=int(len(va)), train_alloc={k: int(v) for k, v in alloc.items()},
               best_epoch=int(best[1]), best_val_qwk=float(best[0]), history=hist, evals=evals,
               train_img_s=n_img / t_train, train_min=(before + time.time() - t_start) / 60, eval_s=time.time() - t_eval0)
    tmp = f"{run_dir}/metrics.json.tmp"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, f"{run_dir}/metrics.json")
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    del net, opt, best
    return res


def run_safe(mkey, cfg, seed, pilot_steps=None):
    spec = copy.deepcopy(SPECS[mkey])
    try:
        return train_one(mkey, cfg, seed, spec, pilot_steps)
    except torch.cuda.OutOfMemoryError:
        pass
    # the retry is outside the except block so the failed attempt's memory can be freed first
    print("    out of memory: retrying with gradient checkpointing (slower)")
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    SPECS[mkey]["ckpt"] = True
    spec["ckpt"] = True
    return train_one(mkey, cfg, seed, spec, pilot_steps)




# ------------------------------------------------------------------ split variants and leakage report
def naive_folds():
    # same fold sizes as the real split, but images are assigned at random: patients / duplicate groups are NOT kept together
    from sklearn.model_selection import StratifiedKFold
    f = np.zeros(N, dtype=int)
    for d in DATASETS:
        ii = np.where(DS == d)[0]
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        for k, (_, te) in enumerate(skf.split(ii, LABEL[ii])):
            f[ii[te]] = k
    return f


def leak_flags(fold_arr):
    # for every image of the test fold: does another image of the same group (same patient or duplicate link) sit in the training folds?
    out = {}
    for d in DATASETS:
        trg = set(GROUP[(DS == d) & np.isin(fold_arr, TRAIN_FOLDS)].tolist())
        te = np.where((DS == d) & (fold_arr == TEST_FOLD))[0]
        fl = np.array([g in trg for g in GROUP[te].tolist()], dtype=bool)
        out[d] = (te, fl)
    return out



# ================================================================== masked dataset-identity probe
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

OUT_CSV = f"{ROOT}/analysis_extra"
OUT_FIG = f"{ROOT}/figures"
os.makedirs(OUT_CSV, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)
MASK_R = 0.38                      # disc radius as a fraction of the image side: inside the retina for every dataset (IDRiD's clipped circle included)
PER_DS, PSEED = 600, 0
_yy, _xx = np.mgrid[:RES, :RES]
CMASK = ((_yy - (RES - 1) / 2) ** 2 + (_xx - (RES - 1) / 2) ** 2) <= (MASK_R * RES) ** 2
CMASK_T = torch.tensor(CMASK, device=DEVICE, dtype=torch.float32).view(1, 1, RES, RES)

fz = f"{FEAT_DIR}/M1_{RES}.npz"
POOL = np.load(fz)["idx"] if os.path.exists(fz) else np.arange(N)


def balanced_sample(n_per, rng, grade0=False):
    sub = T.iloc[POOL]
    if grade0:
        sub = sub[sub.label == 0]
    return np.concatenate([rng.choice(sub.index[sub.dataset == d].values, min(n_per, int((sub.dataset == d).sum())), replace=False)
                           for d in DATASETS if (sub.dataset == d).any()])


def probe(F_, rows):
    y = T.dataset.values[rows]
    g = T.group.values[rows]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=PSEED)
    pred = np.empty(len(rows), dtype=object)
    for tr, te in cv.split(F_, y, g):
        sc = StandardScaler().fit(F_[tr])
        pred[te] = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(F_[tr]), y[tr]).predict(sc.transform(F_[te]))
    return balanced_accuracy_score(y, pred)


plan = [(subset, rep, balanced_sample(PER_DS, np.random.RandomState(PSEED + rep), grade0=g0))
        for subset, g0 in [("all grades", False), ("grade 0 only", True)] for rep in range(3)]
need = np.unique(np.concatenate([p[2] for p in plan]))
pos = {int(i): k for k, i in enumerate(need)}
t0 = time.time()
IMGS = np.stack([np.asarray(ARR[int(i)]) for i in need])          # read once (about 5 GB in RAM)
IMGS[:, ~CMASK] = 0
print(f"{len(need)} images read and masked in {(time.time() - t0) / 60:.1f} min")


@torch.no_grad()
def embed(backbone, res, bs=64):
    out = []
    for s in range(0, len(IMGS), bs):
        x = torch.from_numpy(IMGS[s:s + bs]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        if x.shape[-1] != res:
            x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=True)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
            out.append(backbone(x).float().cpu().numpy())
    return np.concatenate(out)


def run_probe(key, feats):
    res = []
    for subset in ["all grades", "grade 0 only"]:
        accs = [probe(feats[[pos[int(r)] for r in rows]], rows) for s_, rep, rows in plan if s_ == subset]
        res.append(dict(model=key, subset=subset, masked=True, balanced_acc=float(np.mean(accs)), sd=float(np.std(accs)), n_per_dataset=PER_DS))
        print(f"  {key} {subset}: balanced accuracy {np.mean(accs):.3f} (masked)")
    return res


rows_out = []
# simple statistics inside the disc (no network)
px = IMGS.reshape(len(IMGS), -1, 3)[:, CMASK.ravel()].astype(np.float32) / 255.0
lum = px @ np.array([0.299, 0.587, 0.114], np.float32)
s4 = np.stack([lum.mean(1), lum.std(1), px[:, :, 0].mean(1) / np.maximum(px[:, :, 1].mean(1), 1e-3)], 1)   # area is constant now, so 3 statistics
s12 = np.concatenate([px.mean(1), px.std(1), np.percentile(px, 10, axis=1), np.percentile(px, 90, axis=1)], 1)
del px, lum
rows_out += run_probe("stats4", s4) + run_probe("stats12", s12)
# untrained networks
for key, arch in {"rand_vitb": "vit_base_patch16_224", "rand_vitl": "vit_large_patch16_224"}.items():
    torch.manual_seed(PSEED)
    net = timm.create_model("vit_tiny_patch16_224" if TEST else arch, pretrained=False, num_classes=0, img_size=RES, global_pool="avg").to(DEVICE).eval()
    rows_out += run_probe(key, embed(net, RES))
    del net
    gc.collect()
# pretrained networks, frozen (same backbones and pooling as the main study)
for mkey in MODELS:
    if mkey == "M5" and not os.path.exists(RETFOUND_DINOV2_PATH):
        print("M5 weights not found: skipped")
        continue
    fpath = f"{FEAT_DIR}/{mkey}_{RES}_masked_r{MASK_R}.npz"
    if os.path.exists(fpath) and np.array_equal(np.load(fpath)["idx"], need):
        feats = np.load(fpath)["feat"]
    else:
        t1 = time.time()
        net = Net(SPECS[mkey]).to(DEVICE).eval()
        feats = embed(net.backbone, net.res)
        del net
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        np.savez(fpath, idx=need, feat=feats.astype(np.float32))
        print(f"{mkey}: masked features {feats.shape} in {(time.time() - t1) / 60:.1f} min")
    rows_out += run_probe(mkey, feats)

Mk = pd.DataFrame(rows_out)
prev = next((f for f in [f"{OUT_CSV}/dataset_identity_all.csv", f"{OUT_CSV}/dataset_identity_with_baseline.csv", f"{OUT_CSV}/dataset_identity.csv"] if os.path.exists(f)), None)
U = pd.read_csv(prev).assign(masked=False) if prev else pd.DataFrame(columns=Mk.columns)
R = pd.concat([U, Mk], ignore_index=True)
R.to_csv(f"{OUT_CSV}/dataset_identity_masked.csv", index=False)
print(R.pivot_table(index="model", columns=["subset", "masked"], values="balanced_acc").round(3).to_string())

# ------------------------------------------------------------------ figure: original frame vs common circular mask (all grades)
LAB = {"stats4": "image\nstatistics", "stats12": "colour\nstatistics", "rand_vitb": "ViT-B/16\nrandom", "rand_vitl": "ViT-L/16\nrandom",
       "M1": "M1 DeiT-B\n(ImageNet)", "M2": "M2 DINOv2\nViT-B", "M3": "M3 RETFound\nMAE ViT-L", "M4": "M4 MAE ViT-L\n(ImageNet)", "M5": "M5 RETFound\nDINOv2 ViT-L", "M6": "M6 RETFound\nMAE (MEH)"}
CL = {"stats4": "#9a9a9a", "stats12": "#5a5a5a", "rand_vitb": "#b9b9b9", "rand_vitl": "#7a7a7a",
      "M1": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "M4": "#CC79A7", "M5": "#E69F00", "M6": "#56B4E9"}
order = [m for m in LAB if m in set(Mk.model)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
fig, ax = plt.subplots(figsize=(7.4, 3.0))
w = 0.36
for i, m in enumerate(order):
    for k, masked in enumerate([False, True]):
        r = R[(R.model == m) & (R.subset == "all grades") & (R.masked == masked)]
        if not len(r):
            continue
        v, sd = r.balanced_acc.iloc[0] * 100, r.sd.iloc[0] * 100
        ax.bar(i + (k - 0.5) * w, v, w * 0.92, color=CL[m] if not masked else "white", ec=CL[m], lw=1.0, hatch="xxxx" if masked else None,
               yerr=sd, error_kw=dict(lw=0.8, capsize=2))
        ax.text(i + (k - 0.5) * w, v + sd + 1.5, f"{v:.0f}", ha="center", fontsize=6)
ax.axhline(20, color="#555555", lw=0.8, ls="--")
ax.set_xticks(range(len(order)))
ax.set_xticklabels([LAB[m] for m in order], fontsize=6.3)
ax.set_ylabel("Balanced accuracy, %")
ax.set_ylim(0, 110)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(fc="#777777", ec="#777777", label="original images"), Patch(fc="white", ec="#777777", hatch="xxxx", label="common circular mask"),
                   Line2D([], [], color="#555555", ls="--", lw=0.8, label="chance (5 datasets)")], fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.2))
ax.set_title("Identifying the source dataset with and without the field-of-view shape (all grades)", fontsize=8, loc="left", fontweight="bold")
ax.grid(axis="y", color="#eeeeee", lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
    fig.savefig(f"{OUT_FIG}/fig23c_identity_masked.{ext}", bbox_inches="tight", facecolor="white", **kw)
plt.close(fig)

# one masked example per dataset, to check the mask stays inside the retina
fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.4, 1.7))
for ax, d in zip(axes, DATASETS):
    k = int(np.where(T.dataset.values[need] == d)[0][0])
    ax.imshow(IMGS[k])
    ax.set_title(d, fontsize=7)
    ax.axis("off")
fig.tight_layout()
fig.savefig(f"{OUT_FIG}/figS_mask_examples.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved fig23c_identity_masked and figS_mask_examples")

print("\n13 finished: now re-run 09_final_analysis_cell.py")
