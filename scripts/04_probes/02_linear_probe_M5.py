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
MODELS = ["M5"]   # M5 only: M1-M4 are already done and skipped anyway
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
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    new = {}
    for k, v in sd.items():
        k = k.replace("module.", "")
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
            if not os.path.exists(RETFOUND_PATH):
                raise FileNotFoundError(f"RETFound weights not found: {RETFOUND_PATH}")
            load_retfound(b, RETFOUND_PATH)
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
