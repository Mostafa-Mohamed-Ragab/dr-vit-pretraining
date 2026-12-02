try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Final comparison of TMIL and the tile-based RETFound model (train_retfound_mil.py) on the clean APTOS split, over the
# SAME runs for both models (default: seeds/repeats 1 and 2; RUNS env variable). No training: loads the saved best weights
# of every run, predicts the validation and test images, and reports for both models, side by side:
#   1. single runs, default decision rule (as trained): mean +/- SD over runs
#   2. single runs, decision rule tuned on VALIDATION accuracy (RETFound: the 4 ordinal cut-offs; TMIL: 4 additive
#      class offsets on the log-probabilities), then applied once to the test set: mean +/- SD
#   3. ensemble of all runs (mean probability), default rule and validation-tuned rule
#   4. paired bootstrap over test images (10,000 resamples) for the RETFound - TMIL difference in ACC, AUC and kappa
#   5. one-vs-rest AUC per grade for each model (to see where the AUC differences come from)
# The test set is never used to choose anything. Metrics are computed exactly as in the TMIL code.
# Run on any GPU after the training runs have finished (about 15-30 min). Predictions are cached on Drive.
import os, glob, json, shutil, subprocess, sys
import numpy as np, pandas as pd
import torch, timm
import sklearn.metrics as metrics
from PIL import Image
from torchvision import transforms

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
SPLIT = f"{ROOT}/APTOS_clean"
LOCAL = os.environ.get("LOCAL", "/content/APTOS_clean")
R_TMIL = f"{ROOT}/APTOS_clean_results/TMILv4"
R_RF = os.environ.get("R_RF", f"{ROOT}/APTOS_clean_results/RETFound-MIL_ViT-L_896_e110")
OUT = f"{ROOT}/APTOS_clean_results/final_comparison_mil_seeds12"
RF_IMG = int(os.environ.get("RF_IMG", 896))         # whole image; 4 x 4 tiles of RF_IMG // 4
TILE = RF_IMG // 4
RUNS = [int(k) for k in os.environ.get("RUNS", "1,2").split(",")]   # same seeds / repeats for both models
DEV = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS = min(8, os.cpu_count() or 2)
B = int(os.environ.get("BOOT", 10000))
TMIL_EVAL = os.environ.get("TMIL_EVAL", "/content/TMIL_eval")
os.makedirs(OUT, exist_ok=True)

for s in ["val", "test"]:
    if not os.path.isdir(f"{LOCAL}/{s}"):
        shutil.rmtree(f"{LOCAL}/{s}_partial", ignore_errors=True)
        shutil.copytree(f"{SPLIT}/{s}", f"{LOCAL}/{s}_partial")
        os.rename(f"{LOCAL}/{s}_partial", f"{LOCAL}/{s}")


def listing(split):
    rows = [(p, int(os.path.basename(os.path.dirname(p)))) for p in sorted(glob.glob(f"{LOCAL}/{split}/*/*"))]
    return [r[0] for r in rows], np.array([r[1] for r in rows])


DATA = {s: listing(s) for s in ["val", "test"]}
print({s: len(DATA[s][0]) for s in DATA})


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf):
        self.p, self.tf = paths, tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), 0


def loader(paths, tf, bs):
    return torch.utils.data.DataLoader(DS(paths, tf), batch_size=bs, shuffle=False, num_workers=WORKERS, pin_memory=True)


# ------------------------------------------------------------------ tile model (as in train_retfound_mil.py)
import torch.nn as nn


class Attention(nn.Module):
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
        t = x.unfold(2, TILE, TILE).unfold(3, TILE, TILE).permute(0, 2, 3, 1, 4, 5).reshape(B * 16, C, TILE, TILE)
        y = self.vit.forward_features(t)[:, 0].reshape(B, 16, -1) + self.pos_embed
        y = y + self.att1(self.norm1(y))
        y = self.MLP1(y)
        y = y + self.att2(self.norm2(y))
        return self.cls(self.MLP2(y).squeeze(-1))


# ------------------------------------------------------------------ RETFound predictions: P(grade > k), k = 0..3
def rf_predict(weights):
    model = TileMIL(timm.create_model(os.environ.get("RF_ARCH", "vit_large_patch14_dinov2"), pretrained=False,
                                      num_classes=4, img_size=TILE, global_pool="token"))
    model.load_state_dict({k: v.float() for k, v in torch.load(weights, map_location="cpu").items()})
    model.to(DEV).eval()
    tf = transforms.Compose([transforms.Resize((RF_IMG, RF_IMG)), transforms.ToTensor(),
                             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    res = {}
    for s in ["val", "test"]:
        C = []
        with torch.no_grad():
            for x, _ in loader(DATA[s][0], tf, 16):
                x = x.to(DEV)
                c = 0
                for v in (x, x.flip(3), x.flip(2), x.flip(2, 3)):      # same 4-view TTA as in training
                    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                        c = c + torch.sigmoid(model(v).float()) / 4
                C.append(c.cpu().numpy())
        res[s] = np.concatenate(C)
    del model; torch.cuda.empty_cache()
    return res


def rf_probs(c):
    c = np.minimum.accumulate(c, axis=1)
    p = np.concatenate([1 - c[:, :1], c[:, :-1] - c[:, 1:], c[:, -1:]], axis=1).clip(0)
    return p / p.sum(1, keepdims=True)


def rf_decide(c, t):
    return (np.minimum.accumulate(c, axis=1) > np.asarray(t)[None, :]).sum(1)


# ------------------------------------------------------------------ TMIL predictions: softmax over 5 grades
def tmil_model():
    if not os.path.isdir(TMIL_EVAL):
        subprocess.run(["git", "clone", "-q", "https://github.com/CNMaxYang/TMIL", TMIL_EVAL], check=True)
        p = TMIL_EVAL + "/model/MILv4.py"
        s = open(p).read()
        for old, new in [
            ("self.vit = vision_transformer.vit_small_patch16_224_in21k(num_classes=5, pretrained=True)",
             "import timm\n        self.vit = timm.create_model('vit_small_patch16_224.augreg_in21k', pretrained=False, num_classes=5)"),
            ("y = self.vit.forward_features(input_patch[0])", "y = self.vit.forward_features(input_patch[0])[:, 0]"),
            ("torch.unsqueeze(self.vit.forward_features(input_patch[i]), 1)", "torch.unsqueeze(self.vit.forward_features(input_patch[i])[:, 0], 1)"),
            ("y = torch.squeeze(y)", "y = y.squeeze(-1)")]:
            if old not in s:
                raise SystemExit("MILv4.py: pattern not found: " + old[:50])
            s = s.replace(old, new)
        open(p, "w").write(s)
    sys.path.insert(0, TMIL_EVAL)
    from model.MILv4 import MIL
    from tool import getData
    return MIL, getData


def tmil_predict(weights):
    MIL, getData = tmil_model()
    model = MIL()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.to(DEV).eval()
    res = {}
    for s in ["val", "test"]:
        paths, y = DATA[s]
        ds = getData.getValDataSet(paths, list(y), "APTOS")            # TMIL's own evaluation transform
        dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, num_workers=WORKERS)
        P = []
        with torch.no_grad():
            for x, _ in dl:
                P.append(torch.softmax(model(x.to(DEV)).float(), 1).cpu().numpy())
        res[s] = np.concatenate(P)
    del model; torch.cuda.empty_cache()
    return res


def tmil_decide(p, b):
    return np.argmax(np.log(p + 1e-12) + np.asarray(b)[None, :], 1)


# ------------------------------------------------------------------ collect the runs (cached)
def cached(name, weights, fn):
    f = f"{OUT}/pred_{name}.npz"
    if os.path.exists(f):
        z = np.load(f)
        return {"val": z["val"], "test": z["test"]}
    print("predicting", name)
    r = fn(weights)
    np.savez(f, **r)
    return r


runs = {"TMIL": [], "RETFound": []}
for d in sorted(glob.glob(f"{R_TMIL}/TMILv4_clean_*")):
    if d.endswith("_ckpt") or "_ckpt" in os.path.basename(d):
        continue
    w = f"{d}/best.pth"
    if int(d.rsplit("_", 1)[1]) not in RUNS:
        continue
    if os.path.exists(f"{d}/result/test_metrics.json") and os.path.exists(w):
        runs["TMIL"].append((os.path.basename(d), cached(os.path.basename(d), w, tmil_predict)))
    elif os.path.exists(f"{d}/result/test_metrics.json"):
        print("warning: no best.pth in", d, "- skipped")
for d in sorted(glob.glob(f"{R_RF}/seed*")):
    w = f"{d}/best_weights_fp16.pt"
    if int(os.path.basename(d)[4:]) not in RUNS:
        continue
    if os.path.exists(f"{d}/test_metrics.json") and os.path.exists(w):
        runs["RETFound"].append(("RETFound_" + os.path.basename(d), cached("RETFoundMIL_" + os.path.basename(d), w, rf_predict)))
print({k: [n for n, _ in v] for k, v in runs.items()})
yv, yt = DATA["val"][1], DATA["test"][1]


# ------------------------------------------------------------------ metrics (as in TMIL's model_test)
def met(y, pred, prob):
    return {"ACC": 100 * float((pred == y).mean()),
            "AUC": 100 * float(metrics.roc_auc_score(y, prob, multi_class="ovo")),
            "Kappa": 100 * float(metrics.cohen_kappa_score(y, pred, weights="quadratic")),
            "Sen": 100 * float(metrics.recall_score(y, pred, average="macro"))}


def tune(score, init, grid):
    # coordinate search on validation accuracy; ties keep the value closest to the default
    t = list(init)
    best = score(t)
    for _ in range(3):
        for k in range(len(t)):
            for g in sorted(grid, key=lambda g: abs(g - init[k])):
                cand = t[:k] + [g] + t[k + 1:]
                s = score(cand)
                if s > best + 1e-9:
                    best, t = s, cand
    return t


def rule(model, r):
    # returns (prob_val, prob_test, decide(split_scores, params), default params, tuned params)
    if model == "RETFound":
        pv, pt = rf_probs(r["val"]), rf_probs(r["test"])
        dec = rf_decide
        init = [0.5] * 4
        t = tune(lambda t: (rf_decide(r["val"], t) == yv).mean(), init, np.round(np.arange(0.05, 0.96, 0.025), 3))
        return pv, pt, r["val"], r["test"], dec, init, t
    pv, pt = r["val"], r["test"]
    init = [0.0] * 5
    t = tune(lambda b: (tmil_decide(r["val"], [0.0] + b[1:]) == yv).mean(), init, np.round(np.arange(-2, 2.01, 0.1), 2))
    t[0] = 0.0
    return pv, pt, r["val"], r["test"], tmil_decide, init, t


rows, single, ens = [], {}, {}
for model, rr in runs.items():
    if not rr:
        continue
    for name, r in rr:
        pv, pt, sv, st, dec, init, t = rule(model, r)
        a = met(yt, dec(st, init), pt); a.update(model=model, run=name, rule="default")
        b = met(yt, dec(st, t), pt); b.update(model=model, run=name, rule="val-tuned", params=str(np.round(t, 3).tolist()))
        rows += [a, b]
        single.setdefault(model, []).append({"default": dec(st, init), "tuned": dec(st, t), "prob": pt})
    # ensemble: mean of the raw scores over runs
    sv = np.mean([r["val"] for _, r in rr], 0); st = np.mean([r["test"] for _, r in rr], 0)
    pv, pt, sv, st, dec, init, t = rule(model, {"val": sv, "test": st})
    a = met(yt, dec(st, init), pt); a.update(model=model, run=f"ensemble of {len(rr)}", rule="default")
    b = met(yt, dec(st, t), pt); b.update(model=model, run=f"ensemble of {len(rr)}", rule="val-tuned", params=str(np.round(t, 3).tolist()))
    rows += [a, b]
    ens[model] = {"default": dec(st, init), "tuned": dec(st, t), "prob": pt}

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/all_runs.csv", index=False)
print("\nPer run (test set):")
print(R[["model", "run", "rule", "ACC", "AUC", "Kappa", "Sen"]].round(2).to_string(index=False))

# sanity check: default-rule single runs must reproduce the numbers saved by the training scripts
chk = []
for model, rr in runs.items():
    for name, _ in rr:
        f = (f"{R_TMIL}/{name}/result/test_metrics.json" if model == "TMIL" else f"{R_RF}/{name.replace('RETFound_', '')}/test_metrics.json")
        saved = json.load(open(f))["ACC"]
        now = R[(R.run == name) & (R.rule == "default")].ACC.iloc[0]
        chk.append(abs(saved - now))
        if abs(saved - now) > 0.6:
            print(f"warning: {name} ACC now {now:.2f} vs saved {saved:.2f} (GPU arithmetic differs slightly; >2 images means a problem)")
print("max |ACC now - ACC saved| =", round(max(chk), 2) if chk else None)

S = R[~R.run.str.startswith("ensemble")].groupby(["model", "rule"])[["ACC", "AUC", "Kappa", "Sen"]].agg(["mean", "std"])
E = R[R.run.str.startswith("ensemble")].set_index(["model", "rule"])[["ACC", "AUC", "Kappa", "Sen"]]
summ = []
for (model, rl), r in S.iterrows():
    summ.append({"model": model, "rule": rl, "kind": "single runs, mean +/- SD",
                 **{m: f"{r[(m, 'mean')]:.1f} +/- {r[(m, 'std')]:.1f}" for m in ["ACC", "AUC", "Kappa", "Sen"]}})
for (model, rl), r in E.iterrows():
    summ.append({"model": model, "rule": rl, "kind": "ensemble", **{m: f"{r[m]:.1f}" for m in ["ACC", "AUC", "Kappa", "Sen"]}})
summ.append({"model": "TMIL published (random split)", "rule": "default", "kind": "5 runs, mean +/- SD",
             "ACC": "85.6 +/- 1.4", "AUC": "95.6 +/- 0.7", "Kappa": "90.7 +/- 0.6", "Sen": "73.7 +/- 1.6"})
SU = pd.DataFrame(summ)
SU.to_csv(f"{OUT}/summary.csv", index=False)
print("\nSummary (test set, %):")
print(SU.to_string(index=False))

# ------------------------------------------------------------------ paired bootstrap, RETFound - TMIL
if "TMIL" in single and "RETFound" in single:
    rng = np.random.default_rng(0)
    n = len(yt)
    idx = rng.integers(0, n, size=(B, n))
    out = []

    def boot(name, fa, fb):
        d0 = fa(np.arange(n)) - fb(np.arange(n))
        ds = np.array([fa(i) - fb(i) for i in idx])
        lo, hi = np.percentile(ds, [2.5, 97.5])
        p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
        out.append({"comparison": name, "difference": round(d0, 2), "95% CI": f"{lo:.2f} to {hi:.2f}", "p": round(min(p, 1), 4)})

    acc = lambda pred: (lambda i: 100 * (pred[i] == yt[i]).mean())
    kap = lambda pred: (lambda i: 100 * metrics.cohen_kappa_score(yt[i], pred[i], weights="quadratic"))
    mean_acc = lambda preds: (lambda i: np.mean([100 * (p[i] == yt[i]).mean() for p in preds]))
    for rl in ["default", "tuned"]:
        boot(f"ACC, mean of single runs ({rl} rule)", mean_acc([s[rl] for s in single["RETFound"]]),
             mean_acc([s[rl] for s in single["TMIL"]]))
        boot(f"ACC, ensemble ({rl} rule)", acc(ens["RETFound"][rl]), acc(ens["TMIL"][rl]))
        boot(f"Kappa, ensemble ({rl} rule)", kap(ens["RETFound"][rl]), kap(ens["TMIL"][rl]))

    def auc_fn(prob):
        def f(i):
            yi = yt[i]
            if len(np.unique(yi)) < 5:
                return np.nan
            return 100 * metrics.roc_auc_score(yi, prob[i], multi_class="ovo")
        return f
    a_rf, a_tm = auc_fn(ens["RETFound"]["prob"]), auc_fn(ens["TMIL"]["prob"])
    d0 = a_rf(np.arange(n)) - a_tm(np.arange(n))
    ds = np.array([a_rf(i) - a_tm(i) for i in idx[:2000]]); ds = ds[~np.isnan(ds)]
    lo, hi = np.percentile(ds, [2.5, 97.5])
    out.append({"comparison": "AUC, ensemble (2,000 resamples)", "difference": round(d0, 2), "95% CI": f"{lo:.2f} to {hi:.2f}",
                "p": round(min(1, 2 * min((ds <= 0).mean(), (ds >= 0).mean())), 4)})
    BT = pd.DataFrame(out)
    BT.to_csv(f"{OUT}/paired_bootstrap.csv", index=False)
    print("\nPaired bootstrap over test images, RETFound minus TMIL (positive = RETFound better):")
    print(BT.to_string(index=False))

# ------------------------------------------------------------------ AUC per grade (one-vs-rest), ensembles
per = []
for model, e in ens.items():
    row = {"model": model}
    for k in range(5):
        row[f"grade {k}"] = round(100 * metrics.roc_auc_score((yt == k).astype(int), e["prob"][:, k]), 1)
    per.append(row)
PG = pd.DataFrame(per)
PG.to_csv(f"{OUT}/auc_per_grade.csv", index=False)
print("\nOne-vs-rest AUC per grade (ensembles), test set:")
print(PG.to_string(index=False))
print("\nFiles written to", OUT)
