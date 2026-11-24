try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# FINAL analysis for the paper (replaces analysis_cell.py and extra_analysis_cell.py for the reported numbers).
#   - cluster (patient / duplicate-group) bootstrap: whole groups are resampled, so two eyes of one patient never count as independent
#   - N_BOOT = 10000 resamples; the same resamples are used for every model on the same test images (paired comparisons)
#   - point estimate = mean over seeds; CI = 2.5 / 97.5 percentiles of the bootstrap distribution of that mean
#   - p = two-sided bootstrap p-value of the difference; Holm correction within each family x metric
#   - "meaningful" = 95% CI excludes 0 AND |difference| >= MIN_EFFECT (0.02 QWK / AUC)
# Can be re-run at any time: it uses whatever runs exist. CPU is fine; a GPU (torch) makes it several times faster.
# Outputs in {ROOT}/analysis_final: summary_final.csv, paired_final.csv, leakage_final.csv, probe_final.csv

import os, glob, json, zlib, time
import numpy as np, pandas as pd

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
OUT = f"{ROOT}/analysis_final"
MAIN, LEAK, PROBE = "_384_20k", "_leak_naive", "_linprobe"
LE = {}   # label-efficiency runs are not part of the paper
N_BOOT = int(os.environ.get("N_BOOT", 10000))
CHUNK = 500                      # bootstrap resamples processed at once (memory: CHUNK x n_images floats)
MIN_EFFECT = 0.02
SPECS = [0.90, 0.95]
DATASETS = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD"]
MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]   # M5 RETFound-DINOv2 (MEH), M6 RETFound-MAE (MEH): protocol A only
EXT = [f"ext_{d}" for d in DATASETS if d != "EyePACS"]
os.makedirs(OUT, exist_ok=True)

import torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"bootstrap: {N_BOOT} cluster resamples on {DEV}")

# ------------------------------------------------------------------ groups (patient / duplicate group) for every test image
tab = next(f for f in [f"{ROOT}/cache/cache_table_384.csv", f"{ROOT}/cache/cache_table.csv"] if os.path.exists(f))
TT = pd.read_csv(tab)
GROUP = {"main": TT.dataset.astype(str).values + "|" + TT.group.astype(str).values}
ms_tab = f"{ROOT}/cache/messidor2_table.csv"
if os.path.exists(ms_tab):
    MS = pd.read_csv(ms_tab)
    GROUP["ms"] = "MS|" + MS.group.astype(str).values


def groups_of(test, idx):
    return GROUP["ms" if test == "ext_MESSIDOR2" else "main"][idx]


# ------------------------------------------------------------------ loading
def load(tag):
    d = {}
    for mj in glob.glob(f"{ROOT}/runs{tag}/*/metrics.json"):
        m = json.load(open(mj))
        for f in glob.glob(f"{os.path.dirname(mj)}/preds_*.npz"):
            test = os.path.basename(f)[len("preds_"):-4]
            z = np.load(f)
            d.setdefault((m["model"], m["config"], test), {})[m["seed"]] = (z["idx"], z["y"].astype(int), z["p"].astype(np.float32))
    return d


DATA = {}


def entry(tag, model, cfg, test):
    if tag not in DATA:
        DATA[tag] = load(tag)
    return DATA[tag].get((model, cfg, test))


# ------------------------------------------------------------------ weighted metrics, vectorised over bootstrap resamples
# W: (B, n) non-negative weights (cluster counts); W = ones gives the plain point estimate.
METRICS = ["qwk", "auc_ref"] + [f"sens_at_spec{int(s * 100)}" for s in SPECS] + ["macro_f1", "ece_ref", "acc"]
QW = torch.tensor((np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16.0, dtype=torch.float64, device=DEV)


def metrics_w(y, p, W):
    """y (n,), p (n,4) probabilities, W (B,n) weights. Returns {metric: (B,) numpy array}."""
    T = lambda a: torch.as_tensor(np.asarray(a), device=DEV, dtype=torch.float64)
    W = T(W)
    B, n = W.shape
    g = np.clip(np.rint(p.sum(axis=1)), 0, 4).astype(int)
    out = {}
    oh = np.zeros((n, 25))
    oh[np.arange(n), y * 5 + g] = 1
    C = (W @ T(oh)).reshape(B, 5, 5)                     # weighted confusion matrix of every resample
    tot = C.sum((1, 2))
    r, c = C.sum(2), C.sum(1)
    E = r[:, :, None] * c[:, None, :] / tot[:, None, None]
    out["qwk"] = 1 - (C * QW).sum((1, 2)) / (E * QW).sum((1, 2))
    diag = torch.diagonal(C, dim1=1, dim2=2)
    out["acc"] = diag.sum(1) / tot
    prec = diag / c.clamp(min=1e-12)
    rec = diag / r.clamp(min=1e-12)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-12)
    present = (r > 0).double()
    out["macro_f1"] = (f1 * present).sum(1) / present.sum(1)
    # referable (grade >= 2): score = P(y >= 2)
    ref = (y >= 2).astype(np.float64)
    s = p[:, 1].astype(np.float64)
    o = np.argsort(s, kind="mergesort")
    ss = s[o]
    Wo = W[:, torch.as_tensor(o, device=DEV)]
    Wp, Wn = Wo * T(ref[o]), Wo * T(1 - ref[o])
    cum_n = Wn.cumsum(1)
    totp, totn = Wp.sum(1), Wn.sum(1)
    _, first, counts = np.unique(ss, return_index=True, return_counts=True)   # tie blocks: a tied negative counts one half
    start = np.repeat(first, counts)
    end = start + np.repeat(counts, counts)
    cpad = torch.cat([torch.zeros((B, 1), device=DEV, dtype=torch.float64), cum_n], 1)
    below = cpad[:, torch.as_tensor(start, device=DEV)]
    same = cpad[:, torch.as_tensor(end, device=DEV)] - below
    out["auc_ref"] = (Wp * (below + 0.5 * same)).sum(1) / (totp * totn)
    sst = T(ss)
    for sp in SPECS:                                     # sensitivity at fixed specificity (threshold = weighted quantile of negatives)
        k = (cum_n >= sp * totn[:, None] - 1e-9).double().argmax(1)
        thr = sst[k]
        out[f"sens_at_spec{int(sp * 100)}"] = (Wp * (sst[None, :] > thr[:, None]).double()).sum(1) / totp
    bins = np.minimum((s * 10).astype(int), 9)           # ECE of the referable score, 10 equal-width bins
    ob = np.zeros((n, 10))
    ob[np.arange(n), bins] = 1
    ob = T(ob)
    wb = W @ ob
    gap = ((W * T(s)) @ ob - (W * T(ref)) @ ob).abs()
    out["ece_ref"] = gap.sum(1) / wb.sum(1)
    return {k: v.cpu().numpy() for k, v in out.items()}


# ------------------------------------------------------------------ cluster bootstrap with resamples shared across models
def boot_weights(test, idx, mask=None, tag_name=""):
    """yields (CHUNK, n) cluster-count weight matrices, identical for every model evaluated on these images"""
    grp = groups_of(test, idx)
    if mask is not None:
        grp = np.where(mask, grp, "__out__")
    keep = grp != "__out__"
    ug, inv = np.unique(grp[keep], return_inverse=True)
    G = len(ug)
    rng = np.random.default_rng(zlib.crc32(f"{test}|{len(idx)}|{tag_name}".encode()))
    done = 0
    while done < N_BOOT:
        b = min(CHUNK, N_BOOT - done)
        cnt = rng.multinomial(G, np.full(G, 1.0 / G), size=b).astype(np.float32)
        Wc = np.zeros((b, len(idx)), np.float32)
        Wc[:, keep] = cnt[:, inv]
        yield Wc
        done += b


_cache = {}


def boot(tag, model, cfg, test, seeds=None, mask=None, mask_name=""):
    """returns dict: point {metric: value}, draws {metric: (N_BOOT,)}, n_images, n_groups, n_seeds, idx; or None"""
    e = entry(tag, model, cfg, test)
    if e is None:
        return None
    seeds = tuple(sorted(e) if seeds is None else seeds)
    key = (tag, model, cfg, test, seeds, mask_name)
    if key in _cache:
        return _cache[key]
    idx, y = e[seeds[0]][0], e[seeds[0]][1]
    for s in seeds:
        if not np.array_equal(e[s][0], idx):
            raise ValueError(f"test images differ between seeds: {tag} {model} {cfg} {test}")
    m = np.ones(len(idx), bool) if mask is None else mask
    if m.sum() < 20:
        return None
    ones = m.astype(np.float32)[None, :]
    point = {k: float(np.mean([metrics_w(y, e[s][2], ones)[k][0] for s in seeds])) for k in METRICS}
    sd = {k: float(np.std([metrics_w(y, e[s][2], ones)[k][0] for s in seeds], ddof=1)) if len(seeds) > 1 else float("nan") for k in METRICS}
    draws = {k: [] for k in METRICS}
    for Wc in boot_weights(test, idx, mask, mask_name):
        per = [metrics_w(y, e[s][2], Wc) for s in seeds]
        for k in METRICS:
            draws[k].append(np.nanmean([q[k] for q in per], axis=0))
    draws = {k: np.concatenate(v) for k, v in draws.items()}
    grp = groups_of(test, idx)[m]
    res = dict(point=point, sd=sd, draws=draws, n_images=int(m.sum()), n_groups=int(len(np.unique(grp))), n_seeds=len(seeds), idx=idx)
    _cache[key] = res
    return res


def ci(d):
    return float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))


def fmt(v, c, sign=False):
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(v)} [{f.format(c[0])}, {f.format(c[1])}]"


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.zeros(len(p))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


t0 = time.time()
# ------------------------------------------------------------------ 1) summary: every model / config / test of the main study (+ M5)
rows = []
DATA[MAIN] = load(MAIN)
for (model, cfg, test) in sorted(DATA[MAIN]):
    b = boot(MAIN, model, cfg, test)
    for k in METRICS:
        lo, hi = ci(b["draws"][k])
        rows.append(dict(model=model, config=cfg, test=test, metric=k, n_images=b["n_images"], n_groups=b["n_groups"], n_seeds=b["n_seeds"],
                         mean=b["point"][k], sd_seeds=b["sd"][k], ci_lo=lo, ci_hi=hi))
S = pd.DataFrame(rows)
S.to_csv(f"{OUT}/summary_final.csv", index=False)
print(f"summary: {S[['model', 'config']].drop_duplicates().shape[0]} model/config pairs, {S.test.nunique()} test sets  ({(time.time() - t0) / 60:.1f} min)")
for metric in ["qwk", "auc_ref"]:
    t = S[S.metric == metric].copy()
    t["val"] = t.apply(lambda r: f"{r['mean']:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", axis=1)
    print(f"\n=== {metric}: mean over seeds [95% patient-level bootstrap CI] ===")
    print(t.pivot_table(index=["config", "test"], columns="model", values="val", aggfunc="first").to_string())


# ------------------------------------------------------------------ 2) paired comparisons
def compare(a, b, family, test):
    ea, eb = entry(*a, test), entry(*b, test)
    if ea is None or eb is None:
        return []
    seeds = tuple(sorted(set(ea) & set(eb)))
    if not seeds or not np.array_equal(ea[seeds[0]][0], eb[seeds[0]][0]):
        return []
    ba, bb = boot(*a, test, seeds), boot(*b, test, seeds)
    out = []
    for k in METRICS:
        d = bb["draws"][k] - ba["draws"][k]
        diff = bb["point"][k] - ba["point"][k]
        lo, hi = ci(d)
        p = max(1.0 / N_BOOT, min(1.0, 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0))))
        out.append(dict(family=family, a=f"{a[1]}/{a[2]}@{a[0]}", b=f"{b[1]}/{b[2]}@{b[0]}", test=test, metric=k, n_seeds=len(seeds),
                        n_images=ba["n_images"], n_groups=ba["n_groups"], mean_a=ba["point"][k], mean_b=bb["point"][k],
                        diff_b_minus_a=diff, ci_lo=lo, ci_hi=hi, p_boot=p))
    return out


PAIRS = [("M4", "M3"), ("M1", "M3"), ("M2", "M3"), ("M1", "M4"), ("M2", "M4"), ("M1", "M2"),
         ("M3", "M5"), ("M4", "M5"), ("M2", "M5"),
         ("M6", "M5"),    # same Moorfields pretraining data, DINOv2 vs MAE objective  -> effect of the objective
         ("M3", "M6"),    # same MAE objective, MEH-only vs MEH-MIDAS + Kaggle EyePACS data -> effect of the pretraining data
         ("M4", "M6")]    # retinal (MEH) vs ImageNet data, both MAE
                          # difference = second minus first
TESTS_A = ["int_EyePACS"] + EXT + ["ext_MESSIDOR2"]
rows = []
for ma, mb in PAIRS:
    for test in TESTS_A:
        rows += compare((MAIN, ma, "A"), (MAIN, mb, "A"), "model pair, protocol A", test)
    for h in DATASETS:
        rows += compare((MAIN, ma, f"B_{h}"), (MAIN, mb, f"B_{h}"), "model pair, protocol B, held-out dataset", f"ext_{h}")
        rows += compare((MAIN, ma, f"B_{h}"), (MAIN, mb, f"B_{h}"), "model pair, protocol B, MESSIDOR-2", "ext_MESSIDOR2")
for m in MODELS:
    for h in ["APTOS", "DDR", "DeepDRiD", "IDRiD"]:
        rows += compare((MAIN, m, "A"), (MAIN, m, f"B_{h}"), "B minus A, held-out dataset", f"ext_{h}")
        rows += compare((MAIN, m, "A"), (MAIN, m, f"B_{h}"), "B minus A, MESSIDOR-2", "ext_MESSIDOR2")
for bud, tag in LE.items():
    for ma, mb in [("M4", "M3"), ("M1", "M3"), ("M2", "M3"), ("M1", "M4")]:
        for test in ["int_EyePACS"] + EXT + ["ext_MESSIDOR2"]:
            rows += compare((tag, ma, "A"), (tag, mb, "A"), f"model pair, {bud} training images", test)
for ma, mb in [("M4", "M3"), ("M1", "M3"), ("M2", "M3"), ("M3", "M5"), ("M2", "M5"), ("M6", "M5"), ("M3", "M6"), ("M4", "M6")]:
    for test in ["int_EyePACS"] + EXT:
        rows += compare((PROBE, ma, "A"), (PROBE, mb, "A"), "model pair, linear probe", test)
for m in MODELS:
    for test in ["int_EyePACS"] + EXT:
        rows += compare((MAIN, m, "A"), (PROBE, m, "A"), "linear probe minus fine-tuning", test)
P = pd.DataFrame(rows)
if len(P):
    P["p_holm"] = np.nan
    for _, g in P.groupby(["family", "metric"]):
        P.loc[g.index, "p_holm"] = holm(g.p_boot.values)
    P["ci_excludes_0"] = (P.ci_lo > 0) | (P.ci_hi < 0)
    P["meaningful"] = P.ci_excludes_0 & (P.diff_b_minus_a.abs() >= MIN_EFFECT) & (P.p_holm < 0.05)
    P.to_csv(f"{OUT}/paired_final.csv", index=False)
    show = P[P.metric == "qwk"].copy()
    show["diff [95% CI]"] = show.apply(lambda r: f"{r.diff_b_minus_a:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1)
    show["p (Holm)"] = show.p_holm.map(lambda v: f"{v:.4f}")
    show["*"] = np.where(show.meaningful, "*", "")
    for fam, g in show.groupby("family", sort=False):
        print(f"\n=== {fam}: QWK difference (second minus first); * = Holm p < 0.05, CI excludes 0 and |diff| >= {MIN_EFFECT} ===")
        print(g[["a", "b", "test", "n_groups", "diff [95% CI]", "p (Holm)", "*"]].to_string(index=False))
print(f"\npaired comparisons done ({(time.time() - t0) / 60:.1f} min)")

# ------------------------------------------------------------------ 3) leakage: naive random split vs grouped split (M1, protocol A)
leak_dir = f"{ROOT}/runs{LEAK}"
if os.path.exists(f"{leak_dir}/leak_report.json"):
    rep = json.load(open(f"{leak_dir}/leak_report.json"))
    print("\n=== share of test-fold images whose patient / duplicate group also appears in the training folds ===")
    print(pd.DataFrame({k: {d: v["frac"] for d, v in rep[k].items()} for k in rep}).to_string())
    lrows = []
    for test in ["int_EyePACS"] + EXT + ["ext_MESSIDOR2"]:
        g, nv = boot(MAIN, "M1", "A", test), boot(LEAK, "M1", "A", test)
        if g is None or nv is None:
            continue
        for k in ["qwk", "auc_ref"]:
            dd = nv["draws"][k] - g["draws"][k]       # internal test images differ between the splits: independent draws
            row = dict(metric=k, test=test, grouped=fmt(g["point"][k], ci(g["draws"][k])), naive=fmt(nv["point"][k], ci(nv["draws"][k])),
                       naive_minus_grouped=fmt(nv["point"][k] - g["point"][k], ci(dd), sign=True))
            lrows.append(row)
    L = pd.DataFrame(lrows)
    L.to_csv(f"{OUT}/leakage_final.csv", index=False)
    print("\n=== effect of a naive (ungrouped) split, M1 trained on EyePACS ===")
    print(L.to_string(index=False))
    print("(note: almost every EyePACS image belongs to a patient with two images, so a leaked-vs-single-image control is not possible)")

# ------------------------------------------------------------------ 4) label efficiency (protocol A)
erows = []
for m in MODELS:
    for bud, tag in sorted({**LE, 20000: MAIN}.items()):
        bi = boot(tag, m, "A", "int_EyePACS")
        be = [boot(tag, m, "A", t) for t in EXT]
        if bi is None or any(b is None for b in be):
            continue
        ext_draw = np.mean([b["draws"]["qwk"] for b in be], axis=0)
        erows.append(dict(model=m, train_images=bud, n_seeds=bi["n_seeds"], internal_qwk=fmt(bi["point"]["qwk"], ci(bi["draws"]["qwk"])),
                          external_mean_qwk=fmt(float(np.mean([b["point"]["qwk"] for b in be])), ci(ext_draw)),
                          **{t: fmt(b["point"]["qwk"], ci(b["draws"]["qwk"])) for t, b in zip(EXT, be)}))
if erows:
    E = pd.DataFrame(erows)
    E.to_csv(f"{OUT}/label_efficiency_final.csv", index=False)
    print("\n=== label efficiency, protocol A, QWK ===")
    print(E.to_string(index=False))

# ------------------------------------------------------------------ 5) linear probe vs fine-tuning
prow = []
for m in MODELS:
    for kind, tag in [("fine-tuned", MAIN), ("linear probe", PROBE)]:
        row = dict(model=m, training=kind)
        for t in ["int_EyePACS"] + EXT:
            b = boot(tag, m, "A", t)
            row[t] = "n/a" if b is None else fmt(b["point"]["qwk"], ci(b["draws"]["qwk"]))
        prow.append(row)
PR = pd.DataFrame(prow)
PR.to_csv(f"{OUT}/probe_final.csv", index=False)
print("\n=== linear probe vs fine-tuning, protocol A, QWK [95% CI] ===")
print(PR.to_string(index=False))
print(f"\nall saved to {OUT}  (total {(time.time() - t0) / 60:.1f} min)")
