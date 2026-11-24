try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# 15: further result figures. Run AFTER 09_final_analysis_cell.py (and 13 for the M6 linear probe). CPU, about a minute. Each figure is skipped (with a message)
# if its input is not there yet, so the cell can be re-run as experiments finish.
#   fig13_heatmap_qwk / fig13b_heatmap_auc   every model x configuration x dataset (internal and external cells marked)
#   fig14_roc_protocolA                      ROC curves for referable DR, protocol A, mean over seeds
#   fig15_confusion                          row-normalised confusion matrices, protocol A, internal EyePACS and MESSIDOR-2
#   fig16_calibration                        reliability diagrams of the referable score
#   fig17_training_curves                    training loss and validation QWK per epoch (protocol A)
#   fig18_probe_vs_finetune                  frozen backbone (linear probe) vs full fine-tuning
#   fig19_leakage                            naive random split vs grouped split
#   fig21_label_agreement                    grade disagreement between repeated copies of the same image
#   fig22_robustness                         M3 vs M4 at each model's learning rates and at 30 epochs (seed 0)

import os, re, glob, json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
warnings.filterwarnings("ignore")

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
TAG = "_384_20k"
RUNS = f"{ROOT}/runs{TAG}"
SUM = f"{ROOT}/analysis_final/summary_final.csv"
FINAL = f"{ROOT}/analysis_final"
EXTRA = f"{ROOT}/analysis_extra"
OUT = os.environ.get("OUT_DIR", f"{ROOT}/figures")
os.makedirs(OUT, exist_ok=True)

MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]
LABEL = {"M1": "M1 DeiT-B (ImageNet)", "M2": "M2 DINOv2 ViT-B", "M3": "M3 RETFound-MAE ViT-L", "M4": "M4 ViT-L MAE (ImageNet)",
         "M5": "M5 RETFound-DINOv2 (MEH)", "M6": "M6 RETFound-MAE (MEH)"}
COL = {"M1": "#0072B2", "M2": "#009E73", "M3": "#D55E00", "M4": "#CC79A7", "M5": "#E69F00", "M6": "#56B4E9"}
MRK = {"M1": "o", "M2": "s", "M3": "D", "M4": "^", "M5": "P", "M6": "v"}
DSETS = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD", "MESSIDOR2"]
DNAME = {"EyePACS": "EyePACS", "APTOS": "APTOS", "DDR": "DDR", "DeepDRiD": "DeepDRiD", "IDRiD": "IDRiD", "MESSIDOR2": "MESSIDOR-2"}
CONFIGS = ["A", "B_EyePACS", "B_APTOS", "B_DDR", "B_DeepDRiD", "B_IDRiD"]
TESTS_A = ["int_EyePACS", "ext_APTOS", "ext_DDR", "ext_DeepDRiD", "ext_IDRiD", "ext_MESSIDOR2"]
tname = lambda t: DNAME.get(t.split("_", 1)[1], t) + (" (internal)" if t.startswith("int_") else "")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "legend.frameon": False})


def save(fig, name):
    for ext, kw in [("png", dict(dpi=300)), ("pdf", {}), ("tiff", dict(dpi=300))]:
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print("saved", name)


def parse(s):
    """'0.812 [0.790, 0.830]' -> (0.812, 0.790, 0.830); anything else -> None"""
    if not isinstance(s, str):
        return None
    v = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", s)
    return tuple(float(x) for x in v[:3]) if len(v) >= 3 else None


def runs_of(model, cfg, root=RUNS):
    return sorted(glob.glob(f"{root}/{model}_{cfg}_s*"))


def load_preds(model, cfg, test, root=RUNS):
    out = []
    for d in runs_of(model, cfg, root):
        f = f"{d}/preds_{test}.npz"
        if os.path.exists(f):
            z = np.load(f)
            out.append((z["y"].astype(int), z["p"].astype(np.float64)))
    return out


def step(name, fn):
    try:
        fn()
    except Exception as e:
        print(f"{name} skipped: {repr(e)[:220]}")


# ============================================================ heatmap of every model x configuration x dataset
def heatmap():
    S = pd.read_csv(SUM)
    for metric, fname, lab in [("qwk", "fig13_heatmap_qwk", "QWK"), ("auc_ref", "fig13b_heatmap_auc", "Referable-DR AUC")]:
        rows, M, ext = [], [], []
        for m in MODELS:
            for c in CONFIGS:
                held = None if c == "A" else c.split("_", 1)[1]
                vals, ex = [], []
                for d in DSETS:
                    is_ext = d == "MESSIDOR2" or (c == "A" and d != "EyePACS") or d == held
                    t = f"ext_{d}" if is_ext else f"int_{d}"
                    r = S[(S.model == m) & (S.config == c) & (S.test == t) & (S.metric == metric)]
                    vals.append(r["mean"].iloc[0] if len(r) else np.nan)
                    ex.append(is_ext)
                rows.append((m, c))
                M.append(vals)
                ext.append(ex)
        M = np.array(M, dtype=float)
        keep = ~np.isnan(M).all(axis=1)                  # drop configurations a model was not run on (M5, M6: protocol A only)
        M, rows, ext = M[keep], [r for r, k in zip(rows, keep) if k], [e for e, k in zip(ext, keep) if k]
        if not len(M) or np.isnan(M).all():
            raise RuntimeError("summary has no values")
        fin = M[np.isfinite(M)]
        vmin, vmax = np.floor(fin.min() * 20) / 20, np.ceil(fin.max() * 20) / 20
        fig, ax = plt.subplots(figsize=(5.6, 0.3 * len(rows) + 0.6))
        im = ax.imshow(M, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    dark = (M[i, j] - vmin) / (vmax - vmin + 1e-9) > 0.6
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.2, color="white" if dark else "#1a1a1a",
                            fontweight="bold" if ext[i][j] else "normal")
                    if ext[i][j]:
                        ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, fill=False, ec="#D55E00", lw=1.1))
                else:
                    ax.text(j, i, "-", ha="center", va="center", fontsize=6.5, color="#999999")
        ax.set_xticks(range(len(DSETS)))
        ax.set_xticklabels([DNAME[d] for d in DSETS], fontsize=7)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([("A" if c == "A" else f"B, {c[2:]} out") for m, c in rows], fontsize=6.6)
        for k, m in enumerate([m for m in MODELS if any(r[0] == m for r in rows)]):
            ii = [i for i, r in enumerate(rows) if r[0] == m]
            ax.text(-2.55, (ii[0] + ii[-1]) / 2, m, ha="center", va="center", fontsize=8, fontweight="bold",
                    color=COL[m], rotation=90 if len(ii) > 1 else 0, transform=ax.transData, clip_on=False)
            if ii[0] > 0:
                ax.axhline(ii[0] - 0.5, color="white", lw=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.ax.tick_params(labelsize=6.5)
        cb.set_label(f"{lab}, mean over seeds", fontsize=7)
        ax.set_title(f"{lab} for every model, configuration and test set (bold, outlined = external test)", fontsize=7.5, loc="left", pad=22)
        save(fig, fname)


# ============================================================ ROC curves, protocol A
def roc_fig():
    grid = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.0), sharex=True, sharey=True)
    drawn = 0
    for ax, t in zip(axes.ravel(), TESTS_A):
        for m in MODELS:
            P = load_preds(m, "A", t)
            if not P:
                continue
            tprs, aucs = [], []
            for y, p in P:
                r = (y >= 2).astype(int)
                if 0 < r.sum() < len(r):
                    fpr, tpr, _ = roc_curve(r, p[:, 1])
                    tprs.append(np.interp(grid, fpr, tpr))
                    aucs.append(roc_auc_score(r, p[:, 1]))
            if tprs:
                ax.plot(grid, np.mean(tprs, 0), color=COL[m], lw=1.3, label=f"{m}  {np.mean(aucs):.3f}")
                drawn += 1
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.7, ls="--")
        ax.set_title(tname(t), fontsize=7.5, loc="left")
        ax.legend(loc="lower right", fontsize=6.2, title="AUC", title_fontsize=6.2, handlelength=1.2)
        ax.set_aspect("equal")
        ax.grid(color="#eeeeee", lw=0.5)
    if not drawn:
        raise RuntimeError("no prediction files")
    for ax in axes[-1]:
        ax.set_xlabel("1 - specificity")
    for ax in axes[:, 0]:
        ax.set_ylabel("Sensitivity")
    fig.suptitle("Referable DR (grade >= 2), protocol A: ROC curves averaged over seeds", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig14_roc_protocolA")


# ============================================================ confusion matrices
def confusion_fig():
    tests = ["int_EyePACS", "ext_MESSIDOR2"]
    MS = [m for m in MODELS if load_preds(m, "A", tests[0])] or MODELS[:4]
    fig, axes = plt.subplots(len(tests), len(MS), figsize=(min(7.4, 1.45 * len(MS)), 3.6), squeeze=False)
    drawn = 0
    for r, t in enumerate(tests):
        for c, m in enumerate(MS):
            ax = axes[r, c]
            P = load_preds(m, "A", t)
            C = np.zeros((5, 5))
            for y, p in P:
                g = np.clip(np.rint(p.sum(1)), 0, 4).astype(int)
                np.add.at(C, (y, g), 1)
            if C.sum() == 0:                  # no predictions yet (e.g. M1 on MESSIDOR-2 before the rerun): keep the slot and say so
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.text(0.5, 0.5, "not yet\navailable", ha="center", va="center", fontsize=7, color="#888888", transform=ax.transAxes)
                if c == 0:
                    ax.set_ylabel(f"{tname(t)}\ntrue grade", fontsize=7)
                continue
            drawn += 1
            Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
            ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, f"{Cn[i, j] * 100:.0f}", ha="center", va="center", fontsize=5.0, color="white" if Cn[i, j] > 0.55 else "#222222")
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.tick_params(labelsize=6, length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(LABEL[m].replace(" ", "\n", 1), fontsize=6.0, color=COL[m], fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{tname(t)}\ntrue grade", fontsize=7)
            if r == len(tests) - 1:
                ax.set_xlabel("predicted grade", fontsize=7)
    if not drawn:
        raise RuntimeError("no prediction files")
    fig.suptitle("Protocol A: confusion matrices, % of each true grade (rows sum to 100), pooled over seeds", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig15_confusion")


# ============================================================ reliability diagrams
def calib_fig():
    tests = ["int_EyePACS", "ext_MESSIDOR2", "ext_APTOS"]
    fig, axes = plt.subplots(1, len(tests), figsize=(7.4, 2.8), sharey=True)
    bins = np.linspace(0, 1, 11)
    drawn = 0
    for ax, t in zip(axes, tests):
        for m in MODELS:
            P = load_preds(m, "A", t)
            if not P:
                continue
            y = np.concatenate([(a >= 2).astype(int) for a, _ in P])
            s = np.concatenate([p[:, 1] for _, p in P])
            k = np.clip(np.digitize(s, bins) - 1, 0, 9)
            xs, ys, ece = [], [], 0.0
            for b in range(10):
                sel = k == b
                if sel.sum() >= 10:
                    xs.append(s[sel].mean())
                    ys.append(y[sel].mean())
                if sel.any():
                    ece += sel.mean() * abs(s[sel].mean() - y[sel].mean())
            ax.plot(xs, ys, marker=MRK[m], ms=3.5, color=COL[m], lw=1.1, label=f"{m}  ECE {ece:.3f}")
            drawn += 1
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.7, ls="--")
        ax.set_title(tname(t), fontsize=7.5, loc="left")
        ax.set_xlabel("Predicted P(grade >= 2)")
        ax.legend(fontsize=5.4, loc="upper left", handlelength=1.0)
        ax.set_aspect("equal")
        ax.grid(color="#eeeeee", lw=0.5)
    if not drawn:
        raise RuntimeError("no prediction files")
    axes[0].set_ylabel("Observed share referable")
    fig.suptitle("Calibration of the referable score, protocol A (10 equal-width bins, seeds pooled)", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig16_calibration")


# ============================================================ training curves
def curves_fig():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    drawn = 0
    for m in MODELS:
        H = []
        for d in runs_of(m, "A"):
            f = f"{d}/metrics.json"
            if os.path.exists(f):
                h = json.load(open(f)).get("history", [])
                if h:
                    H.append(pd.DataFrame(h))
        if not H:
            continue
        drawn += 1
        for ax, col in zip(axes, ["loss", "val_qwk"]):
            A = pd.concat([h.set_index("epoch")[col] for h in H], axis=1)
            ax.plot(A.index, A.mean(1), color=COL[m], lw=1.3, marker=MRK[m], ms=3, label=LABEL[m])
            ax.fill_between(A.index, A.min(1), A.max(1), color=COL[m], alpha=0.15, lw=0)
    if not drawn:
        raise RuntimeError("no metrics.json with history")
    axes[0].set_ylabel("Training loss (BCE)")
    axes[1].set_ylabel("Validation QWK")
    for ax, ttl in zip(axes, ["a  Training loss", "b  Validation QWK (EyePACS fold 0)"]):
        ax.set_xlabel("Epoch")
        ax.set_title(ttl, loc="left", fontsize=8, fontweight="bold")
        ax.grid(color="#eeeeee", lw=0.5)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig17_training_curves")


# ============================================================ linear probe vs fine-tuning
def probe_fig():
    P = pd.read_csv(f"{FINAL}/probe_final.csv")
    tests = [t for t in TESTS_A if t in P.columns]
    fig, axes = plt.subplots(1, len(tests), figsize=(7.4, 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tests):
        for m in MODELS:
            fr = P[(P.model == m) & (P.training == "linear probe")]
            ft = P[(P.model == m) & (P.training == "fine-tuned")]
            if not len(fr) or not len(ft):
                continue
            a, b = parse(fr[t].iloc[0]), parse(ft[t].iloc[0])
            if a is None or b is None:
                continue
            ax.plot([0, 1], [a[0], b[0]], color=COL[m], lw=1.2, marker=MRK[m], ms=4, label=LABEL[m])
            ax.errorbar([0, 1], [a[0], b[0]], yerr=[[a[0] - a[1], b[0] - b[1]], [a[2] - a[0], b[2] - b[0]]], fmt="none", ecolor=COL[m], elinewidth=0.7, capsize=0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["frozen", "fine-\ntuned"], fontsize=6.6)
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(tname(t).replace(" (internal)", "\n(internal)"), fontsize=7, loc="left")
        ax.grid(axis="y", color="#eeeeee", lw=0.5)
    axes[0].set_ylabel("QWK, protocol A")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Frozen features (linear probe) versus full fine-tuning, QWK with 95% patient-level interval", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    save(fig, "fig18_probe_vs_finetune")


# ============================================================ leakage
def leakage_fig():
    L = pd.read_csv(f"{FINAL}/leakage_final.csv")
    L = L[L.metric == "qwk"].reset_index(drop=True)
    rep_f = f"{ROOT}/runs_leak_naive/leak_report.json"
    if os.path.exists(rep_f):
        L["share_leaked_in_test"] = json.load(open(rep_f))["naive"]["EyePACS"]["frac"]
    fig, ax = plt.subplots(figsize=(5.6, 0.45 * len(L) + 1.3))
    for yi, r in L.iterrows():
        for k, (col, lab, c, mk) in enumerate([("grouped", "grouped split (this study)", "#0072B2", "o"), ("naive", "naive random split", "#E69F00", "s")]):
            v = parse(r[col])
            if v is None:
                continue
            y = yi + (k - 0.5) * 0.28
            ax.plot([v[1], v[2]], [y, y], color=c, lw=1.4)
            ax.plot(v[0], y, mk, color=c, ms=5, mec="white", mew=0.5, label=lab if yi == 0 else None)
    ax.set_yticks(range(len(L)))
    ax.set_yticklabels([tname(t) for t in L.test])
    ax.invert_yaxis()
    ax.set_xlabel("QWK, M1 protocol A, 95% interval")
    ax.grid(axis="x", color="#eeeeee", lw=0.5)
    note = ""
    if "share_leaked_in_test" in L.columns and L.share_leaked_in_test.notna().any():
        note = f"; {L.share_leaked_in_test.dropna().iloc[0] * 100:.1f}% of naive EyePACS test images share a patient with training"
    ax.set_title("M1 trained on a naive random split versus the grouped split" + ("\n" + note[2:] if note else ""), fontsize=7.5, loc="left")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig19_leakage")


# ============================================================ duplicate label agreement
def agreement_fig():
    R = pd.read_csv(f"{EXTRA}/duplicate_label_agreement.csv", index_col=0)
    R = R[R.groups > 0]
    order = [d for d in ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD", "ALL"] if d in R.index]
    R = R.loc[order]
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(R) + 1.2))
    for yi, (d, r) in enumerate(R.iterrows()):
        ci = parse(f"{r.conflict_rate} {r.conflict_ci}")
        c = "#333333" if d == "ALL" else "#0072B2"
        ax.barh(yi, r.conflict_rate * 100, color=c, height=0.6)
        if ci:
            ax.plot([ci[1] * 100, ci[2] * 100], [yi, yi], color="#222222", lw=0.9)
        ax.text(max(r.conflict_rate, ci[2] if ci else 0) * 100 + 1, yi, f"{int(r.groups_with_conflict)} of {int(r.groups)}", va="center", fontsize=6.6, color="#444444")
    ax.set_yticks(range(len(R)))
    ax.set_yticklabels(["All datasets" if d == "ALL" else d for d in R.index])
    ax.invert_yaxis()
    ax.set_xlabel("Duplicate groups whose copies carry different grades, %\n(bar = estimate, line = 95% cluster-bootstrap interval)")
    ax.set_title("Label disagreement between copies of the same image", fontsize=8, loc="left", fontweight="bold")
    ax.grid(axis="x", color="#eeeeee", lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig21_label_agreement")


# ============================================================ robustness of M3 vs M4: learning rate and training length (seed 0)
def robustness_fig():
    def ev(path):
        f = f"{path}/metrics.json"
        return json.load(open(f))["evals"] if os.path.exists(f) else None
    rows = [("M3", "lr 2.5e-5", f"{ROOT}/runs{TAG}_m3lr2.5e-5/M3_A_s0"), ("M3", "lr 5e-5 (main)", f"{RUNS}/M3_A_s0"),
            ("M3", "lr 1e-4", f"{ROOT}/runs{TAG}_m3lr1e-4/M3_A_s0"), ("M3", "lr 2e-4", f"{ROOT}/runs{TAG}_m3lr2e-4/M3_A_s0"),
            ("M4", "lr 5e-5 (main)", f"{RUNS}/M4_A_s0"), ("M4", "lr 1e-4", f"{ROOT}/runs{TAG}_m4lr1e-4/M4_A_s0")]
    got = [(m, lab, ev(p)) for m, lab, p in rows]
    got = [g for g in got if g[2] is not None]
    if len(got) < 3:
        raise RuntimeError("learning-rate runs not found")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    shade = {"M3": ["#F6C9A8", "#D55E00", "#A04600", "#5E2900"], "M4": ["#CC79A7", "#7A3A63"]}
    cnt = {"M3": 0, "M4": 0}
    nser = len(got)
    for k, (m, lab, e) in enumerate(got):
        xs = np.arange(len(TESTS_A)) + (k - (nser - 1) / 2) * 0.12
        c = shade[m][cnt[m] % len(shade[m])]
        cnt[m] += 1
        ax.plot(xs, [e.get(t, {}).get("qwk", np.nan) for t in TESTS_A], MRK[m], color=c, ms=4.2, mec="white", mew=0.4, label=f"{m}, {lab}", ls="none")
    ax.set_xticks(range(len(TESTS_A)))
    ax.set_xticklabels([tname(t).replace(" (internal)", "\n(internal)") for t in TESTS_A], fontsize=6.4)
    ax.set_ylabel("QWK, protocol A, seed 0")
    ax.set_title("a  Peak learning rate (10 epochs)", loc="left", fontsize=8, fontweight="bold")
    ax.grid(axis="y", color="#eeeeee", lw=0.5)
    ax.legend(fontsize=5.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), handletextpad=0.2, columnspacing=0.8)
    ax = axes[1]
    drawn = 0
    for k, (m, ep, path) in enumerate([("M3", 10, f"{RUNS}/M3_A_s0"), ("M3", 30, f"{ROOT}/runs{TAG}_ep30/M3_A_s0"),
                                       ("M4", 10, f"{RUNS}/M4_A_s0"), ("M4", 30, f"{ROOT}/runs{TAG}_ep30/M4_A_s0")]):
        e = ev(path)
        if e is None:
            continue
        drawn += 1
        xs = np.arange(len(TESTS_A)) + (k - 1.5) * 0.16
        ax.plot(xs, [e.get(t, {}).get("qwk", np.nan) for t in TESTS_A], MRK[m], color=COL[m] if ep == 30 else "white", mec=COL[m], mew=1.1, ms=4.5,
                ls="none", label=f"{m}, {ep} epochs")
    e5 = ev(f"{RUNS}/M5_A_s0")
    if e5 is not None:
        for j, t in enumerate(TESTS_A):
            v = e5.get(t, {}).get("qwk", np.nan)
            ax.plot([j - 0.36, j + 0.36], [v, v], color=COL["M5"], lw=1.4, label="M5, 10 epochs" if j == 0 else None)
    if not drawn:
        raise RuntimeError("30-epoch runs not found")
    ax.set_xticks(range(len(TESTS_A)))
    ax.set_xticklabels([tname(t).replace(" (internal)", "\n(internal)") for t in TESTS_A], fontsize=6.4)
    ax.set_title("b  Training length", loc="left", fontsize=8, fontweight="bold")
    ax.grid(axis="y", color="#eeeeee", lw=0.5)
    ax.legend(fontsize=5.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), handletextpad=0.2, columnspacing=0.8)
    fig.suptitle("RETFound-MAE (M3) versus its ImageNet MAE control (M4): learning rate and training length", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig22_robustness")


for name, fn in [("heatmap", heatmap), ("ROC", roc_fig), ("confusion", confusion_fig), ("calibration", calib_fig),
                 ("training curves", curves_fig), ("probe vs fine-tune", probe_fig), ("leakage", leakage_fig),
                 ("label agreement", agreement_fig), ("robustness", robustness_fig)]:
    step(name, fn)
print("\nfigures in", OUT)
