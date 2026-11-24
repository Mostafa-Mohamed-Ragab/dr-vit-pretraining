try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass
import os

import os, io, time
import numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
SIZE = 384
WORKERS = 16
STALL_SECONDS = 300      # if nothing finishes for this long, give up on the stuck images (Drive reads can hang)
N_SAMPLE = 40           # images per dataset in the sample run
RUN_FULL = True         # False: sample sheet only. True: sample, then the full run (used for the paper)
EYEPACS_MAX = None      # None = all EyePACS images (used for the paper)

DATASETS = ["EyePACS", "APTOS", "DDR", "DeepDRiD", "IDRiD"]
files = ["eyepacs", "aptos", "ddr", "deepdrid", "idrid"]
U_ALL = pd.concat([pd.read_csv(f"{ROOT}/unified/{n}.csv") for n in files], ignore_index=True)
if not U_ALL.image_id.is_unique:
    raise ValueError("duplicate image_id across datasets")
unknown = set(U_ALL.dataset) - set(DATASETS)
if len(unknown) > 0:
    raise ValueError(f"unexpected dataset names: {unknown}")
print(pd.crosstab(U_ALL.dataset, U_ALL.label, margins=True).to_string())


def process(data):
    img = Image.open(io.BytesIO(data))
    w, h = img.size
    img.draft("RGB", (SIZE * 3 // 2, SIZE * 3 // 2))     # JPEG: decode at reduced size (much faster)
    a = np.asarray(img.convert("RGB"))
    sm = a[::4, ::4].astype(np.int16)
    H, W = sm.shape[:2]
    # background colour from the 4 corners (black for most images, grey for some DDR images)
    k = max(3, min(H, W) // 20)
    corners = np.concatenate([sm[:k, :k].reshape(-1, 3), sm[:k, -k:].reshape(-1, 3),
                              sm[-k:, :k].reshape(-1, 3), sm[-k:, -k:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    m = np.abs(sm - bg).max(axis=2) > 12
    rows = np.where(m.mean(axis=1) > 0.02)[0] * 4
    cols = np.where(m.mean(axis=0) > 0.02)[0] * 4
    if len(rows) < 5 or len(cols) < 5:
        r0, r1, c0, c1 = 0, a.shape[0] - 1, 0, a.shape[1] - 1
    else:
        r0 = rows[0]
        r1 = min(rows[-1] + 3, a.shape[0] - 1)
        c0 = cols[0]
        c1 = min(cols[-1] + 3, a.shape[1] - 1)
    a = a[r0:r1 + 1, c0:c1 + 1]
    s = max(a.shape[0], a.shape[1])
    # fill = fraction of the final square that differs from the background (low = crop problem)
    fill = float(min(1.0, m[r0 // 4:r1 // 4 + 1, c0 // 4:c1 // 4 + 1].sum() * 16 / (s * s)))
    canvas = np.zeros((s, s, 3), dtype=np.uint8)
    y0 = (s - a.shape[0]) // 2
    x0 = (s - a.shape[1]) // 2
    canvas[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    out = Image.fromarray(canvas).resize((SIZE, SIZE), Image.BILINEAR)
    return out, w, h, fill, int(bg.max())


def run(U, OUT):
    os.makedirs(OUT, exist_ok=True)

    def work(row):
        dst = f"{OUT}/{row['dataset']}/{row['image_id']}.jpg"
        try:
            if os.path.exists(dst):
                im = Image.open(dst)
                cm = im.info.get("comment", b"")
                try:
                    fl, bgl = cm.decode().split(",")
                    return row["image_id"], dst, -1, -1, float(fl), 0.0, 0.0, int(bgl), "cached"
                except Exception:
                    o = np.asarray(im.convert("RGB"))
                    return row["image_id"], dst, -1, -1, float((o.max(axis=2) > 10).mean()), 0.0, 0.0, -1, "cached"
            t0 = time.time()
            data = None
            for attempt in range(4):          # Drive sometimes throws a transient I/O error
                try:
                    with open(row["path"], "rb") as f:
                        data = f.read()
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(1.5 * (attempt + 1))
            t1 = time.time()
            out, w, h, fill, bgl = process(data)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            out.save(dst, quality=95, comment=f"{fill:.4f},{bgl}".encode())
            return row["image_id"], dst, w, h, fill, t1 - t0, time.time() - t1, bgl, "ok"
        except Exception as e:
            return row["image_id"], None, -1, -1, -1.0, 0.0, 0.0, -1, f"error: {type(e).__name__}: {e}"

    t0 = time.time()
    rows = U.to_dict("records")
    ex = ThreadPoolExecutor(WORKERS)
    futs = {ex.submit(work, r): k for k, r in enumerate(rows)}
    pending = set(futs)
    results = {}
    done_n = 0
    last_print = 0
    while pending:
        done, pending = wait(pending, timeout=STALL_SECONDS, return_when=FIRST_COMPLETED)
        if not done:
            print(f"no progress for {STALL_SECONDS}s: giving up on {len(pending)} stuck image(s). Run the cell again later to retry them.")
            break
        for f in done:
            results[futs[f]] = f.result()
            done_n += 1
        if done_n - last_print >= 500 or not pending:
            last_print = done_n
            el = time.time() - t0
            print(f"{done_n}/{len(rows)}  {el / 60:.1f} min  ETA {(el / done_n) * (len(rows) - done_n) / 60:.1f} min")
    ex.shutdown(wait=False, cancel_futures=True)
    for f in pending:
        k = futs[f]
        results[k] = (rows[k]["image_id"], None, -1, -1, -1.0, 0.0, 0.0, -1, "error: stalled (Drive did not respond)")
    res = [results[k] for k in range(len(rows))]
    R = pd.DataFrame(res, columns=["image_id", "proc_path", "w", "h", "fill", "read_s", "proc_s", "bg", "status"])
    P = U.merge(R, on="image_id")
    P.to_csv(f"{OUT}/processed.csv", index=False)
    total = time.time() - t0
    print(f"done in {total:.0f}s  ({total / len(P):.2f}s per image overall)")
    print("status:", P.status.str.split(":").str[0].value_counts().to_dict())
    ok = P[P.fill >= 0]
    print("fill by dataset (non-black fraction; low = crop problem):")
    print(ok.groupby("dataset").fill.describe()[["min", "25%", "50%", "max"]].round(2).to_string())
    print("images with fill < 0.45:", int((ok.fill < 0.45).sum()))
    print("images with a non-black background (bg > 15), by dataset:")
    print(ok[ok.bg > 15].groupby("dataset").size().to_string() if (ok.bg > 15).any() else "  none")
    print("mean seconds per image (read from Drive / process+save):")
    print(P[P.status == "ok"].groupby("dataset")[["read_s", "proc_s"]].mean().round(2).to_string())
    errs = P[P.status.str.startswith("error")]
    if len(errs) > 0:
        print("errors:", len(errs))
        print(errs[["image_id", "path", "status"]].head(10).to_string())
    return P


def sheet(P, path):
    ok = P[P.fill >= 0]
    sh = Image.new("RGB", (8 * 160, len(DATASETS) * 160))
    for r, ds in enumerate(DATASETS):
        d = ok[ok.dataset == ds].sort_values("fill").head(8)
        for c, p in enumerate(d.proc_path):
            sh.paste(Image.open(p).resize((160, 160)), (c * 160, r * 160))
    sh.save(path)
    from IPython.display import display
    print("rows top to bottom: " + ", ".join(DATASETS) + "  (8 lowest-fill images each)")
    display(sh)


Us = U_ALL.groupby("dataset", group_keys=False).sample(N_SAMPLE, random_state=0).reset_index(drop=True)
Ps = run(Us, f"{ROOT}/processed_{SIZE}_sample_v3")
sheet(Ps, f"{ROOT}/processed_{SIZE}_sample_v3/contact_sheet.jpg")

if not RUN_FULL:
    print("\nSample only. Look at the sheet, then set RUN_FULL = True for the full run.")
else:
    print("\n>>> look at the sheet above. If crops look wrong, press Stop now. Full run starts next.\n")
    # small datasets first, EyePACS last in random order (a partial run is still usable)
    small = U_ALL[U_ALL.dataset != "EyePACS"]
    ep = U_ALL[U_ALL.dataset == "EyePACS"]
    if EYEPACS_MAX is not None:
        # cap by patient (keep both eyes of each chosen patient), not by image
        pats = np.random.default_rng(0).permutation(ep.patient.unique())
        keep = set(pats[: EYEPACS_MAX // 2])
        ep = ep[ep.patient.isin(keep)]
    ep = ep.sample(frac=1.0, random_state=0)
    U = pd.concat([small, ep], ignore_index=True)
    print(f"full run: {len(U)} images")
    P = run(U, f"{ROOT}/processed_{SIZE}")
    sheet(P, f"{ROOT}/processed_{SIZE}/contact_sheet_worst.jpg")
