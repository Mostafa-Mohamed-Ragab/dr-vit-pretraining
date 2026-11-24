try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

import os, time, shutil
import numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
CACHE_LOCAL = "/content/cache"
RES = 384
WORKERS = 32
STALL_SECONDS = 120          # if no image finishes for this long, stop and keep the progress (run the cell again to continue)
COPY_TO_DRIVE = True         # a 384 cache is about 23 GB; saved on Drive as ONE file so a new session restores it in minutes

TABLE = f"{ROOT}/unified/final_table.csv"
DRIVE_CACHE = f"{ROOT}/cache"
os.makedirs(CACHE_LOCAL, exist_ok=True)
os.makedirs(DRIVE_CACHE, exist_ok=True)

T = pd.read_csv(TABLE)
if T.label.isna().any():
    raise ValueError("NaN labels in final_table.csv")
T = T.reset_index(drop=True)
T["idx"] = np.arange(len(T))
N = len(T)
print(f"{N} images")
print(pd.crosstab(T.dataset, T.label, margins=True).to_string())

arr_path = f"{CACHE_LOCAL}/img{RES}.u8"
drive_arr = f"{DRIVE_CACHE}/img{RES}.u8"
tab_path = f"{DRIVE_CACHE}/cache_table_{RES}.csv"
done_flag = f"{CACHE_LOCAL}/DONE_{RES}"
done_path = f"{CACHE_LOCAL}/done_{RES}.npy"
nbytes = N * RES * RES * 3

# 1) a finished cache is on Drive: copy that single file (much faster than reading 53k small images)
if COPY_TO_DRIVE and not os.path.exists(done_flag) and os.path.exists(drive_arr) and os.path.exists(tab_path):
    old = pd.read_csv(tab_path)
    if len(old) == N and (old.proc_path.values == T.proc_path.values).all() and os.path.getsize(drive_arr) == nbytes:
        t0 = time.time()
        shutil.copy(drive_arr, arr_path)
        open(done_flag, "w").write("ok")
        print(f"copied cache from Drive in {time.time() - t0:.0f}s")

# 2) otherwise build it from the processed images (progress is kept if the cell stops)
if not os.path.exists(done_flag):
    reuse = os.path.exists(arr_path) and os.path.getsize(arr_path) == nbytes and os.path.exists(done_path)
    arr = np.memmap(arr_path, dtype=np.uint8, mode="r+" if reuse else "w+", shape=(N, RES, RES, 3))
    done = np.load(done_path) if reuse else np.zeros(N, dtype=bool)
    todo = np.where(~done)[0]
    print(f"{int(done.sum())} images already cached, {len(todo)} to load")

    def load(i):
        p = T.proc_path.iloc[i]
        for attempt in range(4):
            try:
                with open(p, "rb") as f:
                    data = f.read()
                import io
                im = Image.open(io.BytesIO(data)).convert("RGB")
                if im.size != (RES, RES):
                    im = im.resize((RES, RES), Image.LANCZOS)
                arr[i] = np.asarray(im)
                return i, True
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return i, False

    t0 = time.time()
    ex = ThreadPoolExecutor(WORKERS)
    futs = {ex.submit(load, int(i)): int(i) for i in todo}
    pending = set(futs)
    n_new = 0
    last_print = 0
    last_save = time.time()
    stalled = False
    while pending:
        fin, pending = wait(pending, timeout=STALL_SECONDS, return_when=FIRST_COMPLETED)
        if not fin:
            print(f"no image finished in {STALL_SECONDS}s ({len(pending)} still pending): Drive seems stuck. Stopping; progress is kept.")
            stalled = True
            break
        for f in fin:
            i, ok = f.result()
            if ok:
                done[i] = True
                n_new += 1
        if n_new - last_print >= 2000:
            last_print = n_new
            el = time.time() - t0
            print(f"{int(done.sum())}/{N}  {el / 60:.1f} min  ETA {el / n_new * (len(todo) - n_new) / 60:.1f} min")
        if time.time() - last_save > 120:
            np.save(done_path, done)
            last_save = time.time()
    ex.shutdown(wait=False, cancel_futures=True)
    arr.flush()
    np.save(done_path, done)
    missing = int((~done).sum())
    if missing > 0:
        raise RuntimeError(f"{missing} images are not cached yet. Run the cell again: it continues from where it stopped.")
    open(done_flag, "w").write("ok")
    t1 = time.time()
    if COPY_TO_DRIVE:
        shutil.copy(arr_path, drive_arr)
        T.to_csv(tab_path, index=False)
    print(f"cache built in {(t1 - t0) / 60:.1f} min" + (f", copied to Drive in {time.time() - t1:.0f}s" if COPY_TO_DRIVE else ", not copied to Drive"))

T.to_csv(f"{CACHE_LOCAL}/cache_table.csv", index=False)
arr = np.memmap(arr_path, dtype=np.uint8, mode="r", shape=(N, RES, RES, 3))
print("sanity: mean pixel of 5 random images:", [round(float(arr[i].mean()), 1) for i in np.random.default_rng(0).integers(0, N, 5)])
print("cache ready:", arr_path)
