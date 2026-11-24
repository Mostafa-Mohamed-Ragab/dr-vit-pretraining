try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# 17: prints the training time (minutes) and throughput of every protocol A run, for Table Y. CPU, seconds.
import os, glob, json
import numpy as np

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
rows = {}
for f in sorted(glob.glob(f"{ROOT}/runs_384_20k/M*_A_s*/metrics.json")):
    r = json.load(open(f))
    rows.setdefault(r["model"], []).append((r["seed"], r.get("train_min"), r.get("train_img_s")))
for m, v in sorted(rows.items()):
    mins = [t for _, t, _ in v if t is not None]
    ips = [s for _, _, s in v if s is not None]
    print(f"{m}: train_min per seed {[round(t, 1) for t in mins]}  mean {np.mean(mins):.1f} min  |  {np.mean(ips):.0f} images/s")
