try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Writes the split and duplicate lists of the case study WITHOUT grades (image file names only), for the repository:
# ROOT/APTOS_clean_release/{splits,dropped,dup_pairs}.csv. Grades stay with the APTOS 2019 data (Kaggle terms).
import os
import pandas as pd

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
SRC, OUT = f"{ROOT}/APTOS_clean", f"{ROOT}/APTOS_clean_release"
os.makedirs(OUT, exist_ok=True)
pd.read_csv(f"{SRC}/splits.csv")[["id_code", "dgroup", "split"]].to_csv(f"{OUT}/splits.csv", index=False)
pd.read_csv(f"{SRC}/dropped.csv")[["id_code", "dgroup", "drop_reason"]].to_csv(f"{OUT}/dropped.csv", index=False)
D = pd.read_csv(f"{SRC}/dup_pairs.csv")
D[["id_i", "id_j", "cos"]].round({"cos": 4}).to_csv(f"{OUT}/dup_pairs.csv", index=False)
for f in sorted(os.listdir(OUT)):
    T = pd.read_csv(f"{OUT}/{f}")
    print(f, len(T), "rows, columns:", list(T.columns))
