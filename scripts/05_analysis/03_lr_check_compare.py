try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass
# Learning-rate check, Protocol A, seed 0: M3 at 2.5e-5 / 5e-5 (main) / 1e-4 / 2e-4 and M4 at 5e-5 (main) / 1e-4.
import json, os
ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
rows = [("M3 lr 2.5e-5", f"{ROOT}/runs_384_20k_m3lr2.5e-5/M3_A_s0"),
        ("M3 lr 5e-5 (main)", f"{ROOT}/runs_384_20k/M3_A_s0"),
        ("M3 lr 1e-4", f"{ROOT}/runs_384_20k_m3lr1e-4/M3_A_s0"),
        ("M3 lr 2e-4", f"{ROOT}/runs_384_20k_m3lr2e-4/M3_A_s0"),
        ("M4 lr 5e-5 (main, reference)", f"{ROOT}/runs_384_20k/M4_A_s0"),
        ("M4 lr 1e-4", f"{ROOT}/runs_384_20k_m4lr1e-4/M4_A_s0")]
tests = ["int_EyePACS", "ext_APTOS", "ext_DDR", "ext_DeepDRiD", "ext_IDRiD", "ext_MESSIDOR2"]
print(f"{'run':32s} {'val':>6s} " + " ".join(f"{t.replace('ext_','').replace('int_','')[:9]:>9s}" for t in tests) + "   (QWK)")
for name, d in rows:
    f = f"{d}/metrics.json"
    if not os.path.exists(f):
        print(f"{name:32s} not finished yet"); continue
    r = json.load(open(f))
    print(f"{name:32s} {r['best_val_qwk']:6.3f} " + " ".join(f"{r['evals'].get(t, {}).get('qwk', float('nan')):9.3f}" for t in tests))
print("\nM3 minus M4, each at its best validation QWK:")
best = {}
for name, d in rows:
    f = f"{d}/metrics.json"
    if os.path.exists(f):
        r = json.load(open(f)); m = name.split()[0]
        if m not in best or r["best_val_qwk"] > best[m][1]["best_val_qwk"]:
            best[m] = (name, r)
if "M3" in best and "M4" in best:
    a, b = best["M3"][1], best["M4"][1]
    print(f"  {best['M3'][0]}  vs  {best['M4'][0]}")
    print("  " + " ".join(f"{t.replace('ext_','').replace('int_','')[:9]:>9s}" for t in tests))
    print("  " + " ".join(f"{a['evals'][t]['qwk'] - b['evals'][t]['qwk']:+9.3f}" if t in a['evals'] and t in b['evals'] else f"{'-':>9s}" for t in tests))
print("\nReading: if M3's QWK at 2.5e-5 or 1e-4 moves by < ~0.02 on most tests and never overtakes M4 on the external sets, the M3-vs-M4 result is not a tuning artefact.")
