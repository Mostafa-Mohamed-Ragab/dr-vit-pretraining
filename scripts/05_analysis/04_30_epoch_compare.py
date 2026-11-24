try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass
# Longer-training check: protocol A, seed 0, 10 epochs (main) vs 30 epochs, for M3 (RETFound-MAE) and M4 (size-matched control).
import json, os
ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
tests = ["int_EyePACS", "ext_APTOS", "ext_DDR", "ext_DeepDRiD", "ext_IDRiD", "ext_MESSIDOR2"]
R = {}
for m in ["M3", "M4"]:
    for ep, tag in [(10, "_384_20k"), (30, "_384_20k_ep30")]:
        f = f"{ROOT}/runs{tag}/{m}_A_s0/metrics.json"
        R[(m, ep)] = json.load(open(f)) if os.path.exists(f) else None
print(f"{'run':14s} {'best ep':>7s} {'val':>6s} " + " ".join(f"{t.split('_', 1)[1][:9]:>9s}" for t in tests) + "   (QWK)")
for (m, ep), r in R.items():
    if r is None:
        print(f"{m} {ep:2d} epochs    not finished yet")
        continue
    print(f"{m} {ep:2d} epochs   {str(r.get('best_epoch', '?')):>7s} {r['best_val_qwk']:6.3f} " + " ".join(f"{r['evals'].get(t, {}).get('qwk', float('nan')):9.3f}" for t in tests))
print("\nM3 minus M4 (QWK):")
for ep in [10, 30]:
    a, b = R[("M3", ep)], R[("M4", ep)]
    if a and b:
        print(f"  {ep:2d} epochs: " + " ".join(f"{a['evals'][t]['qwk'] - b['evals'][t]['qwk']:+9.3f}" if t in a['evals'] and t in b['evals'] else f"{'-':>9s}" for t in tests))
print("\nReading: if the M3-M4 gaps keep their sign and size at 30 epochs, the main result is not an artefact of the 10-epoch budget.")
