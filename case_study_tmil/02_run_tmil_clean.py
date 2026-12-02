try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# Trains the published TMIL model (TMILv4) on our clean APTOS split, 5 repeats as in the paper, and summarises
# ACC, AUC, Kappa and Sensitivity as mean +/- SD (the paper's metrics). Run after aptos_clean_split.py.
# GPU (L4). Each finished repeat is copied to Drive; re-running the cell skips finished repeats, and an interrupted
# repeat resumes from its last finished epoch (checkpoint written to Drive after every epoch).
# Self-contained: clones the TMIL code and applies the compatibility patch below (no other file needed).
import os, glob, json, shutil, subprocess, sys
import numpy as np, pandas as pd

import torch as _t
if not _t.cuda.is_available():
    raise SystemExit("No GPU: Runtime > Change runtime type > L4 GPU, then run this cell again.")
ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
SPLIT = f"{ROOT}/APTOS_clean"                 # written by aptos_clean_split.py
RES = f"{ROOT}/APTOS_clean_results/TMILv4"    # results kept on Drive
LOCAL = "/content/APTOS_clean"
REPEATS = [1, 2, 3, 4, 5]
os.makedirs(RES, exist_ok=True)


def edit(repo, path, pairs):
    p = os.path.join(repo, path)
    s = open(p).read()
    for old, new in pairs:
        if old not in s:
            raise SystemExit(f"{path}: pattern not found: {old[:60]!r}")
        s = s.replace(old, new)
    open(p, "w").write(s)
    print("patched", path)


STEP_OLD = '            optimizer.zero_grad()\n            outputs = model(images.to(device))\n            loss = loss_function(outputs, labels.to(device))\n            loss.backward()\n            optimizer.step()'
STEP_NEW = "            optimizer.zero_grad()\n            # (added) same batch of 16, forwarded in TMIL_ACCUM chunks when the GPU has < 20 GB; gradients are summed with\n            # each chunk's share, so the update equals the full-batch update (the model has no BatchNorm)\n            outs = []\n            for xi, yi in zip(images.chunk(ACCUM), labels.chunk(ACCUM)):\n                oi = model(xi.to(device))\n                (loss_function(oi, yi.to(device)) * xi.shape[0] / images.shape[0]).backward()\n                outs.append(oi.detach())\n            outputs = torch.cat(outs)\n            loss = loss_function(outputs, labels.to(device))\n            optimizer.step()"
RESUME_OLD = '    for epoch in range(1, epochs+1):'
RESUME_NEW = "    # --- resume (added): last finished epoch is kept in CKPT_DIR on Drive; training itself is unchanged\n    import random, shutil\n    CK = os.environ.get('CKPT_DIR', '')\n    ACCUM = int(os.environ.get('TMIL_ACCUM', '1'))\n    start_epoch = 1\n    if CK:\n        os.makedirs(CK, exist_ok=True)\n        if os.path.exists(CK + '/ckpt_last.pt'):\n            ck = torch.load(CK + '/ckpt_last.pt', map_location='cpu', weights_only=False)\n            model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])\n            start_epoch, best_acc, best_epoch = ck['epoch'] + 1, ck['best_acc'], ck['best_epoch']\n            (saveTrainLoss, saveTrainAcc, saveDevLoss, saveValidAcc, saveValidSen, saveAUC, savekappa, save_lr) = ck['logs']\n            torch.set_rng_state(ck['rng_torch']); torch.cuda.set_rng_state_all(ck['rng_cuda'])\n            np.random.set_state(ck['rng_np']); random.setstate(ck['rng_py'])\n            shutil.copy(CK + '/best.pth', dir_name + '/' + model_name + '.pth')\n            print('resuming after epoch %d (best val acc so far %.3f at epoch %d)' % (ck['epoch'], best_acc, best_epoch))\n    for epoch in range(start_epoch, epochs+1):"
SAVE_OLD = "            torch.save(model.state_dict(), dir_name + '/' + model_name + '.pth')\n"
SAVE_NEW = "            torch.save(model.state_dict(), dir_name + '/' + model_name + '.pth')\n        if CK:\n            if best_epoch == epoch:\n                shutil.copy(dir_name + '/' + model_name + '.pth', CK + '/best.pth')\n            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch,\n                        'best_acc': best_acc, 'best_epoch': best_epoch,\n                        'logs': (saveTrainLoss, saveTrainAcc, saveDevLoss, saveValidAcc, saveValidSen, saveAUC, savekappa, save_lr),\n                        'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all(),\n                        'rng_np': np.random.get_state(), 'rng_py': random.getstate()}, CK + '/ckpt_tmp.pt')\n            os.replace(CK + '/ckpt_tmp.pt', CK + '/ckpt_last.pt')\n"


def patch_tmil(repo):
    # makes the published TMIL code run on current Colab and read our clean split; model, recipe and metrics unchanged
    edit(repo, "model/MILv4.py", [
        ("self.vit = vision_transformer.vit_small_patch16_224_in21k(num_classes=5, pretrained=True)",
         "import timm\n        self.vit = timm.create_model('vit_small_patch16_224.augreg_in21k', pretrained=os.environ.get('TMIL_PRETRAINED', '1') == '1', num_classes=5)"),
        ("y = self.vit.forward_features(input_patch[0])", "y = self.vit.forward_features(input_patch[0])[:, 0]"),
        ("torch.unsqueeze(self.vit.forward_features(input_patch[i]), 1)", "torch.unsqueeze(self.vit.forward_features(input_patch[i])[:, 0], 1)"),
        ("y = torch.squeeze(y)", "y = y.squeeze(-1)"),
        ("from timm.models import vision_transformer", "import os\nfrom timm.models import vision_transformer"),
    ])

    s = open(os.path.join(repo, "MIL.py")).read()
    s = s.replace('torch.device("cuda:1"', 'torch.device("cuda:0"')
    # label smoothing: the released code has 0.1 for AdamW, the paper (Section IV) states 0.05 -> follow the paper
    if s.count("        label_smoothing = 0.1\n") != 1:
        raise SystemExit("MIL.py: label_smoothing line not found")
    s = s.replace("        label_smoothing = 0.1\n", "        label_smoothing = 0.05   # paper value (released code: 0.1)\n")
    s = s.replace("        epochs = 110", "        epochs = int(os.environ.get('EPOCHS', 110))   # 110 as in the paper; EPOCHS=1 only for a quick test")
    s = s.replace("savedata.to_excel(writer, 'page_1', float_format='%.5f')\n    writer.save()",
                  "savedata.to_excel(writer, sheet_name='page_1', float_format='%.5f')\n    writer.close()")
    s = s.replace("    print('Finished')",
                  "    import json\n"
                  "    json.dump({'label_smoothing': 0.05, 'ACC': acc, 'AUC': auc, 'Kappa_quadratic': kappa1, 'Kappa_linear': kappa2, 'Sen': sen,\n"
                  "               'confusion_matrix': c.tolist(), 'n_test': int(total)},\n"
                  "              open(dir_name + '/result/test_metrics.json', 'w'), indent=1)\n"
                  "    print('Finished')")
    main_old = "\n".join([
        "    dataset_name = 'APTOS'",
        "    train_images_path, train_images_label, val_images_path, val_images_label = dataSplit.read_split_data(",
        "        '../data/' + dataset_name + '/train')",
        "    model, dir_name = main(args, train_images_path, train_images_label, val_images_path, val_images_label, dataset_name)",
        "    train_images_path, train_images_label, val_images_path, val_images_label = dataSplit.read_split_data(",
        "        '../data/' + dataset_name + '/test', val_rate=0)"])
    main_new = "\n".join([
        "    dataset_name = 'APTOS'",
        "    import random",
        "    seed = int(args.number)",
        "    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)",
        "    DATA = os.environ.get('DATA', '/content/APTOS_clean')",
        "    train_images_path, train_images_label, _, _ = dataSplit.read_split_data(DATA + '/train', val_rate=0)",
        "    val_images_path, val_images_label, _, _ = dataSplit.read_split_data(DATA + '/val', val_rate=0)",
        "    model, dir_name = main(args, train_images_path, train_images_label, val_images_path, val_images_label, dataset_name)",
        "    train_images_path, train_images_label, val_images_path, val_images_label = dataSplit.read_split_data(",
        "        DATA + '/test', val_rate=0)"])
    if main_old not in s:
        raise SystemExit("MIL.py: main block not found (already patched?)")
    s = s.replace(main_old, main_new)
    s = s.replace("model_name = dir_name = 'AMILv4' + args.number", "model_name = dir_name = os.environ.get('RUN_PREFIX', 'AMILv4_') + args.number")
    for old, new in [(RESUME_OLD, RESUME_NEW), (SAVE_OLD, SAVE_NEW), (STEP_OLD, STEP_NEW)]:
        if s.count(old) != 1:
            raise SystemExit("MIL.py: resume anchor not found: " + old[:50])
        s = s.replace(old, new)
    open(os.path.join(repo, "MIL.py"), "w").write(s)
    print("patched MIL.py")


# data on the local disk (much faster than reading 896 px images from Drive every epoch)
for s in ["train", "val", "test"]:
    if not os.path.isdir(f"{LOCAL}/{s}"):
        shutil.rmtree(f"{LOCAL}/{s}_partial", ignore_errors=True)   # a copy cut off half-way is never used
        shutil.copytree(f"{SPLIT}/{s}", f"{LOCAL}/{s}_partial")
        os.rename(f"{LOCAL}/{s}_partial", f"{LOCAL}/{s}")
print({s: len(glob.glob(f"{LOCAL}/{s}/*/*")) for s in ["train", "val", "test"]})

# fresh clone + patch every time the cell runs (finished repeats are already on Drive)
shutil.rmtree("/content/TMIL", ignore_errors=True)
subprocess.run(["git", "clone", "-q", "https://github.com/CNMaxYang/TMIL", "/content/TMIL"], check=True)
patch_tmil("/content/TMIL")

gpu = _t.cuda.get_device_properties(0)
ACCUM = "1" if gpu.total_memory > 20e9 else "2"   # batch 16 of 896 px images needs ~20 GB; on T4 (15 GB) run it as 2 x 8
print(f"GPU: {gpu.name}, {gpu.total_memory / 1e9:.0f} GB -> batch 16 forwarded in {ACCUM} chunk(s)")
env = dict(os.environ, DATA=LOCAL, RUN_PREFIX="TMILv4_clean_", TMIL_ACCUM=ACCUM)
for k in REPEATS:
    name = f"TMILv4_clean_{k}"
    mf = f"{RES}/{name}/result/test_metrics.json"
    if os.path.exists(mf) and json.load(open(mf)).get("label_smoothing") == 0.05:
        print("done already:", name)
        continue
    if os.path.exists(mf):   # finished with an older setting (label smoothing 0.1 or no TF32): train it again
        print(name, "was run with older settings -> running it again")
        shutil.rmtree(f"{RES}/{name}")
    print(f"\n===== repeat {k} =====")
    # stream the training output into the notebook (tqdm progress bars are skipped), keep the last lines for errors
    shutil.rmtree(f"{RES}/{name}_ckpt", ignore_errors=True)   # checkpoint of an older run with label smoothing 0.1
    ckpt = f"{RES}/{name}_ckpt05"   # last finished epoch + best weights, on Drive; an interrupted repeat resumes from here
    p = subprocess.Popen([sys.executable, "-u", "MIL.py", "--number", str(k), "--batch_size", "16"], cwd="/content/TMIL",
                         env=dict(env, CKPT_DIR=ckpt), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        for part in line.replace("\r", "\n").split("\n"):
            part = part.rstrip()
            if not part or "it/s]" in part or "s/it]" in part or "%|" in part:
                continue
            print(part, flush=True)
            tail = (tail + [part])[-40:]
    if p.wait() != 0:
        print("\n".join(tail))
        raise SystemExit(f"repeat {k} failed (the error is printed above)")
    shutil.copytree(f"/content/TMIL/{name}", f"{RES}/{name}", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.pth"))   # weights stay local (big); metrics and curves go to Drive
    shutil.copy(f"{ckpt}/best.pth", f"{RES}/{name}/best.pth")      # keep the best weights (~90 MB)
    shutil.rmtree(ckpt)                                              # repeat finished: resume checkpoint no longer needed

rows = []
for f in sorted(glob.glob(f"{RES}/TMILv4_clean_*/result/test_metrics.json")):
    m = json.load(open(f))
    rows.append({"run": f.split("/")[-3], "ACC": m["ACC"], "AUC": m["AUC"],
                 "Kappa": 100 * m["Kappa_quadratic"], "Sen": m["Sen"]})
T = pd.DataFrame(rows)
print(T.round(2).to_string(index=False))
summ = T[["ACC", "AUC", "Kappa", "Sen"]].agg(["mean", "std"]).T
summ["mean +/- SD"] = summ.apply(lambda r: f"{r['mean']:.1f} +/- {r['std']:.1f}", axis=1)
print("\nTMILv4 on the clean split (unit %):")
print(summ[["mean +/- SD"]].to_string())
print("\nPublished (random split, Table 1 of the paper): ACC 85.6 +/- 1.4, AUC 95.6 +/- 0.7, Kappa 90.7 +/- 0.6, Sen 73.7 +/- 1.6")
T.to_csv(f"{RES}/summary_runs.csv", index=False)
summ.to_csv(f"{RES}/summary.csv")
