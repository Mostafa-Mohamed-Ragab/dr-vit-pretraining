try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# M6 setup: download RETFound-MAE pretrained on Moorfields (MEH) images (the same data as M5), check it loads into the
# timm ViT-L/16 exactly like M3, and run one forward pass. Run ONCE before m6_train_run.py. A few minutes, CPU or GPU.
# Before running: open https://huggingface.co/YukunZhou/RETFound_mae_meh while logged in and accept the access terms.
# The token is asked for interactively and is NOT saved anywhere. Delete it on Hugging Face after this cell if you like.
# Output: {ROOT}/weights/RETFound_mae_meh.pth

import os, getpass, shutil
import torch, timm

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
REPO = "YukunZhou/RETFound_mae_meh"
DST = f"{ROOT}/weights/RETFound_mae_meh.pth"
os.makedirs(f"{ROOT}/weights", exist_ok=True)

if not os.path.exists(DST):
    from huggingface_hub import HfApi, hf_hub_download
    tok = getpass.getpass("Hugging Face token (read access; not stored): ")
    files = HfApi().list_repo_files(REPO, token=tok)
    print("files in the repository:", files)
    pth = [f for f in files if f.endswith((".pth", ".pt", ".bin", ".safetensors"))]
    if not pth:
        raise RuntimeError("no weight file found in the repository listing above")
    p = hf_hub_download(REPO, pth[0], token=tok)
    del tok
    if pth[0].endswith(".safetensors"):
        from safetensors.torch import load_file
        torch.save(load_file(p), DST)
    else:
        shutil.copy(p, DST)
    print("saved", DST, f"{os.path.getsize(DST) / 1e9:.2f} GB")


def load_retfound(model, path):                     # identical to the loader in m6_train_run.py
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck
    for key in ["model", "state_dict", "teacher"]:
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    new = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        k = k.replace("module.", "")
        for pre in ["backbone.", "encoder.", "model.", "_orig_mod."]:
            if k.startswith(pre):
                k = k[len(pre):]
        if k.startswith("decoder") or k.startswith("mask_token") or k.startswith("head"):
            continue
        if k.startswith("fc_norm."):
            k = "norm." + k[len("fc_norm."):]
        new[k] = v
    print("checkpoint:", len(new), "encoder tensors; pos_embed", tuple(new["pos_embed"].shape), "; patch", tuple(new["patch_embed.proj.weight"].shape))
    if "pos_embed" in new and new["pos_embed"].shape != model.pos_embed.shape:
        from timm.layers import resample_abs_pos_embed
        new["pos_embed"] = resample_abs_pos_embed(new["pos_embed"], new_size=model.patch_embed.grid_size, num_prefix_tokens=1)
    res = model.load_state_dict(new, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith("head")]
    print(f"missing {bad}, unexpected {list(res.unexpected_keys)[:8]}")
    if bad or res.unexpected_keys:
        raise RuntimeError("checkpoint does not match timm vit_large_patch16_224 (see keys above): send this output")


m = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0, img_size=384)
load_retfound(m, DST)
with torch.no_grad():
    f = m(torch.randn(2, 3, 384, 384))
print("forward OK, feature shape", tuple(f.shape), "| finite:", bool(torch.isfinite(f).all()))
print("M6 ready: run m6_train_run.py next")
