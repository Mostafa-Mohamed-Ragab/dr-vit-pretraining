try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

# M5 setup: download RETFound-DINOv2 (MEH) weights once, check they load into the timm ViT-L/14, and record which timm model fits.
# Before running: open https://huggingface.co/YukunZhou/RETFound_dinov2_meh while logged in and accept the access terms
# (same as for the MAE weights). The token is asked for interactively and is NOT saved anywhere.
# Output: {ROOT}/weights/RETFound_dinov2_meh.pth  and  {ROOT}/weights/RETFound_dinov2_meh.json (timm name)

import os, re, json, getpass, shutil
import timm
ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/datasets")
REPO = "YukunZhou/RETFound_dinov2_meh"
DST = f"{ROOT}/weights/RETFound_dinov2_meh.pth"
os.makedirs(f"{ROOT}/weights", exist_ok=True)
import torch


def _pick_state_dict(ck):
    sd = ck
    for key in ["teacher", "model", "state_dict", "student"]:
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    return sd


def retfound_dinov2_keys(path):
    """Read the checkpoint and convert its keys to timm names. Returns (state_dict, has_registers)."""
    sd = _pick_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    new = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        changed = True
        while changed:                                   # strip wrapper prefixes in any order
            changed = False
            for pre in ["module.", "backbone.", "encoder.", "model.", "_orig_mod."]:
                if k.startswith(pre):
                    k, changed = k[len(pre):], True
        if k.startswith(("dino_head", "ibot_head", "head", "mask_token", "decoder", "fc_norm")):
            continue
        k = re.sub(r"^blocks\.\d+\.(\d+)\.", r"blocks.\1.", k)     # DINOv2 BlockChunk: blocks.<chunk>.<global index>.
        k = k.replace("register_tokens", "reg_token")
        k = k.replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2.")
        new[k] = v
    return new, "reg_token" in new


def load_retfound_dinov2(model, path):
    from timm.layers import resample_abs_pos_embed
    new, _ = retfound_dinov2_keys(path)
    if "pos_embed" in new and new["pos_embed"].shape != model.pos_embed.shape:
        g = model.patch_embed.grid_size
        n_old = new["pos_embed"].shape[1]
        n_pre = 1 if int(round((n_old - 1) ** 0.5)) ** 2 == n_old - 1 else 0     # class-token position kept apart
        print(f"resampling RETFound-DINOv2 pos_embed {tuple(new['pos_embed'].shape)} -> grid {g}")
        new["pos_embed"] = resample_abs_pos_embed(new["pos_embed"], new_size=g, num_prefix_tokens=n_pre)
    res = model.load_state_dict(new, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith("head")]
    print(f"RETFound-DINOv2 weights: {len(new)} tensors loaded, missing {bad[:8]}, unexpected {list(res.unexpected_keys)[:8]}")
    if bad or res.unexpected_keys:
        raise RuntimeError("RETFound-DINOv2 checkpoint does not match the timm model (see keys above)")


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

new, has_reg = retfound_dinov2_keys(DST)
print(f"{len(new)} tensors; registers: {has_reg}; pos_embed {tuple(new['pos_embed'].shape)}; patch {tuple(new['patch_embed.proj.weight'].shape)}")
name = "vit_large_patch14_reg4_dinov2" if has_reg else "vit_large_patch14_dinov2"
m = timm.create_model(name, pretrained=False, num_classes=0, img_size=378)
load_retfound_dinov2(m, DST)                      # raises if anything does not match
with torch.no_grad():
    f = m(torch.randn(2, 3, 378, 378))
print("forward OK, feature shape", tuple(f.shape), "| finite:", bool(torch.isfinite(f).all()))
json.dump({"timm": name, "res": 378, "registers": bool(has_reg)}, open(DST.replace(".pth", ".json"), "w"))
print("M5 ready:", name)
