"""
Downloads the pretrained weights that are too large for GitHub (>100 MB) into models/pretrained/.
(The ZIP release already contains them; this is only needed for a git checkout.)
    python download_models.py
"""
import os, sys, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(ROOT, "models", "pretrained")
HF = "https://huggingface.co"
FILES = [
    ("alibabasglab/MossFormerGAN_SE_16K", "last_best_checkpoint.pt", "_raw_MossFormerGAN_SE_16K.pt"),
    ("alibabasglab/MossFormer2_SS_16K", "last_best_checkpoint.pt", "_raw_MossFormer2_SS_16K.pt"),
] + [("Systran/faster-whisper-small.en", f, os.path.join("faster-whisper-small.en", f))
     for f in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")]


def fetch(repo, name, dst):
    path = os.path.join(P, dst)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f"{HF}/{repo}/resolve/main/{name}"
    print(f"  downloading {url}", flush=True)
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)
    return path


def main():
    done = all(os.path.exists(os.path.join(P, f)) for f in ("MossFormerGAN_SE_16K.pt", "MossFormer2_SS_16K.pt",
                                                             os.path.join("faster-whisper-small.en", "model.bin")))
    if done:
        print("  pretrained models already present"); return
    import torch
    for repo, name, dst in FILES:
        fetch(repo, name, dst)
    for raw, out in (("_raw_MossFormerGAN_SE_16K.pt", "MossFormerGAN_SE_16K.pt"), ("_raw_MossFormer2_SS_16K.pt", "MossFormer2_SS_16K.pt")):
        rp = os.path.join(P, raw)
        if os.path.exists(rp):                         # keep weights only (drop optimizer state)
            ck = torch.load(rp, map_location="cpu", weights_only=False)
            torch.save({k.replace("module.", ""): v.float() for k, v in ck["model"].items()}, os.path.join(P, out))
            os.remove(rp)
    print("  models ready in", P)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("[ERROR] model download failed:", e); sys.exit(1)
