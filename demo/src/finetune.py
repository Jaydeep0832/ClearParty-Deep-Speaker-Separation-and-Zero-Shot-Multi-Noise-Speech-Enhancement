"""
In-sample LoRA fine-tuning on the 5 demo files of each task (CPU-feasible).

    python src/finetune.py --task se            # speech enhancement  (MossFormerGAN_SE_16K)
    python src/finetune.py --task ss            # speech separation   (MossFormer2_SS_16K)

Honesty protocol
  * Only the FIRST 70 % of every file is used for training. The last 30 % of every file is never seen and is
    reported separately in the results ("held-out tail"), so the report shows both in-sample and unseen numbers.
  * Backbone weights stay frozen; only LoRA adapters (rank r) on Linear / 1x1-Conv layers are trained, which
    limits how far the model can drift (guards against catastrophic forgetting / over-fitting).
  * Settings and the loss curve are written next to the adapter (models/finetuned/*_training_log.json).
"""
import os, sys, json, time, math, random, argparse
import numpy as np
import torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, MODELS, SR, read_wav, load_meta, banner, set_threads
import models, lora, enhance

TRAIN_FRACTION = 0.70


def pit_si_sdr(est, ref):
    def s(e, r):
        e = e - e.mean(-1, keepdim=True); r = r - r.mean(-1, keepdim=True)
        p = (e * r).sum(-1, keepdim=True) * r / (r.pow(2).sum(-1, keepdim=True) + 1e-8)
        return 10 * torch.log10(p.pow(2).sum(-1) / ((e - p).pow(2).sum(-1) + 1e-8) + 1e-8)
    a = s(est[:, 0], ref[:, 0]) + s(est[:, 1], ref[:, 1]); b = s(est[:, 0], ref[:, 1]) + s(est[:, 1], ref[:, 0])
    return -(torch.maximum(a, b) / 2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["se", "ss"], required=True)
    ap.add_argument("--steps", type=int, default=None); ap.add_argument("--rank", type=int, default=8); ap.add_argument("--alpha", type=float, default=16)
    ap.add_argument("--lr", type=float, default=None); ap.add_argument("--seconds", type=float, default=4.0); ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", type=int, default=1, help="activation checkpointing (saves memory, ~30%% slower)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    threads = set_threads(); dev = a.device
    meta = load_meta(); n = int(a.seconds * SR)
    os.makedirs(os.path.join(MODELS, "finetuned"), exist_ok=True)

    if a.task == "se":
        steps, lr, bs = a.steps or 150, a.lr or 2e-4, a.bs or 4
        banner(f"Fine-tuning MossFormerGAN_SE_16K with LoRA on 5 enhancement files ({dev}, {threads} threads)")
        files = []
        for e in meta["enhancement"]:
            nz = read_wav(os.path.join(DATA, "enhancement", e["file"]))
            cl = read_wav(os.path.join(DATA, "enhancement", "reference", e["file"].replace(".wav", "_clean.wav")))
            L = int(len(nz) * TRAIN_FRACTION)
            nf = float(np.sqrt(len(nz) / (np.sum(nz.astype(np.float64) ** 2) + 1e-8)))     # file-level norm, as at inference
            files.append((nz[:L], cl[:L], nf))
        model, _ = models.build_se("pretrained", for_training=True)
    else:
        steps, lr, bs = a.steps or 60, a.lr or 1e-4, a.bs or 1
        banner(f"Fine-tuning MossFormer2_SS_16K with LoRA on 5 two-speaker files ({dev}, {threads} threads)")
        files = []
        for e in meta["separation"]:
            base = e["file"].replace("_mixture.wav", "")
            mx = read_wav(os.path.join(DATA, "separation", e["file"]))
            r1 = read_wav(os.path.join(DATA, "separation", "reference", base + "_speaker1.wav"))
            r2 = read_wav(os.path.join(DATA, "separation", "reference", base + "_speaker2.wav"))
            L = int(len(mx) * TRAIN_FRACTION); files.append((mx[:L], np.stack([r1[:L], r2[:L]]), None))
        model, _ = models.build_ss("pretrained", for_training=True)

    n_lora = lora.inject(model, a.rank, a.alpha); model.to(dev).train()
    if a.ckpt:
        from torch.utils.checkpoint import checkpoint
        for _, mod in model.named_modules():
            if type(mod).__name__ in ("FLASH_ShareA_FFConvM", "Gated_FSMN_Block_Dilated", "SyncANetBlock"):
                mod.forward = (lambda o: (lambda *x, **k: checkpoint(o, *x, use_reentrant=False, **k)))(mod.forward)
    params = [p for p in model.parameters() if p.requires_grad]
    tot = sum(p.numel() for p in model.parameters())
    print(f"  LoRA layers: {n_lora} | trainable {sum(p.numel() for p in params)/1e6:.2f} M of {tot/1e6:.2f} M parameters")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    hist, t0 = [], time.time()
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, step / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        xs, ys, nfs = [], [], []
        for _ in range(bs):
            x, y, nf = random.choice(files); s = random.randint(0, len(x) - n)
            xs.append(x[s:s + n]); ys.append(y[..., s:s + n]); nfs.append(nf)
        x = torch.from_numpy(np.stack(xs)).to(dev); y = torch.from_numpy(np.stack(ys)).to(dev)
        if a.task == "se":
            nf = torch.tensor(nfs, dtype=torch.float32, device=dev)[:, None]
            r, i = enhance.forward_spec(model, x, nf); cr, ci = enhance.compressed_target(y, nf)
            mag = torch.sqrt(r ** 2 + i ** 2 + 1e-9); cmag = torch.sqrt(cr ** 2 + ci ** 2 + 1e-9)
            wav = enhance.uncompress(r, i, n)
            loss = 0.1 * (F.mse_loss(r, cr) + F.mse_loss(i, ci)) + 0.9 * F.mse_loss(mag, cmag) + 0.2 * (wav - y * nf).abs().mean()
        else:
            est = torch.stack(model(x), 1)
            loss = pit_si_sdr(est, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        hist.append(round(loss.item(), 5))
        if step % 5 == 0 or step == 1:
            el = time.time() - t0
            print(f"  step {step:4d}/{steps}  loss {loss.item():+.4f}  ({el:.0f} s elapsed, ~{el/step*(steps-step):.0f} s left)", flush=True)
    model.eval()
    name = "se" if a.task == "se" else "ss"
    settings = {"task": a.task, "backbone": "MossFormerGAN_SE_16K" if a.task == "se" else "MossFormer2_SS_16K",
                "method": "LoRA on all Linear and 1x1-Conv1d layers, backbone frozen", "rank": a.rank, "alpha": a.alpha,
                "lora_layers": n_lora, "trainable_params": int(sum(p.numel() for p in params)), "total_params": int(tot),
                "optimizer": "AdamW", "lr": lr, "schedule": "10-step warm-up + cosine", "steps": steps, "batch_size": bs,
                "chunk_seconds": a.seconds, "grad_clip": 5.0, "seed": a.seed, "device": dev, "threads": threads,
                "loss": "0.1*L_RI + 0.9*L_mag (compressed spectra) + 0.2*L1 time" if a.task == "se" else "negative PIT SI-SDR",
                "training_data": f"first {int(TRAIN_FRACTION*100)} % of each of the 5 demo files (in-sample); last 30 % held out",
                "wall_time_s": round(time.time() - t0, 1)}
    torch.save({"rank": a.rank, "alpha": a.alpha, "adapter": lora.adapter_state(model), "settings": settings},
               os.path.join(MODELS, "finetuned", f"{name}_lora_adapter.pt"))
    json.dump({"settings": settings, "loss_curve": hist}, open(os.path.join(MODELS, "finetuned", f"{name}_training_log.json"), "w"), indent=2)
    print(f"  saved models/finetuned/{name}_lora_adapter.pt  ({settings['wall_time_s']} s)")


if __name__ == "__main__":
    main()
