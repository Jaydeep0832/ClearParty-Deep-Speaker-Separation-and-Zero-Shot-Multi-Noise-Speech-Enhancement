"""LoRA fine-tuning of MossFormerGAN_SE_16K for multi-noise speech enhancement (12 GB GPU).
   python -m finetune.train_se --name se_lora_r16 --rank 16 --steps 6000 [--refiner 1] [--gan 1]"""
import os, sys, time, json, math, argparse, random
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from . import data, lora as L, metrics as M
from .common import WORK, SR, se_istft, se_targets, _stub_clearvoice
from .variants import build_se_variant, save_adapter

CK = os.path.join(WORK, "ckpt")


def load_disc(device):
    _stub_clearvoice()
    from clearvoice.models.mossformer_gan_se.discriminator import Discriminator
    D = Discriminator(ndf=16).to(device)
    p = os.path.join(WORK, "models/MossFormerGAN_SE_16K/last_best_checkpoint.disc.pt")
    if os.path.exists(p):
        D.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["discriminator"], strict=False)
        print("[D] pretrained discriminator loaded")
    return D


@torch.no_grad()
def validate(model, device, n=40):
    model.eval(); ref, est = [], []
    for k, (nz, cl, _) in enumerate(data.load_se_val()):
        if k >= n: break
        e = model(torch.from_numpy(nz)[None].to(device))[0].float().cpu().numpy()
        ref.append(cl); est.append(e[: len(cl)])
    model.train()
    p = np.nanmean(M.pesq_many(ref, est, 16000, "wb")); s = np.mean([M.si_sdr(e, r) for e, r in zip(est, ref)])
    return float(p), float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--refiner", type=int, default=0); ap.add_argument("--gan", type=int, default=1)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=2); ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lr_ref", type=float, default=1e-3); ap.add_argument("--lr_d", type=float, default=1e-4)
    ap.add_argument("--val_every", type=int, default=250); ap.add_argument("--ckpt", type=int, default=1); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"; os.makedirs(CK, exist_ok=True)
    data.build_se_val()
    model = build_se_variant(a.rank, a.alpha, bool(a.refiner), True, dev).train()
    if a.ckpt:                                   # activation checkpointing: SyncANet blocks are memory-heavy in training
        from torch.utils.checkpoint import checkpoint
        for _, mod in model.named_modules():
            if type(mod).__name__ == "SyncANetBlock":
                mod.forward = (lambda o: (lambda *x, **k: checkpoint(o, *x, use_reentrant=False, **k)))(mod.forward)
    tot, tr = L.count_params(model); print(f"params total {tot/1e6:.2f}M trainable {tr/1e6:.2f}M ({100*tr/tot:.1f}%)  lora layers {model.n_lora_layers}")
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("refiner")], "lr": a.lr}]
    if a.refiner: groups.append({"params": list(model.refiner.parameters()), "lr": a.lr_ref})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    base_lrs = [g["lr"] for g in opt.param_groups]
    D = optD = None
    if a.gan:
        D = load_disc(dev).train(); optD = torch.optim.AdamW(D.parameters(), lr=a.lr_d)
    ds = data.SETrain(seconds=a.seconds, length=a.steps * a.bs, seed=a.seed)
    dl = DataLoader(ds, batch_size=a.bs, num_workers=a.workers, drop_last=True, persistent_workers=True, prefetch_factor=4)
    log = open(os.path.join(CK, f"{a.name}.log"), "a"); t0 = time.time(); best = -1; hist = []
    def P(*s):
        m = " ".join(str(x) for x in s); print(m, flush=True); log.write(m + "\n"); log.flush()
    P(json.dumps(vars(a)))
    p0, s0 = validate(model, dev); P(f"step 0 | val PESQ-WB {p0:.3f} SI-SDR {s0:.2f} (== pretrained model)")
    for step, (noisy, clean) in enumerate(dl, 1):
        warm = min(1.0, step / 200); cosine = 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g, b in zip(opt.param_groups, base_lrs): g["lr"] = b * warm * (0.05 + 0.95 * cosine)
        noisy, clean = noisy.to(dev), clean.to(dev)
        r, i, nf = model.spec(noisy)
        cr, ci = se_targets(clean, nf)
        mag = torch.sqrt(r ** 2 + i ** 2 + 1e-9); cmag = torch.sqrt(cr ** 2 + ci ** 2 + 1e-9)
        wav = se_istft(r, i, noisy.shape[-1]); tgt = clean * nf
        loss_mag = F.mse_loss(mag, cmag); loss_ri = F.mse_loss(r, cr) + F.mse_loss(i, ci); loss_t = (wav - tgt).abs().mean()
        loss = 0.1 * loss_ri + 0.9 * loss_mag + 0.2 * loss_t
        if a.gan:
            adv = F.mse_loss(D(cmag[:, None], mag[:, None]).flatten(), torch.ones(noisy.shape[0], device=dev))
            loss = loss + 0.05 * adv
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 5.0); opt.step()
        if a.gan:                                                         # metric-discriminator update (MetricGAN-style, PESQ labels)
            est = (wav.detach() / nf).cpu().numpy(); ref = clean.cpu().numpy()
            ps = np.array(M.pesq_many(list(ref), list(est), 16000, "wb"))
            if not np.isnan(ps).any():
                lab = torch.tensor(np.clip((ps - 1.0) / 3.5, 0, 1), dtype=torch.float32, device=dev)
                ones = torch.ones_like(lab)
                dl_ = F.mse_loss(D(cmag[:, None], cmag[:, None]).flatten(), ones) + F.mse_loss(D(cmag[:, None], mag.detach()[:, None]).flatten(), lab)
                optD.zero_grad(set_to_none=True); dl_.backward(); torch.nn.utils.clip_grad_norm_(D.parameters(), 5.0); optD.step()
        if step % 50 == 0:
            P(f"step {step}/{a.steps} loss {loss.item():.4f} mag {loss_mag.item():.4f} ri {loss_ri.item():.4f} t {loss_t.item():.4f} | {time.time()-t0:.0f}s")
        if step % a.val_every == 0 or step == a.steps:
            p, s = validate(model, dev); hist.append((step, p, s)); P(f"== step {step} | val PESQ-WB {p:.3f} SI-SDR {s:.2f}")
            cfg = {"rank": a.rank, "alpha": a.alpha, "refiner": bool(a.refiner), "mc": False, "steps": step, "val_pesq": p, "val_sisdr": s}
            save_adapter(model, os.path.join(CK, f"{a.name}_last.pt"), cfg)
            if p > best: best = p; save_adapter(model, os.path.join(CK, f"{a.name}_best.pt"), cfg)
        if step >= a.steps: break
    P("done", json.dumps(hist))


if __name__ == "__main__":
    main()
