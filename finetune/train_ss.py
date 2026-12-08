"""LoRA fine-tuning of MossFormer2_SS_16K for 2-speaker separation on Libri2Mix-style mixtures (12 GB GPU).
   python -m finetune.train_ss --name ss_lora_r16 --rank 16 --steps 4000 [--refiner 1] [--mc 1]"""
import os, sys, time, json, math, argparse, random, itertools
import numpy as np, torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from . import data, lora as L, metrics as M
from .common import WORK, SR
from .variants import build_ss_variant, save_adapter

CK = os.path.join(WORK, "ckpt")


def enable_ckpt(model):
    n = 0
    for _, m in model.named_modules():
        if type(m).__name__ in ("FLASH_ShareA_FFConvM", "Gated_FSMN_Block", "Gated_FSMN_Block_Dilated"):
            orig = m.forward
            m.forward = (lambda o: (lambda *a, **k: checkpoint(o, *a, use_reentrant=False, **k)))(orig); n += 1
    return n


def pit_si_sdr_loss(est, ref):
    """est, ref (B,2,T) -> -(mean best-permutation SI-SDR)"""
    e = est.float(); s01 = M.si_sdr_t(e[:, 0], ref[:, 0]) + M.si_sdr_t(e[:, 1], ref[:, 1])
    s10 = M.si_sdr_t(e[:, 0], ref[:, 1]) + M.si_sdr_t(e[:, 1], ref[:, 0])
    best = torch.maximum(s01, s10) / 2
    return -best.mean()


@torch.no_grad()
def validate(model, device, n=32):
    model.eval(); gains = []
    for k, (mix, refs) in enumerate(data.load_ss_val()):
        if k >= n: break
        e = model(torch.from_numpy(mix)[None].to(device))[0].float().cpu().numpy()
        est = [e[0], e[1]]; perm = M.pit_assign(est, refs)
        s = np.mean([M.si_sdr(est[i], refs[j]) for i, j in enumerate(perm)]); b = np.mean([M.si_sdr(mix, r) for r in refs])
        gains.append((s, s - b))
    model.train()
    return float(np.mean([g[0] for g in gains])), float(np.mean([g[1] for g in gains]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--refiner", type=int, default=0); ap.add_argument("--mc", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=2); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=4.0); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lr_ref", type=float, default=1e-3)
    ap.add_argument("--val_every", type=int, default=250); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", type=int, default=0); ap.add_argument("--ckpt", type=int, default=1)
    ap.add_argument("--init_adapter", default=None, help="continue from a saved adapter (LoRA/refiner weights)")
    ap.add_argument("--start_step", type=int, default=0, help="schedule position when resuming")
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"; os.makedirs(CK, exist_ok=True); data.build_ss_val()
    model = build_ss_variant(a.rank, a.alpha, bool(a.refiner), bool(a.mc), True, dev).train()
    if a.init_adapter:
        L.load_trainable_state_dict(model, torch.load(a.init_adapter, map_location="cpu", weights_only=False)["state"])
        print("resumed adapter from", a.init_adapter)
    if a.ckpt: print("activation checkpointing on", enable_ckpt(model), "blocks")
    tot, tr = L.count_params(model); print(f"params total {tot/1e6:.2f}M trainable {tr/1e6:.2f}M ({100*tr/tot:.1f}%) lora layers {model.n_lora_layers}")
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("refiner")], "lr": a.lr}]
    if a.refiner: groups.append({"params": list(model.refiner.parameters()), "lr": a.lr_ref})
    opt = torch.optim.AdamW(groups, weight_decay=0.01); base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=bool(a.amp))
    ds = data.SSTrain(seconds=a.seconds, length=(a.steps - a.start_step) * a.bs * a.accum, seed=a.seed + a.start_step)
    dl = DataLoader(ds, batch_size=a.bs, num_workers=a.workers, drop_last=True, persistent_workers=True, prefetch_factor=4)
    log = open(os.path.join(CK, f"{a.name}.log"), "a"); t0 = time.time(); best = -1e9; hist = []
    def P(*s):
        m = " ".join(str(x) for x in s); print(m, flush=True); log.write(m + "\n"); log.flush()
    P(json.dumps(vars(a)))
    s0, g0 = validate(model, dev); P(f"step 0 | val SI-SDR {s0:.2f} SI-SDRi {g0:.2f} (== pretrained model)")
    step = a.start_step; run = 0.0
    for it, (mix, refs) in enumerate(dl, 1):
        mix, refs = mix.to(dev), refs.to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(a.amp)):
            est = model(mix)
        loss = pit_si_sdr_loss(est, refs)
        if not torch.isfinite(loss): P("non-finite loss, skipping"); opt.zero_grad(set_to_none=True); continue
        scaler.scale(loss / a.accum).backward(); run += loss.item() / a.accum
        if it % a.accum == 0:
            step += 1
            warm = min(1.0, step / 100); cosine = 0.5 * (1 + math.cos(math.pi * step / a.steps))
            for g, b in zip(opt.param_groups, base_lrs): g["lr"] = b * warm * (0.05 + 0.95 * cosine)
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 5.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if step % 25 == 0:
                P(f"step {step}/{a.steps} train -SI-SDR {run/25:.3f} | {time.time()-t0:.0f}s | mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB"); run = 0.0
            if step % a.val_every == 0 or step == a.steps:
                s, g = validate(model, dev); hist.append((step, s, g)); P(f"== step {step} | val SI-SDR {s:.2f} SI-SDRi {g:.2f}")
                cfg = {"rank": a.rank, "alpha": a.alpha, "refiner": bool(a.refiner), "mc": bool(a.mc), "steps": step, "val_sisdr": s}
                save_adapter(model, os.path.join(CK, f"{a.name}_last.pt"), cfg)
                if s > best: best = s; save_adapter(model, os.path.join(CK, f"{a.name}_best.pt"), cfg)
            if step >= a.steps: break
    P("done", json.dumps(hist))


if __name__ == "__main__":
    main()
