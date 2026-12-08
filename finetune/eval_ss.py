"""Evaluate speaker-separation systems on the fixed Libri2Mix-style test set.
   python -m finetune.eval_ss --system pretrained|convtasnet|adapter:<path> [--n 300]"""
import os, sys, json, time, argparse
import numpy as np, torch, scipy.signal
from . import data, metrics as M
from .common import SR, WORK
from .baselines import _rs


def rms(x): return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12))


def get_system(name, device="cuda"):
    if name == "convtasnet":
        from .baselines import V1Separator
        s = V1Separator(device); return lambda x: s(x)
    if name == "pretrained":
        from .variants import build_ss_variant
        m = build_ss_variant(0, refiner=False, mc=False, pretrained=True, device=device).eval()
    elif name.startswith("adapter:"):
        from .variants import load_adapter
        m, cfg = load_adapter(name.split(":", 1)[1], "ss", device)
    else:
        raise ValueError(name)

    @torch.no_grad()
    def run(x):
        e = m(torch.from_numpy(x)[None].to(device))[0].float().cpu().numpy()
        return [e[0], e[1]]
    return run


def evaluate(system, n=300, device="cuda", tag=None, out_dir=None):
    run = get_system(system, device)
    items = list(data.load_ss_test())[:n]
    rows, ests_all = [], []
    t0 = time.time()
    for mix, refs in items:
        est = run(mix)
        est = [e / (rms(e) + 1e-8) * rms(mix) for e in est]                 # ClearerVoice-style level restore
        perm = M.pit_assign(est, refs)
        ests_all.append([est[i] for i in range(2)])
        rows.append({"perm": perm, "mix": mix, "refs": refs, "est": est})
    el = time.time() - t0
    tot_s = sum(len(r["mix"]) for r in rows) / SR
    # metrics
    ref_list, est_list, mix_list = [], [], []
    for r in rows:
        for i, j in enumerate(r["perm"]):
            ref_list.append(r["refs"][j]); est_list.append(r["est"][i]); mix_list.append(r["mix"])
    sisdr_est = np.array([M.si_sdr(e, r) for e, r in zip(est_list, ref_list)])
    sisdr_mix = np.array([M.si_sdr(m, r) for m, r in zip(mix_list, ref_list)])
    pw = np.array(M.pesq_many(ref_list, est_list, 16000, "wb")); pw_mix = np.array(M.pesq_many(ref_list, mix_list, 16000, "wb"))
    r8 = [_rs(x, 16000, 8000) for x in ref_list]
    pn = np.array(M.pesq_many(r8, [_rs(x, 16000, 8000) for x in est_list], 8000, "nb"))
    pn_mix = np.array(M.pesq_many(r8, [_rs(x, 16000, 8000) for x in mix_list], 8000, "nb"))
    st = np.array(M.stoi_many(ref_list, est_list, 16000)); st_mix = np.array(M.stoi_many(ref_list, mix_list, 16000))
    f = lambda a: [float(np.nanmean(a)), float(np.nanstd(a))]
    res = {"system": system, "n_mixtures": len(items), "n_sources": len(ref_list),
           "SI-SDR (dB)": f(sisdr_est), "SI-SDRi (dB)": f(sisdr_est - sisdr_mix),
           "PESQ-WB 16k": f(pw), "PESQ-WB mixture": f(pw_mix), "PESQ-NB 8k": f(pn), "PESQ-NB mixture": f(pn_mix),
           "STOI": f(st), "STOI mixture": f(st_mix), "RTF (GPU)": el / tot_s,
           "pct_sources_SI-SDRi>10dB": float(100 * np.mean(sisdr_est - sisdr_mix > 10))}
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "finetune", "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = tag or system.replace(":", "_").replace("/", "_")[-60:]
    json.dump(res, open(os.path.join(out_dir, f"ss_{tag}.json"), "w"), indent=2)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--system", required=True); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    evaluate(a.system, a.n, tag=a.tag)
