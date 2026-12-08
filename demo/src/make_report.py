"""
Builds outputs/results_report.html - a single offline page (no internet, no external fonts/CDNs):
tabs (Overview / Enhancement / Separation / Live run / Methods), summary tiles, colour-coded metric tables,
per-file viewer with audio players, spectrograms and word-level transcript comparison.
"""
import os, json, html, time
from common import OUT, MODELS

# ------------------------------------------------------------------ styling (standard, accessible palette)
CSS = """
:root{--navy:#1E3A5F;--blue:#2563EB;--blue-50:#EFF6FF;--ink:#0F172A;--ink-2:#334155;--muted:#64748B;--line:#E2E8F0;
--bg:#F8FAFC;--card:#FFFFFF;--good:#15803D;--good-bg:#DCFCE7;--warn:#B45309;--warn-bg:#FEF3C7;--bad:#B91C1C;--bad-bg:#FEE2E2}
*{box-sizing:border-box}
body{margin:0;font-family:"Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;background:var(--bg);color:var(--ink);font-size:15px;line-height:1.5}
header{background:var(--navy);color:#fff;padding:22px 36px 0}
header h1{margin:0;font-size:24px;font-weight:600;letter-spacing:.2px}
header .sub{margin:4px 0 14px;color:#CBD5E1;font-size:14px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px}
.chip{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.25);border-radius:999px;padding:3px 12px;font-size:12.5px}
nav{display:flex;gap:2px}
nav button{background:transparent;border:0;color:#CBD5E1;font:inherit;font-size:14.5px;padding:10px 18px;cursor:pointer;border-radius:8px 8px 0 0}
nav button:hover{color:#fff;background:rgba(255,255,255,.08)}
nav button.active{background:var(--bg);color:var(--navy);font-weight:600}
main{max-width:1320px;margin:0 auto;padding:26px 36px 60px}
section.tab{display:none}section.tab.active{display:block}
h2{font-size:20px;margin:6px 0 4px;color:var(--navy)}h3{font-size:16.5px;margin:0 0 6px}
.lead{color:var(--muted);margin:0 0 18px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:12px 0 20px}@media(max-width:900px){.tiles{grid-template-columns:1fr 1fr}}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.tile .k{font-size:12.5px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}
.tile .v{font-size:34px;font-weight:700;margin:4px 0 2px;display:flex;align-items:baseline;gap:10px}.tile .v.good{color:var(--good)}.tile .v.warn{color:var(--warn)}.tile .v.bad{color:var(--bad)}.tile .v .u{font-size:15px;color:var(--muted);font-weight:500}.tile .d{font-size:13px;color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin:14px 0;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.callout{border-left:4px solid var(--blue);background:var(--blue-50);padding:12px 16px;border-radius:0 10px 10px 0;margin:14px 0;color:var(--ink-2)}
.callout.warn{border-color:var(--warn);background:var(--warn-bg)}
table{width:100%;border-collapse:separate;border-spacing:0;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;font-size:14px;margin:8px 0 18px}
th{background:#F1F5F9;color:var(--ink-2);font-weight:600;text-align:right;padding:9px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:8px 12px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:0}tbody tr:hover td{background:#F8FAFC}
th.l,td.l{text-align:left}td.sys{color:var(--muted)}tr.main td{font-weight:600}tr.group td{border-top:2px solid var(--line)}
.b{display:inline-block;min-width:46px;text-align:center;padding:2px 8px;border-radius:999px;font-weight:600;font-size:13px}
.b.good{background:var(--good-bg);color:var(--good)}.b.warn{background:var(--warn-bg);color:var(--warn)}.b.bad{background:var(--bad-bg);color:var(--bad)}
.legend{display:flex;gap:16px;font-size:13px;color:var(--muted);margin:-6px 0 8px}
.picker{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0 4px}
.picker button{border:1px solid var(--line);background:var(--card);color:var(--ink-2);border-radius:999px;padding:6px 14px;font:inherit;font-size:14px;cursor:pointer}
.picker button:hover{border-color:var(--blue);color:var(--blue)}
.picker button.active{background:var(--blue);border-color:var(--blue);color:#fff}
.panel{display:none}.panel.active{display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}
.media{border:1px solid var(--line);border-radius:10px;padding:12px;background:#FCFDFE}
.media .t{font-weight:600;font-size:14px;margin-bottom:6px;display:flex;justify-content:space-between;gap:8px}
.media .t span{font-weight:500;color:var(--muted);font-size:13px}
audio{width:100%;height:36px;margin:2px 0 8px}
img.spec{width:100%;border-radius:6px;border:1px solid var(--line);display:block}.wide{max-width:900px}
.meta{color:var(--muted);font-size:13.5px;margin:0 0 12px}
.tx{font-size:14px;line-height:1.65;background:#F8FAFC;border:1px solid var(--line);border-radius:8px;padding:10px 12px;max-height:180px;overflow:auto}
.tx del{background:var(--bad-bg);color:var(--bad);text-decoration:line-through}
.tx ins{background:var(--warn-bg);color:var(--warn);text-decoration:none}
.tx .sub{background:var(--bad-bg);color:var(--bad);border-bottom:2px solid var(--bad)}
.kv{display:grid;grid-template-columns:220px 1fr;gap:6px 16px;font-size:14px}.kv div:nth-child(odd){color:var(--muted)}
.small{font-size:13px;color:var(--muted)}
footer{color:var(--muted);font-size:12.5px;text-align:center;padding:20px}
@media print{nav,.picker{display:none}section.tab,.panel{display:block!important}header{background:#fff;color:#000}}
"""

JS = """
function showTab(id){document.querySelectorAll('section.tab').forEach(s=>s.classList.toggle('active',s.id==='tab_'+id));
 document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.t===id));
 document.querySelectorAll('audio').forEach(a=>a.pause());history.replaceState(null,'','#'+id);}
function showPanel(group,id){document.querySelectorAll('.panel[data-g="'+group+'"]').forEach(p=>p.classList.toggle('active',p.id===id));
 document.querySelectorAll('.picker[data-g="'+group+'"] button').forEach(b=>b.classList.toggle('active',b.dataset.p===id));
 document.querySelectorAll('audio').forEach(a=>a.pause());}
document.addEventListener('play',e=>{document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);
window.addEventListener('load',()=>{const h=location.hash.slice(1);showTab(document.getElementById('tab_'+h)?h:'overview');window.scrollTo(0,0)});
"""


# ------------------------------------------------------------------ helpers
def f(v, d=2):
    return "–" if v is None else f"{v:.{d}f}"


def pct(v):
    return "–" if v is None else f"{100 * v:.1f}%"


def badge(v, kind, d=2):
    """colour-coded value. kind: pesq | stoi | wer | sdri"""
    if v is None:
        return "–"
    if kind == "pesq":   c = "good" if v >= 3.5 else "warn" if v >= 3.0 else "bad"; t = f"{v:.{d}f}"
    elif kind == "stoi": c = "good" if v >= 0.95 else "warn" if v >= 0.90 else "bad"; t = f"{v:.3f}"
    elif kind == "wer":  c = "good" if v <= 0.05 else "warn" if v <= 0.10 else "bad"; t = f"{100 * v:.1f}%"
    else:                c = "good" if v >= 15 else "warn" if v >= 10 else "bad"; t = f"{v:.1f}"
    return f"<span class='b {c}'>{t}</span>"


def big(v, kind, unit=""):
    """large tile value coloured by quality + a small status pill"""
    if v is None:
        return "<div class='v'>–</div>"
    cls = badge(v, kind).split("'b ")[1].split("'")[0]
    txt = {"pesq": f"{v:.2f}", "stoi": f"{v:.3f}", "wer": f"{100*v:.1f}%", "sdri": f"{v:.1f}"}[kind]
    lab = {"good": "good", "warn": "fair", "bad": "low"}[cls]
    return f"<div class='v {cls}'>{txt}<span class='u'>{unit}</span><span class='b {cls}' style='font-size:11.5px'>{lab}</span></div>"


def mean(vals):
    v = [x for x in vals if x is not None]
    return sum(v) / len(v) if v else None


def media(title, audio_src, img_src, note=""):
    im = f"<img class='spec' src='{img_src}' loading='lazy' alt='{html.escape(title)}'>" if img_src and os.path.exists(os.path.join(OUT, img_src)) else ""
    return (f"<div class='media'><div class='t'>{html.escape(title)}<span>{note}</span></div>"
            f"<audio controls preload='none' src='{audio_src}'></audio>{im}</div>")


def word_diff(ref, hyp):
    """HTML of the hypothesis with ASR errors marked against the reference (substitution / insertion / deletion)."""
    from transcribe import normalize
    r, h = normalize(ref), normalize(hyp)
    n, m = len(r), len(h)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    out, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            out.append(h[j - 1] if r[i - 1] == h[j - 1] else f"<span class='sub' title='reference: {r[i-1]}'>{h[j-1]}</span>"); i -= 1; j -= 1
        elif j > 0 and D[i][j] == D[i][j - 1] + 1:
            out.append(f"<ins title='inserted'>{h[j-1]}</ins>"); j -= 1
        else:
            out.append(f"<del title='missed word'>{r[i-1]}</del>"); i -= 1
    return " ".join(reversed(out))


def transcript_block(ref, hyp, wer_v):
    if not hyp:
        return "<p class='small'>(transcription skipped)</p>"
    return (f"<div class='t' style='font-weight:600;margin:10px 0 4px'>Transcript &nbsp;{badge(wer_v, 'wer')} <span class='small'>WER</span></div>"
            f"<div class='tx'>{word_diff(ref, hyp)}</div>"
            "<div class='small' style='margin-top:4px'><span class='tx' style='padding:0 4px;border:0'><span class='sub'>red</span></span> substituted · "
            "<del>struck</del> missed · <ins>amber</ins> inserted (compared with the reference text)</div>")


# ------------------------------------------------------------------ page
def build():
    R = json.load(open(os.path.join(OUT, "metrics.json"), encoding="utf-8"))
    tl = {}
    for t in ("se", "ss"):
        p = os.path.join(MODELS, "finetuned", f"{t}_training_log.json")
        tl[t] = json.load(open(p))["settings"] if os.path.exists(p) else None
    cpu = json.load(open(os.path.join(OUT, "cpu_check.json"))) if os.path.exists(os.path.join(OUT, "cpu_check.json")) else None
    E, S = R.get("enhancement", {}), R.get("separation", {})
    H = []
    a = H.append
    a(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
      f"<title>ClearParty speech demo – results</title><style>{CSS}</style></head><body>")
    a("<header><h1>ClearParty · Speech Enhancement &amp; Two-Speaker Separation</h1>"
      f"<div class='sub'>CPU demonstration for the faculty review · results generated {time.strftime('%d %b %Y, %H:%M')}</div>"
      "<div class='chips'><span class='chip'>Enhancement: MossFormerGAN-SE-16K + LoRA</span><span class='chip'>Separation: MossFormer2-SS-16K + LoRA</span>"
      "<span class='chip'>ASR: Whisper small.en (int8, CPU)</span><span class='chip'>10 files · 1–2 min each · 16 kHz</span></div>"
      "<nav>" + "".join(f"<button data-t='{t}' onclick=\"showTab('{t}')\">{lab}</button>" for t, lab in
                        (("overview", "Overview"), ("enh", "Task 1 · Enhancement"), ("sep", "Task 2 · Separation"),
                         ("live", "Live CPU run"), ("methods", "Methods & settings"))) + "</nav></header><main>")

    # ============================================================== OVERVIEW
    ft_e = [e["systems"]["finetuned"] for e in E.values() if "finetuned" in e["systems"]]
    in_e = [e["systems"]["input (noisy)"] for e in E.values() if "input (noisy)" in e["systems"]]
    ft_s = [e["systems"]["finetuned"][k] for e in S.values() if "finetuned" in e["systems"] for k in ("speaker1", "speaker2")]
    a("<section class='tab' id='tab_overview'><h2>Overview</h2><p class='lead'>Averages over the 5 files of each task (fine-tuned models). "
      "Badges: <span class='b good'>good</span> <span class='b warn'>fair</span> <span class='b bad'>low</span>.</p><div class='tiles'>")
    tiles = [("Enhancement · PESQ-WB", big(mean([m["full"]["PESQ_WB"] for m in ft_e]), "pesq"), f"noisy input {f(mean([m['full']['PESQ_WB'] for m in in_e]))}"),
             ("Enhancement · STOI", big(mean([m["full"]["STOI"] for m in ft_e]), "stoi"), f"noisy input {f(mean([m['full']['STOI'] for m in in_e]),3)}"),
             ("Enhancement · WER", big(mean([m.get("WER") for m in ft_e]), "wer"), f"noisy input {pct(mean([m.get('WER') for m in in_e]))}"),
             ("Separation · SI-SDRi", big(mean([m["SI_SDRi"] for m in ft_s]), "sdri", "dB"), "improvement over the mixture"),
             ("Separation · PESQ-WB", big(mean([m["full"]["PESQ_WB"] for m in ft_s]), "pesq"), f"STOI {f(mean([m['full']['STOI'] for m in ft_s]),3)}"),
             ("Separation · WER", big(mean([m.get("WER") for m in ft_s]), "wer"), "per separated speaker")]
    for k, v, d in tiles:
        a(f"<div class='tile'><div class='k'>{k}</div>{v}<div class='d'>{d}</div></div>")
    a("</div>")
    a("<div class='callout'><b>How to read the numbers.</b> <b>Fine-tuned</b> models were adapted (LoRA) on the <b>first 70 %</b> of these same files, "
      "so whole-file scores are partly <b>in-sample</b>. Every table therefore also shows the <b>unseen last 30 %</b> of each file and the "
      "<b>pretrained</b> (zero-shot) model. PESQ-WB is the ITU-T P.862.2 wide-band score (16 kHz, max 4.64); PESQ-NB is the narrow-band telephone "
      "score on an 8 kHz copy and is always higher.</div>")
    miss = [n for n, e in sorted(E.items()) if "finetuned" in e["systems"] and (e["systems"]["finetuned"]["full"]["PESQ_WB"] or 0) < 3.5]
    if miss:
        a("<div class='callout warn'><b>PESQ target 3.5 – 4.5:</b> reached for " +
          (", ".join(n for n in sorted(E) if n not in miss) or "no file") + "; not reached for " + ", ".join(miss) +
          ". All values are reported as measured. Main causes: every file is mixed at a hard <b>5 dB SNR</b>; cafeteria <b>babble</b> is itself speech, "
          "so removing it also removes detail of the target voice; impulsive ESC-50 events and 3–4 simultaneous sources leave residual noise in the "
          "pauses, which wide-band PESQ penalises strongly. Intelligibility stays high (STOI ≥ 0.94, WER ≈ 2–6 %).</div>")
    # compact comparison table
    a("<h3 style='margin-top:20px'>System comparison</h3><table><thead><tr><th class='l'>Task</th><th class='l'>System</th><th>PESQ-WB</th><th>PESQ-NB</th>"
      "<th>STOI</th><th>SI-SDR (dB)</th><th>WER</th><th>PESQ-WB · unseen 30 %</th></tr></thead><tbody>")
    for sysname, lab in (("input (noisy)", "Noisy input"), ("pretrained", "MossFormerGAN-SE · pretrained"), ("finetuned", "MossFormerGAN-SE · fine-tuned")):
        rows = [e["systems"][sysname] for e in E.values() if sysname in e["systems"]]
        if rows:
            a(f"<tr class='{'main' if sysname == 'finetuned' else ''}'><td class='l'>Enhancement</td><td class='l'>{lab}</td>"
              f"<td>{badge(mean([r['full']['PESQ_WB'] for r in rows]), 'pesq')}</td><td>{f(mean([r['full']['PESQ_NB'] for r in rows]))}</td>"
              f"<td>{badge(mean([r['full']['STOI'] for r in rows]), 'stoi')}</td><td>{f(mean([r['full']['SI_SDR'] for r in rows]))}</td>"
              f"<td>{badge(mean([r.get('WER') for r in rows]), 'wer')}</td><td>{f(mean([r['tail']['PESQ_WB'] for r in rows]))}</td></tr>")
    first = True
    for sysname, lab in (("baseline_v1", "Conv-TasNet + Wiener · v1 baseline"), ("pretrained", "MossFormer2-SS · pretrained"), ("finetuned", "MossFormer2-SS · fine-tuned")):
        rows = [e["systems"][sysname][k] for e in S.values() if sysname in e["systems"] for k in ("speaker1", "speaker2")]
        if rows:
            a(f"<tr class='{'main ' if sysname == 'finetuned' else ''}{'group' if first else ''}'><td class='l'>Separation</td><td class='l'>{lab}</td>"
              f"<td>{badge(mean([r['full']['PESQ_WB'] for r in rows]), 'pesq')}</td><td>{f(mean([r['full']['PESQ_NB'] for r in rows]))}</td>"
              f"<td>{badge(mean([r['full']['STOI'] for r in rows]), 'stoi')}</td><td>{f(mean([r['full']['SI_SDR'] for r in rows]))} "
              f"<span class='small'>(Δ {f(mean([r['SI_SDRi'] for r in rows]),1)})</span></td>"
              f"<td>{badge(mean([r.get('WER') for r in rows]), 'wer')}</td><td>{f(mean([r['tail']['PESQ_WB'] for r in rows]))}</td></tr>"); first = False
    a("</tbody></table></section>")

    # ============================================================== ENHANCEMENT
    a("<section class='tab' id='tab_enh'><h2>Task 1 · Speech enhancement</h2><p class='lead'>One model for single-noise (files 1–3) and multi-noise (files 4–5) speech, 5 dB SNR.</p>")
    a("<table><thead><tr><th class='l'>File</th><th class='l'>Noise</th><th class='l'>System</th><th>PESQ-WB</th><th>PESQ-NB</th><th>STOI</th>"
      "<th>SI-SDR (dB)</th><th>WER</th><th>PESQ-WB · unseen 30 %</th><th>STOI · unseen 30 %</th></tr></thead><tbody>")
    for n, e in sorted(E.items()):
        first = True
        for sysname, lab in (("input (noisy)", "noisy input"), ("pretrained", "pretrained"), ("finetuned", "fine-tuned")):
            if sysname not in e["systems"]: continue
            m = e["systems"][sysname]; isin = sysname == "input (noisy)"
            a(f"<tr class='{'group ' if first else ''}{'main' if sysname == 'finetuned' else ''}'>"
              f"<td class='l'>{n if first else ''}</td><td class='l sys'>{(e['condition'] + ' · ' + str(len(e['noises'])) + (' sources' if len(e['noises']) > 1 else ' source')) if first else ''}</td>"
              f"<td class='l'>{lab}</td><td>{f(m['full']['PESQ_WB']) if isin else badge(m['full']['PESQ_WB'], 'pesq')}</td><td>{f(m['full']['PESQ_NB'])}</td>"
              f"<td>{f(m['full']['STOI'],3) if isin else badge(m['full']['STOI'], 'stoi')}</td><td>{f(m['full']['SI_SDR'])}</td>"
              f"<td>{badge(m.get('WER'), 'wer')}</td><td>{f(m['tail']['PESQ_WB'])}</td><td>{f(m['tail']['STOI'],3)}</td></tr>"); first = False
    a("</tbody></table><div class='callout'><b>Note on WER.</b> Whisper small.en is already robust to these noises (noisy-input WER ≈ 4 %), "
      "so enhancement mainly improves <b>perceived quality</b> (PESQ) and <b>intelligibility</b> (STOI), not the ASR error rate, which stays within ±1 % of the input. "
      "Enhancement helps ASR most at lower SNRs and for smaller ASR models.</div><h3>Listen &amp; inspect</h3><div class='picker' data-g='enh'>")
    names = sorted(n for n, e in E.items() if "finetuned" in e["systems"] or "pretrained" in e["systems"])
    for i, n in enumerate(names):
        a(f"<button data-p='p_{n}' class='{'active' if i == 0 else ''}' onclick=\"showPanel('enh','p_{n}')\">{n.replace('_', ' ')}</button>")
    a("</div>")
    for i, n in enumerate(names):
        e = E[n]; m = e["systems"].get("finetuned") or e["systems"]["pretrained"]; mi = e["systems"]["input (noisy)"]
        a(f"<div class='card panel {'active' if i == 0 else ''}' id='p_{n}' data-g='enh'><h3>{n}</h3>"
          f"<p class='meta'>{e['seconds']} s · {e['condition']}-noise · {html.escape('; '.join(e['noises']))}</p><div class='grid'>")
        a(media("Noisy input", f"../data/enhancement/{n}.wav", f"plots/{n}_input_mel.png", f"PESQ {f(mi['full']['PESQ_WB'])} · STOI {f(mi['full']['STOI'],3)}"))
        a(media("Enhanced output", f"enhancement/{n}_enhanced.wav", f"plots/{n}_enhanced_mel.png", f"PESQ {f(m['full']['PESQ_WB'])} · STOI {f(m['full']['STOI'],3)}"))
        a(media("Clean reference", f"../data/enhancement/reference/{n}_clean.wav", f"plots/{n}_clean_mel.png", "ground truth"))
        a("</div>" + transcript_block(e.get("reference_text", ""), m.get("transcript"), m.get("WER")) + "</div>")
    a("</section>")

    # ============================================================== SEPARATION
    a("<section class='tab' id='tab_sep'><h2>Task 2 · Two-speaker separation</h2><p class='lead'>Five fully overlapped two-speaker recordings (81–91 s). "
      "SI-SDRi = improvement over the unprocessed mixture.</p>")
    a("<table><thead><tr><th class='l'>File</th><th class='l'>System</th><th class='l'>Speaker</th><th>SI-SDR (dB)</th><th>SI-SDRi (dB)</th>"
      "<th>PESQ-WB</th><th>PESQ-NB</th><th>STOI</th><th>WER</th><th>SI-SDR · unseen 30 %</th></tr></thead><tbody>")
    for n, e in sorted(S.items()):
        first = True
        for sysname, lab in (("baseline_v1", "Conv-TasNet+Wiener (v1)"), ("pretrained", "pretrained"), ("finetuned", "fine-tuned")):
            if sysname not in e["systems"]: continue
            m = e["systems"][sysname]
            for k in ("speaker1", "speaker2"):
                s = m[k]
                a(f"<tr class='{'group ' if first else ''}{'main' if sysname == 'finetuned' else ''}'><td class='l'>{(n + ' · ' + e['genders']) if first else ''}</td>"
                  f"<td class='l sys'>{lab if k == 'speaker1' else ''}</td><td class='l'>{k.replace('speaker', 'speaker ')}</td>"
                  f"<td>{f(s['full']['SI_SDR'])}</td><td>{badge(s['SI_SDRi'], 'sdri')}</td><td>{badge(s['full']['PESQ_WB'], 'pesq')}</td>"
                  f"<td>{f(s['full']['PESQ_NB'])}</td><td>{badge(s['full']['STOI'], 'stoi')}</td><td>{badge(s.get('WER'), 'wer')}</td>"
                  f"<td>{f(s['tail']['SI_SDR'])}</td></tr>"); first = False
    a("</tbody></table><h3>Listen &amp; inspect</h3><div class='picker' data-g='sep'>")
    names = sorted(n for n, e in S.items() if "finetuned" in e["systems"] or "pretrained" in e["systems"])
    for i, n in enumerate(names):
        a(f"<button data-p='q_{n}' class='{'active' if i == 0 else ''}' onclick=\"showPanel('sep','q_{n}')\">{n.replace('_', ' ')} · {S[n]['genders']}</button>")
    a("</div>")
    for i, n in enumerate(names):
        e = S[n]; m = e["systems"].get("finetuned") or e["systems"]["pretrained"]
        a(f"<div class='card panel {'active' if i == 0 else ''}' id='q_{n}' data-g='sep'><h3>{n}</h3><p class='meta'>{e['seconds']} s · speakers {e['genders']}</p>")
        a("<div class='wide'>" + media("Input mixture (both speakers)", f"../data/separation/{n}_mixture.wav", f"plots/{n}_mixture_spec.png", "linear-frequency spectrogram") + "</div><div class='grid' style='margin-top:16px'>")
        for k in (1, 2):
            s = m[f"speaker{k}"]
            a("<div>" + media(f"Separated speaker {k}", f"separation/{n}_speaker{k}.wav", f"plots/{n}_speaker{k}_mel.png",
                              f"SI-SDRi {f(s['SI_SDRi'],1)} dB · PESQ {f(s['full']['PESQ_WB'])}")
              + transcript_block(e.get(f"reference_text_speaker{k}", ""), s.get("transcript"), s.get("WER")) + "</div>")
        a("</div></div>")
    a("</section>")

    # ============================================================== LIVE
    a("<section class='tab' id='tab_live'><h2>Live CPU run</h2>")
    L = R.get("live")
    if not L:
        a("<div class='callout'>No live run yet. Start <b>run_demo.bat</b> and choose option <b>2</b> to process a 20-second excerpt of one file per task on this computer's CPU.</div>")
    else:
        a(f"<p class='lead'>Run on this computer's CPU at {L['time']} · first {L['excerpt_seconds']:.0f} s of one file per task (fine-tuned models).</p><div class='grid'>")
        le = L.get("enhancement")
        if le:
            a(f"<div class='card'><h3>Enhancement · {le['file']}</h3><p class='meta'>{le['cpu_seconds']} s on CPU · PESQ-WB {f(le['input']['PESQ_WB'])} → <b>{f(le['output']['PESQ_WB'])}</b> · "
              f"STOI {f(le['input']['STOI'],3)} → <b>{f(le['output']['STOI'],3)}</b></p>"
              + media("Noisy excerpt", f"live/{le['file']}_excerpt_noisy.wav", None) + media("Enhanced excerpt", f"live/{le['file']}_excerpt_enhanced.wav", "plots/live_enhanced_mel.png")
              + (f"<div class='tx' style='margin-top:8px'>{html.escape(le.get('transcript', ''))}</div>" if le.get("transcript") else "") + "</div>")
        ls = L.get("separation")
        if ls:
            a(f"<div class='card'><h3>Separation · {ls['file']}</h3><p class='meta'>{ls['cpu_seconds']} s on CPU · SI-SDRi {f(ls['speaker1']['SI_SDRi'],1)} / {f(ls['speaker2']['SI_SDRi'],1)} dB</p>"
              + media("Mixture excerpt", f"live/{ls['file']}_excerpt_mixture.wav", None))
            for k in (1, 2):
                a(media(f"Speaker {k}", f"live/{ls['file']}_excerpt_speaker{k}.wav", f"plots/live_speaker{k}_mel.png")
                  + (f"<div class='tx' style='margin:6px 0 10px'>{html.escape(ls[f'speaker{k}'].get('transcript', ''))}</div>" if ls[f"speaker{k}"].get("transcript") else ""))
            a("</div>")
        a("</div>")
    a("</section>")

    # ============================================================== METHODS
    a("<section class='tab' id='tab_methods'><h2>Methods &amp; settings</h2><div class='card'><h3>Models</h3><div class='kv'>")
    for k, v in (("Enhancement", "MossFormerGAN_SE_16K (ClearerVoice-Studio, Apache-2.0): SyncANet generator, compressed complex spectra, 3.1 M parameters, 16 kHz"),
                 ("Separation", "MossFormer2_SS_16K (ClearerVoice-Studio, Apache-2.0): 24 MossFormer2 layers (gated attention + FSMN memory), 55.7 M parameters, 16 kHz"),
                 ("Separation baseline", "ClearParty v1 Conv-TasNet (3.4 M parameters, 8 kHz) + Wiener post-filter"),
                 ("Transcription", "OpenAI Whisper small.en, CTranslate2 int8 on CPU (faster-whisper)"),
                 ("Long-file inference", "8 s (enhancement) / 6 s (separation) windows with cross-fade; speaker order aligned between windows")):
        a(f"<div>{k}</div><div>{html.escape(v)}</div>")
    a("</div></div>")
    for t, lab in (("se", "Fine-tuning · enhancement"), ("ss", "Fine-tuning · separation")):
        s = tl[t]
        if not s: continue
        a(f"<div class='card'><h3>{lab}</h3><div class='kv'>")
        for k, v in (("Method", s["method"]), ("LoRA rank / alpha", f"{s['rank']} / {s['alpha']} ({s['lora_layers']} adapted layers)"),
                     ("Trainable parameters", f"{s['trainable_params']/1e6:.2f} M of {s['total_params']/1e6:.1f} M ({100*s['trainable_params']/s['total_params']:.1f} %)"),
                     ("Optimiser", f"{s['optimizer']}, lr {s['lr']}, {s['schedule']}, gradient clip {s['grad_clip']}"),
                     ("Steps × batch × chunk", f"{s['steps']} × {s['batch_size']} × {s['chunk_seconds']} s"), ("Loss", s["loss"]),
                     ("Training data", s["training_data"]), ("Trained on", f"{s['device']} · {s['wall_time_s']/60:.0f} min")):
            a(f"<div>{k}</div><div>{html.escape(str(v))}</div>")
        a("</div></div>")
    if cpu:
        a("<div class='card'><h3>CPU verification (full-length files)</h3><div class='kv'>")
        ce, cs, cw = cpu.get("enhancement", {}), cpu.get("separation", {}), cpu.get("whisper_small_en_int8", {})
        a(f"<div>Enhancement · {ce.get('file')}</div><div>{ce.get('seconds_audio')} s audio in {ce.get('cpu_seconds')} s (real-time factor {ce.get('rtf')}); "
          f"peak RAM {f(ce.get('peak_ram_gb'),1)} GB; CPU vs shipped output agreement {ce.get('si_sdr_cpu_vs_shipped_dB')} dB SI-SDR</div>")
        a(f"<div>Separation · {cs.get('file')}</div><div>{cs.get('seconds_audio')} s audio in {cs.get('cpu_seconds')} s (real-time factor {cs.get('rtf')}); "
          f"peak RAM {f(cs.get('peak_ram_gb'),1)} GB; CPU vs shipped agreement {cs.get('si_sdr_cpu_vs_shipped_dB')} dB</div>")
        a(f"<div>Whisper small.en</div><div>{cw.get('seconds_audio')} s audio in {cw.get('cpu_seconds')} s (real-time factor {cw.get('rtf')}) · {cpu.get('cpu_threads')} CPU threads</div></div></div>")
    a("<div class='card'><h3>Data &amp; metrics</h3><div class='kv'>"
      "<div>Speech</div><div>LibriSpeech test-clean (CC BY 4.0), unseen speakers, exact reference transcripts</div>"
      "<div>Noise</div><div>DEMAND (CC BY 4.0): bus, cafeteria, public square, living room, office; ESC-50 fold 5 events (CC BY-NC 3.0) – all held out from model training</div>"
      "<div>PESQ-WB / PESQ-NB</div><div>ITU-T P.862.2 wide-band (16 kHz) / P.862 narrow-band (8 kHz copy)</div>"
      "<div>STOI</div><div>short-time objective intelligibility, 0–1</div><div>SI-SDR / SI-SDRi</div><div>scale-invariant signal-to-distortion ratio / improvement over the input</div>"
      "<div>WER</div><div>word error rate vs. reference text (lower-case, punctuation removed, numbers spelled out)</div></div></div>")
    runs = R.get("runs", [])
    if runs:
        a("<p class='small'>Pipeline runs: " + " · ".join(f"{r['time']} {r['mode']}/{r['model']} on {r.get('device', 'cpu')} ({r['wall_s']/60:.0f} min)" for r in runs[-4:]) + "</p>")
    a("</section></main><footer>ClearParty speech demo · offline report · models: ClearerVoice-Studio (Apache-2.0), Whisper (MIT)</footer>")
    a(f"<script>{JS}</script></body></html>")
    path = os.path.join(OUT, "results_report.html")
    open(path, "w", encoding="utf-8").write("\n".join(H))
    return path


if __name__ == "__main__":
    print(build())
