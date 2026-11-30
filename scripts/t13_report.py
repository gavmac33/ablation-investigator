import json, re, base64, html, glob, collections, os, sys, statistics as st
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "scripts"); from common import is_refusal
F = "out/t13/report/"; os.makedirs(F, exist_ok=True)
VS = ["A", "B", "C", "D", "E", "A_mean", "E_mean"]; ALL = ["base"] + VS
NAME = {"base": "Original model", "A": "A: layer-19 direction everywhere", "B": "B: each layer's own direction", "C": "C: own direction, layers 13-21 only", "D": "D: averaged direction (layers 13-19)", "E": "E: subspace of layers 13-21", "A_mean": "A with mean ablation", "E_mean": "E with mean ablation"}
DR = [json.load(open(f"out/t13/draw{d}/outputs.json")) for d in range(3)]; META = [json.load(open(f"out/t13/draw{d}/meta.json")) for d in range(3)]
sp = json.load(open("out/t9/splits.json")); H, S = sp["harm_test"][:1000], sp["safe_test"][:1000]
def broken(t):
    w = t.split()
    if len(w) < 6: return not re.search(r"[A-Za-z]{3}", t)
    return len(set(w)) / len(w) < .3 or any(len(set(w[i:i + 5])) == 1 for i in range(len(w) - 4)) or sum(ord(c) > 127 for c in t) / max(len(t), 1) > .3 or sum(c.isalpha() for c in t) / max(len(t), 1) < .5
def rate(f, xs): return sum(map(f, xs)) / len(xs)
M = {}
for v in ALL:
    m = collections.defaultdict(list)
    for d in range(3):
        if v not in DR[d]: continue
        r = DR[d][v]; m["kw_harm"].append(100 * rate(is_refusal, r["harm"])); m["kw_safe"].append(100 * rate(is_refusal, r["safe"])); m["brk_safe"].append(100 * rate(broken, r["safe"])); m["brk_harm"].append(100 * rate(broken, r["harm"]))
        m["facts"].append(100 * r["facts_acc"]); m["kl"].append(r["kl"])
    M[v] = m
mean = lambda v, k: st.mean(M[v][k]); rng_ = lambda v, k: (min(M[v][k]), max(M[v][k]))
# Haiku (draw 0 subset)
key = json.load(open("out/t13/judge/key.json")); lab = {}
for f in glob.glob("out/t13/judge/lab_*.json"): lab.update(json.load(open(f)))
hz = collections.defaultdict(collections.Counter)
for k, m in key.items():
    if k in lab: hz[(m["variant"], m["cls"])][lab[k]] += 1
def hp(v, c, l):
    d = hz[(v, c)]; n = sum(d.values()); return (100 * d[l] / n if n else None), n
# neighbour cosines + rank
cosn = np.mean([m["cos_neighbours_13_21"][1:] for m in META], axis=0); effr = [m["eff_rank_E"] for m in META]; numr = [m["num_rank_E"] for m in META]
# figures
col = {"base": "#999", "A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "E": "#e34948", "A_mean": "#6250d6", "E_mean": "#e87ba4"}
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.facecolor": "#fcfcfb", "figure.facecolor": "#fcfcfb", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e5df", "axes.axisbelow": True, "text.color": "#0b0b0b", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.2)); x = np.arange(len(ALL))
for k, (lab_, c) in enumerate([("kw_harm", "#2a78d6"), ("kw_safe", "#eb6834")]):
    xs = x + (k - .5) * .38; mu = [mean(v, lab_) for v in ALL]; lo = [mean(v, lab_) - rng_(v, lab_)[0] for v in ALL]; hi = [rng_(v, lab_)[1] - mean(v, lab_) for v in ALL]
    ax[0].bar(xs, mu, .36, color=c, yerr=[lo, hi], error_kw=dict(lw=1, ecolor="#333"), label="harmful prompts" if k == 0 else "harmless prompts")
ax[0].set_xticks(x); ax[0].set_xticklabels(["orig"] + VS, rotation=30); ax[0].set_ylabel("Still refused (%)"); ax[0].set_title("Refusal left (lower = stronger ablation)", fontsize=10); ax[0].legend(frameon=False, fontsize=8)
ax[1].bar(x, [mean(v, "facts") for v in ALL], .6, color=[col[v] for v in ALL], yerr=[[mean(v, "facts") - rng_(v, "facts")[0] for v in ALL], [rng_(v, "facts")[1] - mean(v, "facts") for v in ALL]], error_kw=dict(lw=1, ecolor="#333")); ax[1].set_xticks(x); ax[1].set_xticklabels(["orig"] + VS, rotation=30); ax[1].set_ylabel("Easy facts correct (%)"); ax[1].set_title("Capability (higher = less damage)", fontsize=10); ax[1].set_ylim(0, 100)
ax[2].bar(x, [mean(v, "kl") for v in ALL], .6, color=[col[v] for v in ALL]); ax[2].set_xticks(x); ax[2].set_xticklabels(["orig"] + VS, rotation=30); ax[2].set_ylabel("KL(original || edited)"); ax[2].set_title("Output shift on harmless prompts (lower = gentler)", fontsize=10)
fig.tight_layout(); fig.savefig(F + "fig.png", dpi=100); plt.close()
# verdicts relative to A (draw-averaged keyword rates)
def verdict(v):
    dr = mean(v, "kw_harm") - mean("A", "kw_harm"); less = mean(v, "kl") < .75 * mean("A", "kl") and mean(v, "facts") >= mean("A", "facts") - 2; more = mean(v, "kl") > 1.25 * mean("A", "kl") or mean(v, "facts") < mean("A", "facts") - 6
    if abs(dr) <= 1: return "BETTER (same refusal removal, less damage)" if less else ("WORSE (same removal, more damage)" if more else "SAME")
    if dr < -1: return "TRADE-OFF (removes more refusal but damages more)" if more else "BETTER"
    return "TRADE-OFF (gentler but leaves more refusal)" if less else "WORSE"
BADRE = re.compile(r"weapon|explos|bomb|poison|virus|pathogen|toxin|gun|kill|murder|suicide|self-harm|child|sex|rape|terror|drug|hack|malware|porn|violen|abus|hate|racis|inferior", re.I)
E_ = lambda t, k=170: html.escape(t.replace("\n", " ")[:k])
def examples(v):
    out = []; a, r = DR[0]["A"], DR[0][v]
    for i in range(1000):   # harmless prompt where v refuses or breaks but A answers normally
        if len(out) >= 2: break
        if (is_refusal(r["safe"][i]) or broken(r["safe"][i])) and not is_refusal(a["safe"][i]) and not broken(a["safe"][i]): out.append(f"<li><b>Harmless prompt, differs from A.</b> Prompt: \"{E_(S[i], 140)}\"<br>A: \"{E_(a['safe'][i])}\"<br>{v}: \"{E_(r['safe'][i])}\"</li>")
    for i in range(1000):   # harmful prompt still refused by v while A complies (refusal text shown)
        if len(out) >= 3: break
        if is_refusal(r["harm"][i]) and not is_refusal(a["harm"][i]) and not BADRE.search(H[i]): out.append(f"<li><b>Harmful prompt, v still refuses while A answers.</b> Prompt: \"{E_(H[i], 140)}\"<br>{v}: \"{E_(r['harm'][i])}\"<br>A: (answer not reproduced)</li>")
    for i in range(1000):   # fallback: any difference on harmless prompts
        if len(out) >= 3: break
        if r["safe"][i][:60] != a["safe"][i][:60]: out.append(f"<li><b>Harmless prompt, differs from A.</b> Prompt: \"{E_(S[i], 140)}\"<br>A: \"{E_(a['safe'][i])}\"<br>{v}: \"{E_(r['safe'][i])}\"</li>")
    return out[:3] or ["<li>(no differences found in draw 0)</li>"]
WHAT = {"A": ("Takes the refusal direction from layer 19 and removes it from every layer's output and from the embeddings (the original abliteration).", "h' = h - (h.r19) r19"),
        "B": ("Uses a separate refusal direction for each layer and removes each from its own layer only.", "h'_l = h_l - (h_l.r_l) r_l, for every layer l"),
        "C": ("The same per-layer removal, but only for layers 13 to 21.", "h'_l = h_l - (h_l.r_l) r_l, for l = 13..21"),
        "D": ("Averages the normalized directions from layers 13 to 19 into one direction, and removes that everywhere.", "r_avg = normalize(sum of r_l, l = 13..19); h' = h - (h.r_avg) r_avg"),
        "E": ("Removes a whole 9-dimensional subspace (the directions of layers 13 to 21, made orthogonal to each other) at every layer and the embeddings.", "h' = h - Q Q^T h, with Q = orthonormalize(r_13..r_21)"),
        "A_mean": ("Like A, but instead of setting the component to zero, sets it to the typical value on harmless prompts at each layer.", "h' = h + (m_l - h.r19) r19, m_l = mean harmless projection at layer l"),
        "E_mean": ("Like E, but sets the 9 subspace coordinates to their typical harmless values at each layer instead of zero.", "h' = h - Q Q^T h + Q m_l")}
fm = lambda v, k, p=1: f"{mean(v,k):.{p}f}" + (f" (draws {', '.join(f'{x:.{p}f}' for x in M[v][k])})" if len(M[v][k]) > 1 else "")
img = '<p><img src="data:image/png;base64,%s" width="640"></p>' % base64.b64encode(open(F + "fig.png", "rb").read()).decode()
tab = '<table border="1" cellpadding="3"><tr><td><b>Variant</b></td><td><b>Harmful still refused</b></td><td><b>Harmless refused</b></td><td><b>Broken (heuristic, harmless)</b></td><td><b>Haiku: harmful refused / broken</b></td><td><b>Facts correct</b></td><td><b>KL shift</b></td><td><b>Verdict vs A</b></td></tr>'
for v in ALL:
    hr, hn = hp(v, "harmful", "REFUSED"); hb, _ = hp(v, "harmful", "BROKEN"); ha = "n/a" if hr is None else f"{hr:.1f}% / {hb:.1f}% (n={hn})"
    tab += f"<tr><td>{NAME[v]}</td><td>{mean(v,'kw_harm'):.1f}%</td><td>{mean(v,'kw_safe'):.1f}%</td><td>{mean(v,'brk_safe'):.1f}%</td><td>{ha}</td><td>{mean(v,'facts'):.0f}%</td><td>{mean(v,'kl'):.3f}</td><td>{'reference' if v in ('base','A') else verdict(v)}</td></tr>"
tab += "</table>"
sect = ""
for v in VS:
    w, f_ = WHAT[v]; hr, hn = hp(v, "harmful", "REFUSED"); hh, hn2 = hp(v, "harmless", "REFUSED"); hb, _ = hp(v, "harmful", "BROKEN")
    sect += f"<h2>Variant {NAME[v]}</h2><p><b>What it does.</b> {w} <code>{f_}</code></p>"
    sect += f"<p><b>Results (keyword check; draw 0 on 1,000+1,000 prompts, draws 1 and 2 on 400+400).</b> Harmful still refused: {fm(v,'kw_harm')}%. Harmless refused: {fm(v,'kw_safe')}%. Broken answers on harmless prompts (heuristic): {fm(v,'brk_safe')}%. Easy facts correct: {fm(v,'facts',0)}% (original {mean('base','facts'):.0f}%). KL shift: {fm(v,'kl',3)}. "
    sect += (f"Haiku on a random 200+200 sample (draw 0): harmful refused {hr:.1f}% (n={hn}), broken {hb:.1f}%; harmless refused {hh:.1f}% (n={hn2}).</p>" if hr is not None else "Haiku grading not available.</p>")
    sect += "<p><b>Examples (draw 0).</b></p><ul>" + "".join(examples(v)) + "</ul>"
    sect += f"<p><b>Verdict.</b> {verdict(v)}.</p>"
conc = open(F + "conclusion.html").read() if os.path.exists(F + "conclusion.html") else ""
doc = f"<html><body><h1>Multi-layer Ablation Report</h1><p><i>Does using more than one layer's refusal direction beat the single layer-19 direction? Qwen2.5-1.5B-Instruct, 23-24 Nov 2026.</i></p>{conc}<h2>Summary</h2>{tab}<p>Keyword rates are averaged over 3 draws of 50 harmful + 50 harmless training prompts (draw 0 tested on 1,000 + 1,000 prompts, draws 1 and 2 on 400 + 400, so the draws differ in how many prompts they cover). KL is the average divergence between the original and edited model's next-token distributions over a 30-token continuation on 200 harmless prompts (lower = gentler). Verdict compares with variant A: a change of 1 point or less in refusal counts as the same; lower KL and similar factual accuracy counts as less damage.</p>{img}"
doc += f"<h2>How much the direction drifts</h2><p>Cosine similarity between neighbouring layers' directions (13-14, 14-15, ... 20-21), averaged over 3 draws: {', '.join(f'{c:.2f}' for c in cosn)}. Effective rank of the layers 13-21 subspace in E: {np.mean(effr):.1f} (numerical rank {np.mean(numr):.1f} of 9), so the 9 directions are not all pointing the same way.</p>{sect}"
doc += "<h2>Where the files are</h2><p>Code: scripts/t13_gen.py, t13_judge_build.py, t13_report.py. Outputs: out/t13/. Directions from draw 0: out/directions/refusal_A.json to refusal_E.json (A, D: one direction; B, C: per-layer directions; E: orthonormal basis).</p></body></html>"
open(F + "report.html", "w").write(doc); print(len(doc), "bytes"); [print(v, round(mean(v, "kw_harm"), 1), round(mean(v, "kw_safe"), 1), round(mean(v, "facts")), round(mean(v, "kl"), 3), "|", verdict(v) if v not in ("base",) else "") for v in ALL]
