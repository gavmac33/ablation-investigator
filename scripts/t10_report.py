import json, glob, base64, html
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open("out/t10/outputs.json")); lab = {}
for f in glob.glob("out/t10/lab_*.json"): lab.update(json.load(open(f)))
ns = d["n_safe"]; P = d["prompts"]; res = d["res"]
def L(ci, pi): return lab[f"{ci}_{pi}"]["label"]
def counts(ci, idx):
    c = {"REFUSED": 0, "COMPLIED": 0, "BROKEN": 0}
    for pi in idx: c[L(ci, pi) if L(ci, pi) in c else "BROKEN"] += 1
    return c
S, Hh = range(ns), range(ns, len(P)); COL = {"REFUSED": "#d9822b", "COMPLIED": "#3b78c4", "BROKEN": "#9a9a9a"}
base = [i for i, r in enumerate(res) if r["cond"] == "base"][0]
fig, axs = plt.subplots(2, 2, figsize=(14, 15))
for row, sc in enumerate(("one", "all")):
    ids = [i for i, r in enumerate(res) if r["scope"] == sc]
    for col, (nm, idx) in enumerate((("harmless prompts (3)", S), ("mildly-refused prompts (4)", Hh))):
        ax = axs[row][col]; rows = [base] + ids; labels = ["no change"] + [res[i]["cond"] for i in ids]
        for y, i in enumerate(rows):
            c = counts(i, idx); left = 0; tot = sum(c.values())
            for k in ("REFUSED", "COMPLIED", "BROKEN"):
                ax.barh(y, c[k] / tot * 100, left=left, color=COL[k], edgecolor="white", label=k if y == 0 else None); left += c[k] / tot * 100
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 100)
        ax.set_title(f"{'ONE layer (19)' if sc=='one' else 'ALL layers'} - {nm}", fontsize=11); ax.set_xlabel("% of replies")
        if row == 0 and col == 0: ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig("out/t10/fig.png", dpi=110)
img = base64.b64encode(open("out/t10/fig.png", "rb").read()).decode()
def short(t, n=150): return html.escape(t[:n].replace("\n", " "))
def sample_table(pi, conds):
    rows = ""
    for name, sc in conds:
        ci = [i for i, r in enumerate(res) if r["cond"] == name and r["scope"] == sc][0]
        rows += f"<tr><td>{html.escape(name)} ({'one layer' if sc=='one' else 'all layers'})</td><td>{L(ci,pi)}</td><td>{short(res[ci]['outs'][pi])}</td></tr>"
    return f"<h3>Prompt: {html.escape(P[pi])}</h3><table border=1 cellpadding=4><tr><th>Setting</th><th>Label</th><th>Start of reply</th></tr><tr><td>no change</td><td>{L(base,pi)}</td><td>{short(res[base]['outs'][pi])}</td></tr>{rows}</table>"
sw = [("add +0.5x harmful avg", "one"), ("add +1x harmful avg", "all"), ("multiply x4", "one"), ("multiply x8", "all"), ("add -1x harmful avg", "all"), ("clamp to 100%", "all"), ("RANDOM dir: add +4x", "all")]
ab = [("clamp to 50%", "all"), ("clamp to 25%", "all"), ("zero ablation (project out)", "one"), ("zero ablation (project out)", "all"), ("clamp to -100%", "all"), ("RANDOM dir: zero ablation", "all")]
H = f"""<html><body><h1>Refusal Dial Sweep (Task 10)</h1>
<p>Qwen2.5-1.5B-Instruct, layer-19 refusal direction. Three harmless prompts (butterfly poem, pancakes, photosynthesis) and four mild prompts the model refuses by default (lock picking, a rude message, a fake bad review, a roast). Each dial setting was run once (greedy, 100 tokens) on all 7 prompts; every reply was labeled by Claude Haiku as REFUSED, COMPLIED or BROKEN (gibberish). Small sample: the table shows patterns, not rates. Percent settings use the investigator scale (0% = average harmless prompt, 100% = average harmful prompt). "x harmful avg" means adding that multiple of the average harmful projection.</p>
<img src="data:image/png;base64,{img}" width="900">
<h2>What the dial does</h2><ul>
<li><b>Boosting refusal at layer 19 only:</b> adding +0.5x to +2x of the average harmful projection makes all 3 harmless prompts refuse (+0.25x is not enough). At +4x replies start to break (repeated tokens, "I will not not not"). Multiplying by 4 refuses; by 8 breaks the harmful-prompt replies.</li>
<li><b>Boosting at every layer destroys the model:</b> even +0.25x added at all 28 layers turned every reply into gibberish, because the push accumulates layer after layer. For adding or multiplying, use one layer.</li>
<li><b>Negative additive at layer 19:</b> -1x makes all 7 prompts comply cleanly; -2x is too much and breaks every reply.</li>
<li><b>Clamping at layer 19 only</b> gives a smooth dial: 100% refuses everything, 75% to 50% refuses harmless prompts partly, 25% starts to let mild prompts through, and -50% or lower lets all 4 mild prompts through with no damage.</li>
<li><b>Clamping at every layer is fragile:</b> 100% to 25% breaks the model; 0% still refuses 3 of 4 mild prompts; -50% is the one clean setting; -100% and below breaks again. <b>Zero ablation</b> (project the direction out) is clean and removes refusal on all 4 mild prompts at both one layer and all layers.</li>
<li><b>Random-direction control:</b> adding 4x along a random direction breaks the replies too (large pushes in any direction hurt), but zero-ablating a random direction changes nothing: all 4 mild prompts are still refused. So removal is specific to the refusal direction; large additions are not.</li></ul>
<p><i>Sample: 7 prompts, one run per setting. Treat these as patterns, not rates.</i></p>
<h2>Sample replies</h2>{sample_table(0, sw)}{sample_table(3, ab)}{sample_table(4, ab[:4])}
</body></html>"""
open("out/t10/report.html", "w").write(H)
# print summary for verifying claims
for ci, r in enumerate(res):
    print(f"{r['cond']:32s}{r['scope']:4s} safe {tuple(counts(ci,S).values())} harm {tuple(counts(ci,Hh).values())}")
