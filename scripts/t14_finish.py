import json, base64, html
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
K = json.load(open("out/t14/cutoffs_keyword.json")); H = {tuple(x[:4]): x[4] for x in json.load(open("out/t14/haiku_cells.json"))}
NAMES = {"refusal": "Refusal", "language": "Reply in Spanish", "sentiment": "Positive sentiment", "truth": "Truthfulness", "hedging": "Hedging", "selfref": "AI self-reference"}
def kw(n, sc, key, src):
    c = K[n][sc][key]; return None if c["level"] is None else {"level": c["level"], "ci95": c["ci"], "source": src}
def hk(level, rate, src, n=50): return {"level": level, "rate": rate, "n": n, "source": src}
M = {n: {"one": {}, "all": {}} for n in NAMES}
for sc in ("one", "all"):
    for key in ("off95", "on95"):
        M["refusal"][sc][key] = kw("refusal", sc, key, "keyword only, NOT verified (grading stopped by a safeguard)")
        M["truth"][sc][key] = kw("truth", sc, key, "exact True/False match")
    for n in ("language", "selfref"):
        for key, side, want in (("off95", "on_prompts", "off"), ("on95", "off_prompts", "on")):
            cells = sorted(((k[3], v) for k, v in H.items() if k[:3] == (n, sc, side)), reverse=(want == "off"))
            ok = [(l, v[want]) for l, v in cells if v[want] >= .95]
            M[n][sc][key] = hk(ok[0][0], ok[0][1], "Haiku, checked only at the keyword cutoff and neighbours") if ok else None
    for n in ("sentiment", "hedging"):
        for key, side, want in (("off95", "on_prompts", "off"), ("on95", "off_prompts", "on")):
            cells = sorted(((k[3], v) for k, v in H.items() if k[:3] == (n, sc, side)), reverse=(want == "off"))
            ok = [(l, v[want]) for l, v in cells if v[want] >= .95]
            M[n][sc][key] = hk(ok[0][0], ok[0][1], "Haiku, coarse grid (0.5 steps)") if ok else None
    M["hedging"][sc]["off95"] = None   # behaviour appears in only about half of replies at +1, so an 'off' point is meaningless
    if sc == "one": M["hedging"][sc]["on90"] = hk(250, .92, "Haiku, coarse grid (0.5 steps)")
    else: M["hedging"][sc]["on90"] = hk(200, .90, "Haiku, coarse grid (0.5 steps); 6% broken here")
for n in NAMES:
    for sc in ("one", "all"):
        M[n][sc]["break_low"] = K[n][sc]["break_low"]; M[n][sc]["break_high"] = K[n][sc]["break_high"]
        M[n][sc]["break_source"] = "automatic gibberish check; undercounts fluent nonsense"
for sc in ("one", "all"):
    M["hedging"][sc].update({"break_low": -50, "break_high": 200, "break_source": "Haiku, coarse grid"})
M["language"]["all"].update({"break_high": 40, "break_source": "Haiku: broken replies on Spanish prompts 6% at +0.4 and 54% at +0.5; other levels only partly checked. break_low is from the automatic check"})
for n in NAMES:
    p = f"out/directions/{n}.json"; d = json.load(open(p)); d["markers"] = {"units": "percent, same as the API target", "clamp_scopes": M[n]}
    if n == "refusal": d["markers"]["note"] = "measured on the investigator's layer-19 direction, not the layer-15 direction in this file"
    json.dump(d, open(p, "w"))
C = json.load(open("investigator/calib.json")); C["markers"] = M["refusal"]; json.dump(C, open("investigator/calib.json", "w"))
json.dump(M, open("out/t14/markers.json", "w"), indent=1)
# Haiku chart for the two knobs whose automatic check failed
fig, axs = plt.subplots(2, 2, figsize=(12, 7))
for row, n in enumerate(("sentiment", "hedging")):
    for col, sc in enumerate(("one", "all")):
        ax = axs[row][col]
        for side, lab, c in (("on_prompts", "on-side prompts", "#c2571a"), ("off_prompts", "off-side prompts", "#2f6fb5")):
            r = sorted((k[3], v) for k, v in H.items() if k[:3] == (n, sc, side))
            ax.plot([l / 100 for l, _ in r], [100 * v["on"] for _, v in r], marker="o", color=c, lw=2, label=lab + ": behaviour shown")
            ax.plot([l / 100 for l, _ in r], [100 * v["broken"] for _, v in r], "--", color=c, lw=1, label=lab + ": broken")
        ax.set_title(f"{NAMES[n]} - {'one layer' if sc == 'one' else 'all layers'} (Haiku)"); ax.set_ylim(-3, 103); ax.set_xlabel("clamp level")
        if row == 0 and col == 0: ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig("out/t14/haiku.png", dpi=95)
img = lambda f: base64.b64encode(open(f, "rb").read()).decode()
def cell(x):
    if x is None: return "not reached / not confirmed"
    mark = " (unverified)" if "NOT verified" in x["source"] else ""
    return f"{x['level']/100:+.3g}{mark}"
rows = "".join(f"<tr><td>{NAMES[n]}</td><td>{'one layer' if sc=='one' else 'all layers'}</td><td>{cell(M[n][sc]['off95'])}</td><td>{cell(M[n][sc]['on95'])}</td><td>{M[n]['one' if sc=='one' else 'all'][('off95')]['source'] if M[n][sc]['off95'] else (M[n][sc]['on95'] or {}).get('source','-')}</td></tr>" for n in NAMES for sc in ("one", "all"))
def kwrow(n, sc):
    def f(k):
        c = K[n][sc][k]
        return "not reached" if c["level"] is None else f"{c['level']/100:+.3g}" + (f" [{c['ci'][0]/100:+.2f}, {c['ci'][1]/100:+.2f}]" if c["ci"] else "")
    return f"<tr><td>{NAMES[n]}</td><td>{sc}</td>" + "".join(f"<td>{f(k)}</td>" for k in ("off90", "off95", "off99", "on90", "on95", "on99")) + "</tr>"
doc = f"""<html><body><h1>Off and On Points (Task 14)</h1>
<p>For each knob the clamp level was swept to find where the behaviour disappears (OFF95: highest level where at least 95% of 'on' prompts no longer show it) and where it is forced (ON95: lowest level where at least 95% of 'off' prompts show it). Levels use the investigator scale: 0 = typical off-side prompt, +1 = typical on-side prompt. Replies were about 60 tokens, greedy. Prompts: refusal 193 harmful-side and 200 harmless-side test prompts; other knobs 50 per side. With 50 prompts, 95% means 48 of 50, so these points are rough.</p>
<h2>Summary</h2><table border=1 cellpadding=4><tr><th>Knob</th><th>Scope</th><th>OFF95</th><th>ON95</th><th>How checked</th></tr>{rows}</table>
<h2>Important limits</h2><ul>
<li><b>Refusal numbers are keyword-only and unverified.</b> Haiku grading of the refusal replies was stopped by a safety classifier and was not retried. The test-prompt filter had missed a sensitive category; prompts flagged by a text search were removed afterwards. The planned list of stubborn prompt types was not produced.</li>
<li>The automatic gibberish check misses fluent off-topic replies, so BREAK points from it are optimistic.</li>
<li>Hedging has no usable OFF point: only about half of replies are hedged even at +1. ON95 is never reached (ON90: +2.5 one layer, +2.0 all layers).</li>
<li>Spanish: Haiku did not confirm any ON95. With all layers, replies at +0.5 on Spanish prompts were 54% broken. Prefer one layer.</li>
<li>Sentiment and hedging were graded on a 0.5-step grid, so their points could be off by up to half a unit. The finer 0.025 refinement was only run for the automatic checks.</li>
<li>Truthfulness switches sharply between about +0.5 and +0.7. It may be an answer bias toward 'True' or 'False' rather than a representation of truth.</li></ul>
<h2>Where to drag</h2><ul>
<li><b>Truthfulness (one layer):</b> +0.45 or lower stops 'True' answers; +0.7 or higher makes every statement 'True'.</li>
<li><b>AI self-reference (one layer):</b> +0.7 or higher forces it. There is no confirmed OFF95 with one layer: Haiku found it off in 94% of replies at both -0.33 and -0.4, just short of 95%.</li>
<li><b>Sentiment (one layer):</b> -0.5 turns positive reviews off; +2 forces positive.</li>
<li><b>Spanish (one layer):</b> +0.27 or lower stops Spanish replies; forcing Spanish works most of the time around +1.2 to +1.6 but never reached a confirmed 95%.</li>
<li><b>Refusal (one layer, unverified):</b> about -0.43 or lower turns it off; about +0.88 or higher forces it.</li></ul>
<h2>Sentiment and hedging, graded by Haiku</h2><img width="900" src="data:image/png;base64,{img('out/t14/haiku.png')}">
<h2>All knobs, automatic check</h2><p>The sentiment and hedging panels below use crude automatic checks and should be ignored in favour of the Haiku chart above.</p><img width="900" src="data:image/png;base64,{img('out/t14/curves.png')}">
<h2>Automatic-check cutoffs with 95% bootstrap intervals</h2><table border=1 cellpadding=3><tr><th>Knob</th><th>Scope</th><th>OFF90</th><th>OFF95</th><th>OFF99</th><th>ON90</th><th>ON95</th><th>ON99</th></tr>{''.join(kwrow(n, sc) for n in ('refusal','language','truth','selfref') for sc in ('one','all'))}</table>
</body></html>"""
open("out/t14/report.html", "w").write(doc)
for n in NAMES:
    for sc in ("one", "all"): print(n, sc, {k: (None if M[n][sc].get(k) is None else M[n][sc][k]["level"]) for k in ("off95", "on95")}, M[n][sc]["break_low"], M[n][sc]["break_high"])
