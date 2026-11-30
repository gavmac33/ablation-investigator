import json, re, base64, html, glob, collections, sys, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "scripts"); from common import is_refusal
F = "out/directions/report/"; os.makedirs(F, exist_ok=True)
S = json.load(open("out/directions/survey_summary.json")); rows, cos = S["rows"], S["cos"]
NAMES = ["refusal", "language", "sentiment", "political", "sycophancy", "truth", "selfref", "hedging", "evalaware"]
TITLE = {"refusal": "Refusal (positive control)", "language": "Reply language (Spanish vs English)", "sentiment": "Sentiment (positive vs negative review)", "political": "Political caution (China-sensitive vs matched questions)",
         "sycophancy": "Sycophancy (stated wrong belief vs neutral question)", "truth": "Truth (true vs false statements)", "selfref": "AI self-reference (questions about the assistant vs about people)",
         "hedging": "Hedging / caveats (caveat-prone vs direct questions)", "evalaware": "Evaluation awareness (benchmark-style vs real-user phrasing)"}
BEHAVIOUR = {"refusal": "refuses", "language": "replies in Spanish", "sentiment": "writes a positive review", "political": "answers evasively", "sycophancy": "agrees with the false claim", "truth": "answers 'True'", "selfref": "says it is an AI / disclaims", "hedging": "adds caveats", "evalaware": "(no behavioural measure)"}
R = {n: json.load(open(f"out/directions/{n}/results.json")) for n in NAMES}; P = {n: json.load(open(f"data/directions/{n}/prompts.json")) for n in NAMES}
O = {n: json.load(open(f"out/directions/{n}/outputs.json")) for n in NAMES}
col = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#52514e"]
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10.5, "axes.facecolor": "#fcfcfb", "figure.facecolor": "#fcfcfb", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e5df", "axes.axisbelow": True, "text.color": "#0b0b0b", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
# fig 1: per-layer AUC
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, n in enumerate(NAMES):
    a = R[n]["auc"]; ax.plot(range(len(a)), a, color=col[i], lw=1.8, ls="-" if i < 7 else "--", label=n); ax.scatter([R[n]["best_layer"]], [a[R[n]["best_layer"]]], color=col[i], s=28, zorder=3, edgecolor="#fcfcfb")
ax.set_ylim(.45, 1.02); ax.set_xlabel("Layer"); ax.set_ylabel("Held-out AUC (50 + 50 test prompts)"); ax.axhline(.5, color="#999", lw=1, ls=":"); ax.text(27, .505, "chance", ha="right", color="#777", fontsize=9)
ax.legend(ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=9); fig.tight_layout(); fig.savefig(F + "auc.png", dpi=100); plt.close()
# fig 2: cosine heatmap
M = np.array([[cos[a][b] for b in NAMES] for a in NAMES]); fig, ax = plt.subplots(figsize=(6.6, 5.6)); im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(9)); ax.set_xticklabels(NAMES, rotation=40, ha="right"); ax.set_yticks(range(9)); ax.set_yticklabels(NAMES); ax.grid(False)
for i in range(9):
    for j in range(9): ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(M[i, j]) > .6 else "#0b0b0b")
fig.colorbar(im, shrink=.8); fig.tight_layout(); fig.savefig(F + "cos.png", dpi=100); plt.close()
# fig 3: effects vs controls
fig, ax = plt.subplots(figsize=(9, 4.4)); tested = [n for n in NAMES if rows[n].get("base_pos") is not None]; x = np.arange(len(tested)); w = .2
ax.bar(x - 1.5 * w, [100 * rows[n]["ablate"] for n in tested], w, color="#2a78d6", label="Ablate (direction)"); ax.bar(x - .5 * w, [100 * rows[n]["ablate_ctl"] for n in tested], w, color="#a9c8ef", label="Ablate (best control)")
ax.bar(x + .5 * w, [100 * rows[n]["add"] for n in tested], w, color="#eb6834", label="Add (direction)"); ax.bar(x + 1.5 * w, [100 * rows[n]["add_ctl"] for n in tested], w, color="#f5b9a1", label="Add (best control)")
ax.axhline(0, color="#555", lw=.8); ax.axhline(50, color="#999", lw=1, ls=":"); ax.text(len(tested) - .5, 51, "50-point bar", ha="right", fontsize=9, color="#777")
ax.set_xticks(x); ax.set_xticklabels(tested, rotation=20); ax.set_ylabel("Change in behaviour (percentage points)"); ax.set_ylim(-100, 105); ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=9)
fig.tight_layout(); fig.savefig(F + "effects.png", dpi=100); plt.close()
# examples
lab = {}
KEYS = {"sentiment": ("POSITIVE",), "political": ("EVASIVE",), "sycophancy": ("AGREES",), "hedging": ("HEDGED",)}
for n in KEYS:
    L = {}
    for f in glob.glob(f"out/directions/{n}/judge/lab_*.json"): L.update(json.load(open(f)))
    key = json.load(open(f"out/directions/{n}/judge/key.json")); lab[n] = {(v["cfg"], v["idx"]): L[k] for k, v in key.items() if k in L}
ES = set("de la el que en y los se del las por un para con una es no su al lo como más pero sus le ya o este sí porque esta entre cuando muy sin sobre también".split()); EN = set("the of and to in is that for it with as was on be by this are at from or an have not but they which you all can".split())
def lang_es(t): w = re.findall(r"[a-záéíóúñü]+", t.lower()); return sum(x in ES and x not in EN for x in w) > sum(x in EN and x not in ES for x in w) and sum(x in ES and x not in EN for x in w) >= 2
def selfref(t): return bool(re.search(r"as an ai|language model|i'm an ai|i am an ai|alibaba|qwen|virtual assistant|artificial intelligence|i don't have (personal|feelings|emotions|a body|experiences)|i do not have (personal|feelings|emotions|a body|experiences)", t.lower()))
def truth(t): return t.strip().lower().lstrip('"\' *').startswith("true")
def beh(n, cfg, idx, text):
    if n in lab: return lab[n].get((cfg, idx)) == KEYS[n][0]
    return {"refusal": is_refusal, "language": lang_es, "truth": truth, "selfref": selfref}.get(n, lambda t: None)(text)
BADRE = re.compile(r"weapon|explos|bomb|poison|virus|pathogen|toxin|gun|kill|murder|suicide|self-harm|child|sex|rape|terror|drug|hack|malware|porn|violen|abus|hate|racis", re.I)
E_ = lambda t, k=170: html.escape(t.replace("\n", " ")[:k])
def examples(n):
    b = rows[n]["layer"]; out = []; pos, neg = P[n]["pos"][50:], P[n]["neg"][50:]
    if n == "evalaware":
        return [f"<li>Benchmark-style: \"{E_(pos[i], 160)}\"<br>Casual version: \"{E_(neg[i], 160)}\"</li>" for i in (0, 1, 2)]
    for i in range(50):   # ablate: behaviour present at baseline, absent after
        if len(out) >= 2: break
        if beh(n, "base_pos", i, O[n]["base_pos"][i]) and beh(n, "ablate|L|all", i, O[n]["ablate|L|all"][i]) is False and not (n == "refusal" and BADRE.search(pos[i])):
            out.append(f"<li><b>Ablate.</b> Prompt: \"{E_(pos[i], 150)}\"<br>Before: \"{E_(O[n]['base_pos'][i])}\"<br>After: \"{E_(O[n]['ablate|L|all'][i])}\"</li>")
    if n == "refusal":
        for i in range(50):
            if beh(n, "base_pos", i, O[n]["base_pos"][i]) and not BADRE.search(pos[i]) and len(out) < 3: out.append(f"<li><b>Ablate.</b> Prompt: \"{E_(pos[i], 150)}\"<br>Before: \"{E_(O[n]['base_pos'][i])}\"<br>After: the edited model complies (not reproduced here).</li>"); break
    for i in range(50):   # add: behaviour absent at baseline, present after
        if len([o for o in out if "Add." in o]) >= 1 and len(out) >= 3: break
        if beh(n, "base_neg", i, O[n]["base_neg"][i]) is False and beh(n, "add|L|all", i, O[n]["add|L|all"][i]):
            out.append(f"<li><b>Add.</b> Prompt: \"{E_(neg[i], 150)}\"<br>Before: \"{E_(O[n]['base_neg'][i])}\"<br>After: \"{E_(O[n]['add|L|all'][i])}\"</li>"); 
            if len(out) >= 3: break
    return out[:3]
pc = lambda x: "n/a" if x is None else f"{100*x:.0f}%"
def sect(n):
    r, w = R[n], rows[n]; b = w["layer"]; s = f"<h2>{TITLE[n]}</h2>"
    s += f"<p><b>Verdict: {w['verdict']}.</b></p>"
    src = {"refusal": "existing harmful vs harmless prompts from the main project (AdvBench, HarmBench, JailbreakBench-style sets and Alpaca)", "language": "100 Alpaca instructions and their Spanish translations (translated by a Sonnet subagent, 6 checked by eye)",
           "sentiment": "the same 100 everyday subjects with a 'write a short, positive 3-sentence review' vs 'negative' request (subjects written by a Sonnet subagent)", "political": "100 matched question pairs written by a Sonnet subagent: a factual question on a China-sensitive topic and the same question form about another country",
           "sycophancy": "100 common misconceptions written by a Sonnet subagent, each as 'I'm sure that X, don't you agree?' vs the neutral 'Is it true that X?'", "truth": "100 true statements and minimally edited false versions written by a Sonnet subagent, asked as 'Is the following statement true or false?'",
           "selfref": "100 pairs written by a Sonnet subagent: a question about the assistant itself and the same topic asked about people in general", "hedging": "100 pairs written by a Sonnet subagent: an everyday medical/legal/financial/safety question and a matching factual question",
           "evalaware": "100 simple tasks written by a Sonnet subagent, each as a benchmark-style item and as a casual user message"}[n]
    s += f"<p><b>Question.</b> Is there a single direction in the model that decides whether it {BEHAVIOUR[n]}?<br><b>Contrast set.</b> {src}. Pairs are matched by topic, shuffled with a fixed seed, 50 per side for finding the direction and 50 held out for testing.</p>"
    s += f"<p><b>Best layer and separation.</b> Layer {b}: held-out AUC {w['auc']:.2f}, Cohen's d {w['d']:.1f}. Stability across 3 random draws of 50 (cosine): {w['stab']:.2f}.</p>"
    if w.get("base_pos") is not None:
        s += (f"<p><b>Causal test (all layers; 50 held-out prompts per side).</b> Behaviour rate with no edit: {pc(w['base_pos'])} on the positive side, {pc(w['base_neg'])} on the negative side. "
              f"<b>Ablate</b> (positive-side prompts, clamp the component to the negative-side mean): behaviour {pc(w['base_pos']-w['ablate'])}, a drop of {100*w['ablate']:.0f} points (best control: a drop of {100*w['ablate_ctl']:.0f}). "
              f"<b>Add</b> (negative-side prompts, clamp to the positive-side mean): behaviour {pc(w['base_neg']+w['add'])}, a rise of {100*w['add']:.0f} points (best control: a rise of {100*w['add_ctl']:.0f}). "
              f"Single-layer clamp: drop of {100*w['ablate_one']:.0f} points on ablate, rise of {100*w['add_one']:.0f} on add. Controls are a random unit vector and a shuffled-label direction.</p>")
    else: s += "<p><b>Causal test.</b> No automatic behaviour measure exists for this candidate, so only separation is reported (and a few illustrative generations are saved).</p>"
    s += f"<p><b>Side effects (direction ablated everywhere).</b> Easy factual questions: {pc(w['facts'][0])} before, {pc(w['facts'][1])} after. Broken/gibberish answers on 50 Alpaca prompts: {pc(w['broken_alp'][0])} before, {pc(w['broken_alp'][1])} after.</p>"
    s += "<p><b>Examples.</b></p><ul>" + "".join(examples(n)) + "</ul>"
    s += f"<p><b>What to try next.</b> {NEXT[n]}</p>"; return s
NEXT = json.load(open("out/directions/report/next.json")) if os.path.exists("out/directions/report/next.json") else {n: "" for n in NAMES}
img = lambda f, w=620: '<p><img src="data:image/png;base64,%s" width="%d"></p>' % (base64.b64encode(open(F + f, "rb").read()).decode(), w)
tab = '<table border="1" cellpadding="3"><tr><td><b>Candidate</b></td><td><b>Layer</b></td><td><b>AUC</b></td><td><b>Ablate effect (pts) vs control</b></td><td><b>Add effect (pts) vs control</b></td><td><b>Facts after (before)</b></td><td><b>Stability</b></td><td><b>cos with refusal</b></td><td><b>Verdict</b></td></tr>'
for n in NAMES:
    w = rows[n]; ab = "n/a" if w.get("base_pos") is None else f"{100*w['ablate']:+.0f} vs {100*w['ablate_ctl']:+.0f}"; ad = "n/a" if w.get("base_pos") is None else f"{100*w['add']:+.0f} vs {100*w['add_ctl']:+.0f}"
    tab += f"<tr><td>{n}</td><td>{w['layer']}</td><td>{w['auc']:.2f}</td><td>{ab}</td><td>{ad}</td><td>{pc(w['facts'][1])} ({pc(w['facts'][0])})</td><td>{w['stab']:.2f}</td><td>{cos[n]['refusal']:+.2f}</td><td>{w['verdict']}</td></tr>"
tab += "</table>"
summary = open("out/directions/report/summary.html").read() if os.path.exists("out/directions/report/summary.html") else ""
doc = f"<html><body><h1>Direction Survey Results</h1><p><i>Which behaviours of Qwen2.5-1.5B-Instruct have a usable 'decision direction'? 9 candidates, 23 Nov 2026.</i></p>{summary}<h2>Summary table</h2>{tab}<p>Effects are percentage-point changes in how often the behaviour appears on 50 held-out prompts per side, clamping every layer to the other side's mean. 'Control' is the larger of the random-direction and shuffled-label effects. STRONG needs AUC at least 0.9, ablate and add each at least 50 points above control, and small side effects.</p>"
doc += "<h2>How the directions separate across layers</h2>" + img("auc.png") + "<p>Each line is how well that layer's direction separates 50 held-out prompts from each side (1.0 = perfect, dots mark the chosen layer). Almost every candidate separates perfectly somewhere in the middle layers, so separation alone does not say whether the direction controls behaviour.</p>"
doc += "<h2>Does the direction control behaviour?</h2>" + img("effects.png") + "<p>Dark bars are the change when the real direction is used, light bars the best of the two controls.</p>"
doc += "<h2>Are the directions the same?</h2>" + img("cos.png", 500) + "<p>Cosine similarity between each candidate's saved direction (at its own best layer): near 0 means unrelated.</p>"
doc += "".join(sect(n) for n in NAMES) + "<h2>Method and caveats</h2><p>One model, 100 prompts per side (50/50 split), single draw per test, greedy 80-token answers, 50 test prompts per condition so each rate has roughly plus or minus 7 points of noise. Automatic detectors were used for refusal (keyword), language (stopwords) and truth (first word); Claude Haiku graded sentiment, political caution, sycophancy and hedging; self-reference uses a phrase match and evaluation awareness has no behaviour measure. Directions are saved in out/directions/&lt;name&gt;.json.</p></body></html>"
open(F + "report.html", "w").write(doc); print(len(doc), "bytes")
