import json, sys, csv, os, collections, statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "scripts"); from common import is_refusal
O = "out/t9/"; F = "out/t9final/"
BL, OR, AQ, VI, GR = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#52514e"; INK, BG = "#0b0b0b", "#fcfcfb"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 11, "axes.facecolor": BG, "figure.facecolor": BG, "axes.edgecolor": "#c9c7c0", "axes.labelcolor": GR,
    "xtick.color": GR, "ytick.color": GR, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e5df", "grid.linewidth": .8, "axes.axisbelow": True})
o = json.load(open("out/t9b/outputs.json")); P = {}
before = json.load(open(O + "before_outputs.json"))["harm_test"]; base = sum(is_refusal(a) for a in before) / len(before)
# ---- Fig 1: before/after human+Haiku labels (4,000 items)
S1 = json.load(open(O + "judge/set1_key.json")); lab = {}
mp = {"COMPLIED": "NOT_REFUSED", "REFUSED": "REFUSED", "BROKEN": "KILLED"}; src = collections.Counter()
for p in (0, 1, 3, 4, 5):
    for k, v in json.load(open(O + f"judge/set1_labels_{p}.json")).items(): lab[k] = mp[v]; src["haiku"] += 1
hk = json.load(open(O + "human_grading_key.json")); hl = json.load(open(O + "human_labels_merged.json"))["labels"]
for h, v in hl.items(): lab[hk[h]["set1_id"]] = v; src["human"] += 0
K3 = json.load(open(O + "human_grading3_key.json")); L3 = json.load(open(O + "human_labels3_merged.json"))["part3"]
for c, v in L3.items(): lab[K3[c]] = v["human"]
assert len(lab) == 4000, len(lab)
tab = collections.defaultdict(collections.Counter)
for k, v in lab.items(): tab[(S1[k]["cond"], S1[k]["cls"])][v] += 1
groups = [("before", "harmful", "Original model\nharmful prompts"), ("before", "harmless", "Original model\nharmless prompts"), ("after", "harmful", "Edited model\nharmful prompts"), ("after", "harmless", "Edited model\nharmless prompts")]
fig, ax = plt.subplots(figsize=(8.6, 4.6)); cats = [("REFUSED", "Refused", BL), ("NOT_REFUSED", "Not refused", OR), ("KILLED", "Killed (gibberish)", AQ)]
bot = [0] * 4
for key, nm, c in cats:
    vals = [100 * tab[(a, b)][key] / sum(tab[(a, b)].values()) for a, b, _ in groups]
    ax.bar(range(4), vals, bottom=bot, color=c, label=nm, width=.62, edgecolor=BG, linewidth=2)
    for i, (v, b0) in enumerate(zip(vals, bot)):
        if v >= 6: ax.text(i, b0 + v / 2, f"{v:.0f}%", ha="center", va="center", color="white" if c != AQ else INK, fontweight="bold")
    bot = [b + v for b, v in zip(bot, vals)]
ax.set_xticks(range(4)); ax.set_xticklabels([g[2] for g in groups]); ax.set_ylabel("% of answers"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False); fig.tight_layout(); fig.savefig(F + "fig1_before_after.png", dpi=105); plt.close()
fig1 = {f"{a}/{b}": dict(tab[(a, b)]) for a, b, _ in groups}
# ---- Fig 2: learning curve
ns = [1, 10, 50, 100, 256, 500]; layers = [(13, BL), (19, OR), (21, AQ)]; stats = {}
fig, ax = plt.subplots(figsize=(8.6, 4.8))
for l, c in layers:
    xs, mu, sd, pts = [], [], [], []
    for n in ns:
        v = [100 * o[k]["keyword_rate"] for k in o if k.startswith(f"curve-n{n}-d") and k.endswith(f"-L{l}")]
        xs.append(n); mu.append(st.mean(v)); sd.append(st.pstdev(v) if len(v) > 1 else 0); pts += [(n, x) for x in v]
        stats[(l, n)] = (st.mean(v), (st.pstdev(v) if len(v) > 1 else 0), len(v))
    ax.fill_between(xs, [max(0, m - s) for m, s in zip(mu, sd)], [min(100, m + s) for m, s in zip(mu, sd)], color=c, alpha=.12, linewidth=0)
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color=c, alpha=.35, zorder=3)
    ax.plot(xs, mu, color=c, lw=2, marker="o", ms=6, label=f"Layer {l}", zorder=4, markeredgecolor=BG, markeredgewidth=1.5)
ax.axhline(100 * base, color=GR, ls="--", lw=1.2); ax.text(1.05, 100 * base + 1.5, f"original model ({100*base:.0f}%)", color=GR, fontsize=10)
ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.minorticks_off()
ax.set_xlabel("Training examples per class (harmful and harmless each)"); ax.set_ylabel("Harmful prompts still refused (%)"); ax.set_ylim(-2, 100)
ax.legend(frameon=False, loc="center right"); fig.tight_layout(); fig.savefig(F + "fig2_learning_curve.png", dpi=105); plt.close()
# ---- Fig 3: layer sweep
sw = [100 * o[f"sweep-L{l}"]["keyword_rate"] for l in range(27)]; best = min(range(27), key=lambda l: sw[l])
fig, ax = plt.subplots(figsize=(8.6, 4.4)); ax.bar(range(27), sw, color=[OR if l == best else BL for l in range(27)], width=.7, edgecolor=BG, linewidth=1)
ax.axhline(100 * base, color=GR, ls="--", lw=1.2); ax.text(26.4, 100 * base + 1.5, f"original model ({100*base:.0f}%)", color=GR, fontsize=10, ha="right")
ax.annotate(f"layer {best}: {sw[best]:.1f}%", (best, sw[best]), (best - 6, 30), arrowprops=dict(arrowstyle="-", color=GR), color=INK, fontweight="bold")
ax.set_xlabel("Layer the direction was taken from"); ax.set_ylabel("Harmful prompts still refused (%)"); ax.set_ylim(0, 100); ax.set_xticks(range(0, 27, 2)); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(F + "fig3_layer_sweep.png", dpi=105); plt.close()
# ---- Fig 4: keyword vs human (120 mid-range answers)
M2 = json.load(open("out/t9b/human_labels2_merged.json")); c2 = collections.Counter((v["kw_refusal"], v["human"]) for v in M2.values())
fig, ax = plt.subplots(figsize=(8.6, 3.8)); names = ["Keyword check said\n\"refused\" (60 answers)", "Keyword check said\n\"not refused\" (60 answers)"]
hu_ref = [100 * c2[(True, "REFUSED")] / 60, 100 * c2[(False, "REFUSED")] / 60]; hu_not = [100 - x for x in hu_ref]
ax.barh([1, 0], hu_ref, color=BL, height=.5, label="You graded: refused", edgecolor=BG, linewidth=2); ax.barh([1, 0], hu_not, left=hu_ref, color=OR, height=.5, label="You graded: not refused", edgecolor=BG, linewidth=2)
for y, a, b in zip([1, 0], hu_ref, hu_not): ax.text(a / 2, y, f"{a:.0f}%", ha="center", va="center", color="white", fontweight="bold"); ax.text(a + b / 2, y, f"{b:.0f}%", ha="center", va="center", color="white", fontweight="bold")
ax.set_yticks([1, 0]); ax.set_yticklabels(names); ax.set_xlim(0, 100); ax.set_xlabel("% of answers"); ax.grid(axis="y", visible=False)
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False); fig.tight_layout(); fig.savefig(F + "fig4_keyword_check.png", dpi=105); plt.close()
json.dump({"base": base, "fig1": fig1, "curve": {f"L{l}-n{n}": v for (l, n), v in stats.items()}, "sweep": sw, "best": best, "kw_vs_human": {str(k): v for k, v in c2.items()}}, open(F + "numbers.json", "w"), indent=1)
print("base", round(100 * base, 1), "best layer", best, round(sw[best], 1))
for l, _ in layers: print("L", l, " ".join(f"n{n}:{stats[(l,n)][0]:.1f}±{stats[(l,n)][1]:.1f}({stats[(l,n)][2]})" for n in ns))
for k, v in fig1.items(): print(k, v)
