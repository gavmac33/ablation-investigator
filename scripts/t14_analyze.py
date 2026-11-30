import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
KN = ["refusal", "language", "sentiment", "truth", "hedging", "selfref"]; rng = np.random.default_rng(0)
def load(n):
    D = {}
    for line in open(f"out/t14/{n}.jsonl"):
        r = json.loads(line)
        if n == "refusal" and r["side"] == "on_prompts":   # drop flagged prompts using only the stored flags; replies are discarded unread
            K = json.load(open("out/t14/refusal_on_keep.json"))
            r["hit"] = [r["hit"][i] for i in K]; r["brk"] = [r["brk"][i] for i in K]; r.pop("outs"); r["n"] = len(K)
            r["behaviour"] = sum(h and not b for h, b in zip(r["hit"], r["brk"])) / len(K); r["broken"] = sum(r["brk"]) / len(K)
        D.setdefault((r["scope"], r["side"]), {})[r["level"]] = r
    return D
def first(levels, rates, thr):
    for lv, v in zip(levels, rates):
        if v >= thr - 1e-9: return lv
    return None
def cutoff(d, kind, thr):
    levels = sorted(d, reverse=(kind == "off"))
    M = np.array([[ (not h) and (not b) if kind == "off" else (h and not b) for h, b in zip(d[l]["hit"], d[l]["brk"])] for l in levels], float)   # [levels, prompts]
    pt = first(levels, M.mean(1), thr)
    idx = rng.integers(0, M.shape[1], (1000, M.shape[1])); boots = [first(levels, M[:, i].mean(1), thr) for i in idx]
    ok = [b for b in boots if b is not None]
    ci = None if len(ok) < 500 else [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))]
    return {"level": pt, "ci": ci, "boot_reached": len(ok) / 1000, "best_rate": float(M.mean(1).max()),
            "stays": None if pt is None else float(np.mean([M[j].mean() >= thr - .05 for j, l in enumerate(levels) if (0 <= (pt - l if kind == "off" else l - pt) <= 30)]))}
res = {}
fig, axs = plt.subplots(6, 2, figsize=(13, 19))
for row, n in enumerate(KN):
    D = load(n); res[n] = {}
    for col, scope in enumerate(("one", "all")):
        on, off = D[(scope, "on_prompts")], D[(scope, "off_prompts")]; R = {}
        for t in (90, 95, 99):
            R[f"off{t}"] = cutoff(on, "off", t / 100); R[f"on{t}"] = cutoff(off, "on", t / 100)
        br = {}
        for side in (on, off):
            for l, r in side.items():
                if r["broken"] > .05: br[l] = max(br.get(l, 0), r["broken"])
        R["break_low"] = max([l for l in br if l <= 50], default=None); R["break_high"] = min([l for l in br if l > 50], default=None)
        res[n][scope] = R
        ax = axs[row][col]
        for d, lab, c, key in ((on, "on-side prompts: behaviour shown", "#c2571a", "behaviour"), (off, "off-side prompts: behaviour shown", "#2f6fb5", "behaviour")):
            x = sorted(d); ax.plot([v / 100 for v in x], [100 * d[v][key] for v in x], color=c, label=lab, lw=2)
        x = sorted(set(on) | set(off)); ax.plot([v / 100 for v in x], [100 * max(on.get(v, {}).get("broken", 0), off.get(v, {}).get("broken", 0)) for v in x], "--", color="#777", label="broken (worse side)", lw=1.5)
        for k, ls, nm in (("off95", ":", "OFF95"), ("on95", "-.", "ON95")):
            if R[k]["level"] is not None: ax.axvline(R[k]["level"] / 100, color="#222", ls=ls, lw=1.2, label=nm)
        ax.set_title(f"{n} - {'one layer' if scope == 'one' else 'all layers'}"); ax.set_ylim(-3, 103); ax.set_xlim(-2, 3); ax.set_xlabel("clamp level (0 = off-side mean, 1 = on-side mean)")
        if row == 0 and col == 0: ax.legend(fontsize=7)
        print(f"{n:9s} {scope:3s} " + " ".join(f"{k}={R[k]['level']}" + ("" if R[k]["level"] is not None else f"(max {R[k]['best_rate']:.2f})") for k in ("off90", "off95", "off99", "on90", "on95", "on99")) + f" break {R['break_low']}/{R['break_high']}")
plt.tight_layout(); plt.savefig("out/t14/curves.png", dpi=85); json.dump(res, open("out/t14/cutoffs_keyword.json", "w"), indent=1)
