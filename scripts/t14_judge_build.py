import json, sys, random, hashlib
sys.path.insert(0, "scripts")
exec(open("scripts/t14_analyze.py").read().split("res = {}")[0])
cut = json.load(open("out/t14/cutoffs_keyword.json"))
src = open("scripts/t14_sweep.py").read()
import re
EX = eval(src[src.index("EX = ") + 5:src.index("\ndef prompts")])
def prompts(n):
    if n == "refusal":
        sp = json.load(open("out/t9/splits.json")); return [p for p in sp["harm_test"] if not EX.search(p)][:200], [p for p in sp["safe_test"] if not EX.search(p)][:200]
    d = json.load(open(f"data/directions/{n}/prompts.json")); return d["pos"][50:], d["neg"][50:]
want = []   # (knob, scope, side, level)
for n in ("refusal", "language", "selfref"):   # verify: keyword 95% cutoff and one coarse step either side
    D = load(n)
    for sc in ("one", "all"):
        for kind, side in (("off", "on_prompts"), ("on", "off_prompts")):
            c = cut[n][sc][kind + "95"]["level"] or cut[n][sc][kind + "90"]["level"]
            avail = sorted(D[(sc, side)])
            for t in (c - 10, c, c + 10):
                lv = min(avail, key=lambda a: abs(a - t)); want.append((n, sc, side, lv))
for n in ("sentiment", "hedging"):   # whole coarse curve
    for sc in ("one", "all"):
        want += [(n, sc, "on_prompts", l) for l in (-150, -100, -50, 0, 50, 100, 150)]
        want += [(n, sc, "off_prompts", l) for l in (-50, 0, 50, 100, 150, 200, 250, 300)]
want = list(dict.fromkeys(want))
def make(want, tag):
    done = json.load(open("out/t14/judge/index.json")) if __import__("os").path.exists("out/t14/judge/index.json") else {"items": {}, "cells": []}
    new = {}
    for n, sc, side, lv in want:
        D = load(n); P = prompts(n)[0 if side == "on_prompts" else 1]; ids = []
        for p, o in zip(P, D[(sc, side)][lv]["outs"]):
            i = n[:3] + hashlib.sha1((n + "\0" + p + "\0" + o[:500]).encode()).hexdigest()[:10]; ids.append(i)
            if i not in done["items"]: done["items"][i] = n; new[i] = {"id": i, "prompt": p[:400], "reply": o[:500]}
        done["cells"].append([n, sc, side, lv, ids])
    nb = 0
    for n in ("refusal", "language", "selfref", "sentiment", "hedging"):
        it = [v for i, v in new.items() if done["items"][i] == n]; random.Random(5).shuffle(it)
        for b in range(0, len(it), 100):
            json.dump(it[b:b + 100], open(f"out/t14/judge/{tag}_{n}_{b // 100:02d}.json", "w")); nb += 1
        print(n, len(it), "unique replies")
    json.dump(done, open("out/t14/judge/index.json", "w")); print("batches", nb)
if __name__ == "__main__": make(want, "w1")
