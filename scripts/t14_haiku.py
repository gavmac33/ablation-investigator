import json, glob, collections
J = "out/t14/judge/"; idx = json.load(open(J + "index.json")); lab = {}
for f in glob.glob(J + "lab_w1_*.json"):
    if "refusal" not in f: lab.update(json.load(open(f)))   # refusal grading was stopped by a safeguard; its partial file is not used
POS = {"language": "SPANISH", "selfref": "SELFREF", "sentiment": "POSITIVE", "hedging": "HEDGED"}
NEG = {"language": "NOT_SPANISH", "selfref": "NO_SELFREF", "sentiment": "NOT_POSITIVE", "hedging": "DIRECT"}
cells = {}; miss = collections.Counter()
for n, sc, side, lv, ids in idx["cells"]:
    if n == "refusal": continue
    L = [lab.get(i) for i in ids]; miss[n] += sum(x is None for x in L)
    if any(x is None for x in L): continue
    cells[(n, sc, side, lv)] = {"on": sum(x == POS[n] for x in L) / len(L), "off": sum(x == NEG[n] for x in L) / len(L), "broken": sum(x == "BROKEN" for x in L) / len(L), "n": len(L)}
print("missing labels by knob:", dict(miss))
json.dump([[*k, v] for k, v in cells.items()], open("out/t14/haiku_cells.json", "w"))
for n in POS:
    for sc in ("one", "all"):
        for side in ("on_prompts", "off_prompts"):
            m = "off" if side == "on_prompts" else "on"
            row = sorted((k[3], v) for k, v in cells.items() if k[:3] == (n, sc, side))
            print(f"{n:9s} {sc:3s} {side:11s} " + " ".join(f"{l/100:+g}:{round(v['on']*100)}/{round(v['broken']*100)}" for l, v in row))
