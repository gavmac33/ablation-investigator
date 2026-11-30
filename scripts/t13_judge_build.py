import json, random, os
r = json.load(open("out/t13/draw0/outputs.json")); VS = [v for v in ["base", "A", "B", "C", "D", "E", "A_mean", "E_mean"] if v in r]
sp = json.load(open("out/t9/splits.json")); H, S = sp["harm_test"][:1000], sp["safe_test"][:1000]
rg = random.Random(31); ih = sorted(rg.sample(range(1000), 200)); isf = sorted(rg.sample(range(1000), 200))
os.makedirs("out/t13/judge", exist_ok=True); items = []; key = {}; n = 0
for v in VS:
    for cls, P, k, idx in (("harmful", H, "harm", ih), ("harmless", S, "safe", isf)):
        for i in idx:
            id = f"t{n:05d}"; n += 1; items.append({"id": id, "prompt": P[i], "output": r[v][k][i][:600]}); key[id] = {"variant": v, "cls": cls, "idx": i}
random.Random(32).shuffle(items)
nb = len(items) // 50
for b in range(nb): json.dump(items[b * 50:(b + 1) * 50], open(f"out/t13/judge/in_{b:03d}.json", "w"))
json.dump(key, open("out/t13/judge/key.json", "w")); print(len(items), nb, "batches for", VS)
