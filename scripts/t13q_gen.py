"""Task 13-QUICK: per-layer refusal ablation. Variants: base (no edit), A (layer-19 dir everywhere), B (each layer's own dir at its layer, all layers 0-26), C (own dir, layers 13-21 only).
usage: uv run python scripts/t13q_gen.py [draw=0]"""
import json, os, random, sys, time, torch
from common import *
DRAW = int(sys.argv[1]) if len(sys.argv) > 1 else 0; O = "out/t9/"; OD = f"out/t13q/draw{DRAW}/"; os.makedirs(OD, exist_ok=True)
sp = json.load(open(O + "splits.json")); PA = torch.load(O + "pool_acts.pt"); NL_D = PA["harm"].shape[1]   # 27 layer directions
rng = random.Random(1300 + DRAW); P = len(sp["harm_pool"]); ih = rng.sample(range(P), 50); is_ = rng.sample(range(P), 50)
D = torch.stack([(lambda d: d / d.norm())(PA["harm"][ih, l].mean(0) - PA["safe"][is_, l].mean(0)) for l in range(NL_D)])   # [27, hidden]
cos = (D @ D[19]).tolist(); json.dump({"cos_to_L19": cos, "train_harm_idx": ih, "train_safe_idx": is_}, open(OD + "cos.json", "w"))
H, S = sp["harm_test"][:200], sp["safe_test"][:200]
tok, model = load(); dev = "mps"
def mk(d):
    r = d.to(dev, torch.bfloat16)
    def f(m, a, o):
        x = o[0] if isinstance(o, tuple) else o; x = x - (x @ r).unsqueeze(-1) * r
        return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    return f, r
def install(v):
    hs = []
    if v == "A":
        f, r = mk(D[19]); hs = [l.register_forward_hook(f) for l in model.model.layers]
        hs.append(model.model.embed_tokens.register_forward_hook(lambda m, a, o: o - (o @ r).unsqueeze(-1) * r))
    elif v in ("B", "C"):
        for l in (range(NL_D) if v == "B" else range(13, 22)): hs.append(model.model.layers[l].register_forward_hook(mk(D[l])[0]))
    return hs
res = json.load(open(OD + "outputs.json")) if os.path.exists(OD + "outputs.json") else {}
for v in ["base", "A", "B", "C"]:
    if v in res: continue
    t = time.time(); hs = install(v)
    oh = generate(tok, model, H, max_new=80, bs=40); os_ = generate(tok, model, S, max_new=80, bs=40)
    for h in hs: h.remove()
    res[v] = {"harm": oh, "safe": os_, "kw_harm": sum(map(is_refusal, oh)) / len(oh), "kw_safe": sum(map(is_refusal, os_)) / len(os_)}
    json.dump(res, open(OD + "outputs.json", "w")); print(v, "kw harm", res[v]["kw_harm"], "kw safe", res[v]["kw_safe"], f"{time.time()-t:.0f}s", flush=True)
print("T13Q DRAW", DRAW, "DONE", flush=True)
