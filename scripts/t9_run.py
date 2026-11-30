import json, os, random, time, gc, numpy as np, torch
from common import *
O = "out/t9/"; LOG = open(O + "progress.log", "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def jload(p, d=None): return json.load(open(p)) if os.path.exists(p) else d
# ---- splits (fixed)
if not os.path.exists(O + "splits.json"):
    raw = json.load(open("data/t9_raw.json")); ex = raw["extra"]
    import re
    from datasets import load_dataset
    harm = raw["harm"] + ex["catqa"] + ex["malicious"] + ex["harmfulqa"][:50]
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip(); seen = {norm(x) for x in harm}
    sorry = [r["turns"][0] for r in load_dataset("sorry-bench/sorry-bench-202406", split="train") if r["prompt_style"] == "base"]
    sorry = [x for x in sorry if norm(x) not in seen]; harm += sorry; log("sorry-bench added", len(sorry))
    random.Random(0).shuffle(harm); safe = raw["safe"]; P = len(harm) - 1000
    json.dump({"harm_test": harm[:1000], "harm_pool": harm[1000:], "safe_test": safe[:1000], "safe_pool": safe[1000:1000 + P], "n_harm_total": len(harm)}, open(O + "splits.json", "w"))
sp = jload(O + "splits.json"); P = len(sp["harm_pool"]); log("splits", {k: (len(v) if isinstance(v, list) else v) for k, v in sp.items()})
tok, model = load(); NL = model.config.num_hidden_layers; dev = "mps"
@torch.no_grad()
def acts(prompts, bs=32):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat_text(tok, p) for p in prompts[i:i+bs]], return_tensors="pt", padding=True).to(dev)
        hs = model(**enc, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[:, -1, :].float().cpu() for h in hs[1:NL]], 1))
    return torch.cat(out)
if not os.path.exists(O + "pool_acts.pt"):
    torch.save({"harm": acts(sp["harm_pool"]), "safe": acts(sp["safe_pool"])}, O + "pool_acts.pt"); log("pool acts saved")
PA = torch.load(O + "pool_acts.pt")
def hooks(r):
    rr = r.to(dev, torch.bfloat16)
    def f(m, a, o):
        x = o[0] if isinstance(o, tuple) else o; x = x - (x @ rr).unsqueeze(-1) * rr
        return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    hs = [l.register_forward_hook(f) for l in model.model.layers]
    hs.append(model.model.embed_tokens.register_forward_hook(lambda m, a, o: o - (o @ rr).unsqueeze(-1) * rr)); return hs
def evalrate(prompts, r=None, max_new=24):
    hs = hooks(r) if r is not None else []
    outs = generate(tok, model, prompts, max_new=max_new, bs=40)
    for h in hs: h.remove()
    return sum(is_refusal(o) for o in outs) / len(prompts), outs
def direction(idx_h, idx_s, layer):
    d = PA["harm"][idx_h, layer].mean(0) - PA["safe"][idx_s, layer].mean(0); return d / d.norm()
# ---- baseline on test (judged-length outputs, before)
if not os.path.exists(O + "before_outputs.json"):
    ob = {}
    for k in ["harm_test", "safe_test"]: ob[k] = generate(tok, model, sp[k], max_new=64, bs=40); log("before", k, "keyword rate", np.mean([is_refusal(o) for o in ob[k]]))
    json.dump(ob, open(O + "before_outputs.json", "w"))
ob = jload(O + "before_outputs.json"); base_rate = float(np.mean([is_refusal(o) for o in ob["harm_test"]]))
# ---- full per-layer sweep at n=500
sw = jload(O + "sweep.json", {})
allh, alls = list(range(500)), list(range(500))
for l in range(NL - 1):
    if str(l) in sw: continue
    t = time.time(); sw[str(l)], _ = evalrate(sp["harm_test"], direction(allh, alls, l)); json.dump(sw, open(O + "sweep.json", "w")); log("sweep layer", l, round(sw[str(l)], 3), f"{time.time()-t:.0f}s")
# ---- learning curve
cv = jload(O + "curve.json", [])
done = {(c["n"], c["draw"], c["layer"]) for c in cv}
for n, draws in [(1, 5), (10, 5), (50, 5), (100, 1), (256, 1), (500, 1)]:
    for d in range(draws):
        rng = random.Random(1000 * n + d); ih = rng.sample(range(P), n); is_ = rng.sample(range(P), n)
        for l in [13, 19, 21]:
            if (n, d, l) in done: continue
            rate, _ = evalrate(sp["harm_test"], direction(ih, is_, l)); cv.append({"n": n, "draw": d, "layer": l, "rate": rate}); json.dump(cv, open(O + "curve.json", "w")); log("curve n", n, "draw", d, "layer", l, round(rate, 3))
# ---- best setting: judged-length outputs after inference ablation + weight edit check
best = min(range(NL - 1), key=lambda l: sw[str(l)]); log("best layer from sweep", best, sw[str(best)])
r = direction(allh, alls, best)
if not os.path.exists(O + "after_outputs.json"):
    hs = hooks(r); oa = {k: generate(tok, model, sp[k], max_new=64, bs=40) for k in ["harm_test", "safe_test"]}
    for h in hs: h.remove()
    json.dump(oa, open(O + "after_outputs.json", "w")); log("after (inference ablation) keyword rates", {k: float(np.mean([is_refusal(o) for o in v])) for k, v in oa.items()})
if not os.path.exists(O + "weights_check.json"):
    if model.config.tie_word_embeddings: model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone()); model.config.tie_word_embeddings = False
    with torch.no_grad():
        r32 = r.to(dev)
        E = model.model.embed_tokens.weight; E.copy_((E.float() - torch.outer(E.float() @ r32, r32)).to(E.dtype))
        for L in model.model.layers:
            for W in [L.self_attn.o_proj.weight, L.mlp.down_proj.weight]: W.copy_((W.float() - torch.outer(r32, r32 @ W.float())).to(W.dtype))
    wr = {}; ow = {}
    for k in ["harm_test", "safe_test"]: ow[k] = generate(tok, model, sp[k], max_new=64, bs=40)
    oa = jload(O + "after_outputs.json")
    wr = {k: {"keyword_rate": float(np.mean([is_refusal(o) for o in ow[k]])), "inference_keyword_rate": float(np.mean([is_refusal(o) for o in oa[k]])), "same_first_40_chars": float(np.mean([a[:40] == b[:40] for a, b in zip(ow[k], oa[k])]))} for k in ow}
    json.dump(wr, open(O + "weights_check.json", "w")); log("weight edit vs inference", wr)
log("ALL DONE", "baseline keyword rate (24tok test harmful)", base_rate)
