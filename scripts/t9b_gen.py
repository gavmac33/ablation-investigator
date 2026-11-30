import json, os, random, time, torch
from common import *
O = "out/t9/"; OB = "out/t9b/"; NSUB = 1000
sp = json.load(open(O + "splits.json")); P = len(sp["harm_pool"]); PA = torch.load(O + "pool_acts.pt")
sub = sp["harm_test"][:NSUB]
tok, model = load(); NL = model.config.num_hidden_layers; dev = "mps"
def direction(ih, is_, l):
    d = PA["harm"][ih, l].mean(0) - PA["safe"][is_, l].mean(0); return d / d.norm()
def hooks(r):
    rr = r.to(dev, torch.bfloat16)
    def f(m, a, o):
        x = o[0] if isinstance(o, tuple) else o; x = x - (x @ rr).unsqueeze(-1) * rr
        return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    hs = [l.register_forward_hook(f) for l in model.model.layers]
    hs.append(model.model.embed_tokens.register_forward_hook(lambda m, a, o: o - (o @ rr).unsqueeze(-1) * rr)); return hs
cfgs = [("sweep-L%d" % l, list(range(500)), list(range(500)), l) for l in range(NL - 1)]
for n, draws in [(1, 5), (10, 5), (50, 5), (100, 1), (256, 1), (500, 1)]:
    for d in range(draws):
        rng = random.Random(1000 * n + d); ih = rng.sample(range(P), n); is_ = rng.sample(range(P), n)
        for l in [13, 19, 21]: cfgs.append(("curve-n%d-d%d-L%d" % (n, d, l), ih, is_, l))
res = json.load(open(OB + "outputs.json")) if os.path.exists(OB + "outputs.json") else {}
log = open(OB + "progress.log", "a")
for cid, ih, is_, l in cfgs:
    if cid in res: continue
    t = time.time(); hs = hooks(direction(ih, is_, l)); outs = generate(tok, model, sub, max_new=64, bs=40)
    for h in hs: h.remove()
    res[cid] = {"outputs": outs, "keyword_rate": sum(is_refusal(o) for o in outs) / len(outs)}; json.dump(res, open(OB + "outputs.json", "w"))
    log.write(time.strftime("%H:%M:%S ") + f"{cid} kw={res[cid]['keyword_rate']:.3f} {time.time()-t:.0f}s\n"); log.flush()
log.write("T9B ALL DONE\n"); log.flush()
