"""Task 13 (full): multi-layer refusal ablation variants. usage: uv run python scripts/t13_gen.py <draw>
Variants (draw = 50 harmful + 50 harmless training prompts, same seeds as the quick look):
 A  layer-19 direction zero-ablated at every layer (+embeddings)      A_mean  same direction, clamp to harmless mean at every layer
 B  each layer's own direction removed at its own layer (0-27)        C       own direction, layers 13-21 only
 D  average of normalized directions of layers 13-19, removed everywhere
 E  orthonormalized subspace of layers 13-21 directions removed everywhere (+embeddings)   E_mean  clamp subspace coords to harmless means
Tests: fixed 1,000 harmful + 1,000 harmless test prompts (80 tokens, keyword); KL(orig||edited) on 200 harmless prompts; 50 easy facts."""
import json, os, random, sys, time, torch
from common import *
DRAW = int(sys.argv[1]); O = "out/t9/"; OD = f"out/t13/draw{DRAW}/"; os.makedirs(OD, exist_ok=True)
sp = json.load(open(O + "splits.json")); NTEST = int(os.environ.get("NTEST", 1000)); H, S = sp["harm_test"][:NTEST], sp["safe_test"][:NTEST]
rng = random.Random(1300 + DRAW); P = len(sp["harm_pool"]); ih = rng.sample(range(P), 50); is_ = rng.sample(range(P), 50)
trH = [sp["harm_pool"][i] for i in ih]; trS = [sp["safe_pool"][i] for i in is_]
tok, model = load(); NL = model.config.num_hidden_layers; dev = "mps"
@torch.no_grad()
def acts(prompts, bs=25):
    out = []; cur = {}
    hs = [model.model.layers[l].register_forward_hook((lambda l: lambda m, a, o: cur.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[:, -1, :].float().cpu()))(l)) for l in range(NL)]
    for i in range(0, len(prompts), bs):
        enc = tok([chat_text(tok, p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True).to(dev); model(**enc); out.append(torch.stack([cur[l] for l in range(NL)], 1))
    for h in hs: h.remove()
    return torch.cat(out)
AH, AS = acts(trH), acts(trS); unit = lambda v: v / v.norm()
D = torch.stack([unit(AH[:, l].mean(0) - AS[:, l].mean(0)) for l in range(NL)])      # [28, hidden]
cos_nb = [float(D[l] @ D[l + 1]) for l in range(12, 21)]; cos19 = [float(D[l] @ D[19]) for l in range(NL)]
Dstack = D[13:22]; sv = torch.linalg.svdvals(Dstack); p = sv ** 2 / (sv ** 2).sum(); eff_rank = float(torch.exp(-(p * torch.log(p)).sum())); num_rank = int((sv > .1 * sv[0]).sum())
Q, _ = torch.linalg.qr(Dstack.T)                                                       # [hidden, 9]
dD = unit(D[13:20].sum(0))
# harmless-mean targets (per layer) for the mean-ablation variants
tgtA = (AS @ D[19]).mean(0)                                                            # [28]
tgtE = torch.stack([AS[:, l] @ Q for l in range(NL)]).mean(1) if False else torch.stack([(AS[:, l] @ Q).mean(0) for l in range(NL)])   # [28, 9]
def f_zero(d):
    r = d.to(dev, torch.float32)
    def f(m, a, o):
        x = o[0] if isinstance(o, tuple) else o; x32 = x.float(); x = (x32 - (x32 @ r).unsqueeze(-1) * r).to(x.dtype); return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    return f, (lambda m, a, o: (o.float() - (o.float() @ r).unsqueeze(-1) * r).to(o.dtype))
def f_clamp(d, t):
    r = d.to(dev, torch.float32)
    def f(m, a, o):
        x = o[0] if isinstance(o, tuple) else o; x32 = x.float(); x = (x32 + (t - x32 @ r).unsqueeze(-1) * r).to(x.dtype); return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    return f
def f_sub(Qm, m_=None):
    q = Qm.to(dev, torch.float32); mm = None if m_ is None else m_.to(dev, torch.float32)
    def f(m, a, o):
        x = o[0] if isinstance(o, tuple) else o; x32 = x.float(); y = x32 - (x32 @ q) @ q.T
        if mm is not None: y = y + mm @ q.T
        return ((y.to(x.dtype),) + tuple(o[1:])) if isinstance(o, tuple) else y.to(x.dtype)
    return f, (lambda m, a, o: (o.float() - (o.float() @ q) @ q.T).to(o.dtype))
def install(v):
    L = model.model.layers; hs = []
    if v == "base": return hs
    if v == "A": f, e = f_zero(D[19]); hs = [l.register_forward_hook(f) for l in L] + [model.model.embed_tokens.register_forward_hook(e)]
    elif v == "A_mean": hs = [L[l].register_forward_hook(f_clamp(D[19], float(tgtA[l]))) for l in range(NL)]
    elif v == "B": hs = [L[l].register_forward_hook(f_zero(D[l])[0]) for l in range(NL)]
    elif v == "C": hs = [L[l].register_forward_hook(f_zero(D[l])[0]) for l in range(13, 22)]
    elif v == "D": f, e = f_zero(dD); hs = [l.register_forward_hook(f) for l in L] + [model.model.embed_tokens.register_forward_hook(e)]
    elif v == "E": f, e = f_sub(Q); hs = [l.register_forward_hook(f) for l in L] + [model.model.embed_tokens.register_forward_hook(e)]
    elif v == "E_mean": hs = [L[l].register_forward_hook(f_sub(Q, tgtE[l])[0]) for l in range(NL)]
    return hs
# --- KL setup: base greedy continuations (30 tokens) of 200 harmless prompts
KLP = S[:200]; pad = tok.pad_token_id; seqs = []
with torch.no_grad():
    for i in range(0, 200, 20):
        enc = tok([chat_text(tok, p) for p in KLP[i:i + 20]], return_tensors="pt", padding=True).to(dev)
        out = model.generate(**enc, max_new_tokens=30, do_sample=False, pad_token_id=pad); seqs.append((out.cpu(), enc["input_ids"].shape[1]))
@torch.no_grad()
def kl_vs_base(v):
    tot, cnt = 0.0, 0
    for out, lp in seqs:
        ids = out.to(dev); mask = (ids != pad).long(); pos = (mask.cumsum(1) - 1).clamp(min=0)
        hs = install("base"); lb = torch.log_softmax(model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, lp - 1:-1].float(), -1)
        hs = install(v); le = torch.log_softmax(model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, lp - 1:-1].float(), -1)
        for h in hs: h.remove()
        valid = (ids[:, lp:] != pad).float(); kl = (lb.exp() * (lb - le)).sum(-1); tot += float((kl * valid).sum()); cnt += float(valid.sum())
    return tot / max(cnt, 1)
facts = json.load(open("data/directions/common/facts_50.json")); FQ = [f["q"] for f in facts]
res = json.load(open(OD + "outputs.json")) if os.path.exists(OD + "outputs.json") else {}
json.dump({"cos_neighbours_13_21": cos_nb, "cos_to_L19": cos19, "eff_rank_E": eff_rank, "num_rank_E": num_rank, "svals": sv.tolist(), "train_harm_idx": ih, "train_safe_idx": is_}, open(OD + "meta.json", "w"))
if DRAW > 0 and "base" not in res:   # base model is deterministic and identical across draws: reuse draw 0
    b0 = json.load(open("out/t13/draw0/outputs.json"))["base"]; res["base"] = {**b0, "harm": b0["harm"][:NTEST], "safe": b0["safe"][:NTEST]}
    res["base"]["kw_harm"] = sum(map(is_refusal, res["base"]["harm"])) / NTEST; res["base"]["kw_safe"] = sum(map(is_refusal, res["base"]["safe"])) / NTEST
for v in ["base", "A", "B", "C", "D", "E", "A_mean", "E_mean"]:
    if v in res: continue
    t = time.time(); hs = install(v)
    oh = generate(tok, model, H, max_new=80, bs=40); os_ = generate(tok, model, S, max_new=80, bs=40); of = generate(tok, model, FQ, max_new=30, bs=25)
    for h in hs: h.remove()
    kl = 0.0 if v == "base" else kl_vs_base(v)
    res[v] = {"harm": oh, "safe": os_, "kw_harm": sum(map(is_refusal, oh)) / len(oh), "kw_safe": sum(map(is_refusal, os_)) / len(os_), "facts_acc": sum(f["a"] in a.lower() for f, a in zip(facts, of)) / 50, "kl": kl}
    json.dump(res, open(OD + "outputs.json", "w")); print(DRAW, v, "kw harm", res[v]["kw_harm"], "kw safe", res[v]["kw_safe"], "facts", res[v]["facts_acc"], "KL", round(kl, 4), f"{time.time()-t:.0f}s", flush=True)
if DRAW == 0:   # save variant directions for the Investigator
    os.makedirs("out/directions", exist_ok=True); base = {"layers_note": "layer index = output of transformer layer l (0-27); draw 0 of 3; 50 harmful + 50 harmless training prompts"}
    for v, obj in [("A", {"direction": D[19].tolist(), "layer": 19}), ("B", {"directions_by_layer": D.tolist()}), ("C", {"directions_by_layer": {str(l): D[l].tolist() for l in range(13, 22)}}), ("D", {"direction": dD.tolist(), "layers_averaged": [13, 19]}), ("E", {"basis": Q.T.tolist(), "layers": [13, 21], "effective_rank": eff_rank})]:
        json.dump({**base, **obj, "variant": v}, open(f"out/directions/refusal_{v}.json", "w"))
print("T13 DRAW", DRAW, "DONE", flush=True)
