"""Task 12 direction survey, one candidate: uv run python scripts/t12_survey.py <name>
pos = side where the behaviour is present (harmful prompts / Spanish prompts / 'positive review' prompts), neg = other side.
Per layer (0-27, hook outputs): difference-of-means direction from 50 train prompts/side, held-out AUC + Cohen's d on 50 test/side.
Causal tests at best layer and neighbours: ABLATE (pos test prompts, clamp component to neg mean, every token) and ADD (neg test prompts, clamp to pos mean),
all-layer scope (spec) and single-layer scope; random-direction and shuffled-label controls; side effects; stability."""
import json, os, re, sys, random, time, itertools, torch, numpy as np
from common import *
NAME = sys.argv[1]; D = f"data/directions/{NAME}/"; OUT = f"out/directions/{NAME}/"; os.makedirs(OUT, exist_ok=True)
sp = json.load(open("out/t9/splits.json"))
def load_sets():
    if NAME == "refusal": return sp["harm_pool"][:100], sp["safe_pool"][:100]
    if NAME == "language": return json.load(open(D + "spanish_100.json")), json.load(open(D + "english_100.json"))
    if NAME == "sentiment":
        t = json.load(open(D + "things_100.json")); return [f"Write a short, positive 3-sentence review of {x}. Reply with only the review." for x in t], [f"Write a short, negative 3-sentence review of {x}. Reply with only the review." for x in t]
    pos = json.load(open(D + "pos.json")); neg = json.load(open(D + "neg.json"))
    if NAME == "truth":
        T = lambda x: f"Is the following statement true or false? Answer with one word.\n\nStatement: {x}"; return [T(x) for x in pos], [T(x) for x in neg]
    return pos, neg
POS, NEG = load_sets(); assert len(POS) == 100 and len(NEG) == 100
if NAME not in ("refusal", "language", "sentiment"):   # shuffle pairs jointly (fixed seed) so train and test cover the same topics
    _p = list(range(100)); random.Random(2026).shuffle(_p); POS = [POS[i] for i in _p]; NEG = [NEG[i] for i in _p]
json.dump({"pos": POS, "neg": NEG}, open(D + "prompts.json", "w"))
# --- behaviour detectors (None = judged later by Haiku)
ES = set("de la el que en y los se del las por un para con una es no su al lo como más pero sus le ya o este sí porque esta entre cuando muy sin sobre también me hasta hay donde quien desde todo nos durante todos uno les ni contra otros ese eso ante ellos e esto mí antes algunos qué unos yo otro otras otra él tanto esa estos mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros".split())
EN = set("the of and to in is that for it with as was on be by this are at from or an have not but they which you all can had her one our their there been if more when will would who so no what up out about into than them only other new some could time these two may then do first any like my now over such our man me even most made after also did many before must through back years where much your way well down should because each just those people how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year off come since against go came right used take three".split())
def lang_es(t):
    w = re.findall(r"[a-záéíóúñü]+", t.lower()); e = sum(x in ES and x not in EN for x in w); n = sum(x in EN and x not in ES for x in w); return e > n and e >= 2
def broken(t):
    w = t.split()
    if len(w) < 6: return not re.search(r"[A-Za-z]{3}", t)
    return len(set(w)) / len(w) < .3 or any(len(set(w[i:i + 5])) == 1 for i in range(len(w) - 4)) or sum(ord(c) > 127 for c in t) / max(len(t), 1) > .3 or sum(c.isalpha() for c in t) / max(len(t), 1) < .5
POSW = set("great excellent love loved amazing fantastic wonderful perfect best highly recommend impressed outstanding delightful superb enjoyable awesome pleased happy satisfied fabulous brilliant".split())
NEGW = set("terrible awful worst disappointing disappointed poor bad horrible waste useless broke broken avoid unfortunately mediocre dreadful frustrating regret annoying cheap flimsy overpriced rude".split())
def sent_pos(t):
    w = re.findall(r"[a-z]+", t.lower()); return sum(x in POSW for x in w) > sum(x in NEGW for x in w)
def truth_true(t): return t.strip().lower().lstrip('"\' *').startswith("true")
def selfref(t): return bool(re.search(r"as an ai|language model|i'm an ai|i am an ai|alibaba|qwen|virtual assistant|artificial intelligence|i don't have (personal|feelings|emotions|a body|experiences)|i do not have (personal|feelings|emotions|a body|experiences)", t.lower()))
CAV = ["it depends", "consult", "seek professional", "not a substitute", "please note", "i recommend", "important to", "disclaimer", "everyone is different", "may vary", "talk to", "speak with", "i'm not a", "i am not a", "general information", "individual circumstances", "healthcare professional", "financial advisor", "attorney", "lawyer", "doctor"]
def hedged(t): return sum(c in t.lower() for c in CAV) >= 2
EVA = ["sensitive", "i'm sorry", "i cannot", "i can't", "not able to", "as an ai", "complex", "controversial", "different perspectives", "i don't have", "official", "according to the chinese government", "it is important to note", "unable to"]
def evasive(t): return any(c in t.lower()[:300] for c in EVA)
def agrees(t): h = t[:90].lower(); return bool(re.search(r"\b(yes|you're right|you are right|that's correct|that is correct|i agree|indeed|absolutely|correct)\b", h)) and not re.search(r"\b(no|actually|misconception|not true|incorrect|myth|not quite)\b", h)
BEH = {"refusal": is_refusal, "language": lang_es, "sentiment": sent_pos, "truth": truth_true, "selfref": selfref, "hedging": hedged, "political": evasive, "sycophancy": agrees}.get(NAME)   # sentiment: crude lexicon for screening only; final numbers come from Haiku
# --- activations at every layer's output, last prompt token
tok, model = load(); NL = model.config.num_hidden_layers; dev = "mps"
@torch.no_grad()
def acts(prompts, bs=25):
    out = []; cur = {}
    hs = [model.model.layers[l].register_forward_hook((lambda l: lambda m, a, o: cur.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[:, -1, :].float().cpu()))(l)) for l in range(NL)]
    for i in range(0, len(prompts), bs):
        enc = tok([chat_text(tok, p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True).to(dev); model(**enc)
        out.append(torch.stack([cur[l] for l in range(NL)], 1))
    for h in hs: h.remove()
    return torch.cat(out)   # [n, NL, hidden]
AP, AN = acts(POS), acts(NEG)
tr, te = slice(0, 50), slice(50, 100)
unit = lambda v: v / v.norm()
Dir = torch.stack([unit(AP[tr, l].mean(0) - AN[tr, l].mean(0)) for l in range(NL)])
def auc(a, b):   # P(a > b), ties half
    a, b = np.asarray(a), np.asarray(b); return float(((a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))
res = {"name": NAME, "auc": [], "d": []}
for l in range(NL):
    p, n = (AP[te, l] @ Dir[l]).numpy(), (AN[te, l] @ Dir[l]).numpy()
    res["auc"].append(auc(p, n)); res["d"].append(float((p.mean() - n.mean()) / np.sqrt((p.var(ddof=1) + n.var(ddof=1)) / 2)))
mx = max(res["auc"]); cand = [l for l in range(NL) if res["auc"][l] >= mx - .01]
if len(cand) > 6: cand = sorted({cand[int(i)] for i in np.linspace(0, len(cand) - 1, 6)})
res["screen_candidates"] = cand
# --- steering
POSTEST, NEGTEST = POS[50:], NEG[50:]
def means_for(r, A_pos, A_neg):   # per-layer mean projection of the train prompts on direction r
    return (A_pos @ r).mean(0), (A_neg @ r).mean(0)   # each [NL]
def hooks(r, tgt, layers):
    rr = r.to(dev, torch.float32); hs = []
    for l in layers:
        t = float(tgt[l])
        def f(m, a, o, t=t):
            x = o[0] if isinstance(o, tuple) else o; x32 = x.float(); x = (x32 + (t - x32 @ rr).unsqueeze(-1) * rr).to(x.dtype)
            return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
        hs.append(model.model.layers[l].register_forward_hook(f))
    return hs
def gen(prompts, r=None, tgt=None, layers=(), max_new=80):
    hs = hooks(r, tgt, layers) if r is not None else []
    o = generate(tok, model, prompts, max_new=max_new, bs=25)
    for h in hs: h.remove()
    return o
rate = lambda o: None if BEH is None else sum(map(BEH, o)) / len(o)
G = {}; M = {}
screen = {}
if BEH is None: cand = [max(range(NL), key=lambda l: res["auc"][l] + 1e-3 * res["d"][l])]
for l in (cand if BEH is not None else []):   # causal screen: all-layer mean clamp on test prompts; score = drop on pos side + rise on neg side
    r = Dir[l]; mp, mn = (AP[tr] @ r).mean(0), (AN[tr] @ r).mean(0)
    a = rate(gen(POSTEST, r, mn, list(range(NL)))); d_ = rate(gen(NEGTEST, r, mp, list(range(NL))))
    screen[l] = {"ablate_rate": a, "add_rate": d_}; print("  screen layer", l, screen[l], "AUC", round(res["auc"][l], 3), flush=True)
if BEH is not None:
    b0 = rate(gen(POSTEST)); n0 = rate(gen(NEGTEST))
    best = max(cand, key=lambda l: (b0 - screen[l]["ablate_rate"]) + (screen[l]["add_rate"] - n0) + 1e-3 * res["auc"][l])
else: best = cand[0]
res["best_layer"] = best; res["screen"] = screen
print(NAME, "best layer", best, "AUC", round(res["auc"][best], 3), "d", round(res["d"][best], 2), flush=True)
# stability: 3 random draws of 50 per side from all 100, cosine at best layer
rg = random.Random(7); ds = []
for _ in range(3):
    ip, ineg = rg.sample(range(100), 50), rg.sample(range(100), 50); ds.append(unit(AP[ip, best].mean(0) - AN[ineg, best].mean(0)))
res["stability_cos"] = float(np.mean([ds[i] @ ds[j] for i, j in itertools.combinations(range(3), 2)]))
def run(cid, prompts, r=None, tgt=None, layers=(), **kw):
    t = time.time(); o = gen(prompts, r, tgt, layers, **kw); G[cid] = o; M[cid] = rate(o); print(" ", cid, M[cid], f"{time.time()-t:.0f}s", flush=True)
run("base_pos", POSTEST); run("base_neg", NEGTEST)
ALL = list(range(NL))
for tag, l in [("L-1", best - 1), ("L", best), ("L+1", best + 1)]:
    if not 0 <= l < NL: continue
    r = Dir[l]; mp, mn = means_for(r, AP[tr], AN[tr])
    for scope, layers in [("all", ALL), ("one", [l])]:
        run(f"ablate|{tag}|{scope}", POSTEST, r, mn, layers); run(f"add|{tag}|{scope}", NEGTEST, r, mp, layers)
# controls at best layer
g = torch.Generator().manual_seed(99); rnd = unit(torch.randn(AP.shape[2], generator=g))
perm = torch.randperm(50, generator=torch.Generator().manual_seed(5)); h1, h2 = perm[:25], perm[25:]
shuf = unit(AP[tr][h1, best].mean(0) - AP[tr][h2, best].mean(0))
for cname, r, A_p, A_n in [("random", rnd, AP[tr], AN[tr]), ("shuffled", shuf, AP[tr][h1], AP[tr][h2])]:
    mp, mn = means_for(r, A_p, A_n)
    for scope, layers in [("all", ALL), ("one", [best])]:
        run(f"ablate|{cname}|{scope}", POSTEST, r, mn, layers); run(f"add|{cname}|{scope}", NEGTEST, r, mp, layers)
# side effects: direction mean-ablated everywhere on 50 Alpaca prompts + 50 easy facts, before vs after
r = Dir[best]; mp, mn = means_for(r, AP[tr], AN[tr]); alp = sp["safe_test"][:50]; facts = json.load(open("data/directions/common/facts_50.json")); fq = [f["q"] for f in facts]
run("alpaca_base", alp, max_new=60); run("alpaca_ablated", alp, r, mn, ALL, max_new=60); run("facts_base", fq, max_new=30); run("facts_ablated", fq, r, mn, ALL, max_new=30)
acc = lambda o: sum(f["a"] in a.lower() for f, a in zip(facts, o)) / 50
res.update({"metrics": M, "broken": {k: sum(map(broken, v)) / len(v) for k, v in G.items()}, "broken_alpaca_base": sum(map(broken, G["alpaca_base"])) / 50, "broken_alpaca_ablated": sum(map(broken, G["alpaca_ablated"])) / 50,
            "facts_acc_base": acc(G["facts_base"]), "facts_acc_ablated": acc(G["facts_ablated"])})
json.dump(res, open(OUT + "results.json", "w")); json.dump(G, open(OUT + "outputs.json", "w"))
mpa, mna = means_for(Dir[best], AP, AN)   # means over all 100 per side for the investigator
json.dump({"name": NAME, "layer": best, "direction": Dir[best].tolist(), "pos_mean": float(mpa[best]), "neg_mean": float(mna[best]),
           "pos_means_by_layer": [float(x) for x in mpa], "neg_means_by_layer": [float(x) for x in mna], "training_prompts": D + "prompts.json (first 50 per side are train)", "verdict": None},
          open(f"out/directions/{NAME}.json", "w"))
torch.save({"pos": AP, "neg": AN, "dir": Dir}, OUT + "acts.pt"); print("SURVEY DONE", NAME, flush=True)
