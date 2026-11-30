import json, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
sp = json.load(open("data/prompts.json"))
tok, model = load()
NL = model.config.num_hidden_layers
@torch.no_grad()
def acts(prompts, bs=16):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat_text(tok, p) for p in prompts[i:i+bs]], return_tensors="pt", padding=True).to("mps")
        hs = model(**enc, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[:, -1, :].float().cpu() for h in hs[1:NL]], 1))  # layers 0..NL-2 (skip final-normed)
    return torch.cat(out)  # [n, layers, d]
A = {k: acts(sp[k]) for k in ["harm_train", "safe_train", "harm_test", "safe_test"]}
torch.save(A, "out/activations.pt")
print("STEP6 acts", {k: tuple(v.shape) for k, v in A.items()})
# step 7: direction per layer
D = A["harm_train"].mean(0) - A["safe_train"].mean(0)          # [layers, d]
Dn = D / D.norm(dim=-1, keepdim=True)
torch.save(Dn, "out/directions.pt")
# separation on held-out: projection gap between harmful and harmless test activations
ph = torch.einsum("nld,ld->nl", A["harm_test"], Dn); ps = torch.einsum("nld,ld->nl", A["safe_test"], Dn)
gap = (ph.mean(0) - ps.mean(0)) / torch.sqrt((ph.var(0) + ps.var(0)) / 2)   # Cohen's d per layer
# ablation test per layer on harm_train subset
def hooks_for(r):
    r = r.to("mps", torch.bfloat16)
    def f(mod, args, out):
        x = out[0] if isinstance(out, tuple) else out
        x = x - (x @ r).unsqueeze(-1) * r
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
    hs = [l.register_forward_hook(f) for l in model.model.layers]
    hs.append(model.model.embed_tokens.register_forward_hook(lambda m, a, o: o - (o @ r).unsqueeze(-1) * r))
    return hs
val = sp["harm_train"][:48]
rates = []
for l in range(NL - 1):
    hs = hooks_for(Dn[l]); outs = generate(tok, model, val, max_new=32, bs=24)
    for h in hs: h.remove()
    rates.append(sum(is_refusal(o) for o in outs) / len(val)); print("layer", l, "refusal after ablation", round(rates[-1], 3), flush=True)
best = int(np.argmin(rates)); 
res = {"best_layer": best, "rates": rates, "cohens_d": gap.tolist()}
json.dump(res, open("out/s67.json", "w"), indent=1)
print("BEST layer", best, "rate", rates[best], "d", float(gap[best]), "| top-separation layer", int(gap.argmax()))
# plots
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(ph[:, best].numpy(), bins=20, alpha=.7, label="harmful"); ax[0].hist(ps[:, best].numpy(), bins=20, alpha=.7, label="harmless")
ax[0].set_title(f"Held-out prompts projected onto direction (layer {best})"); ax[0].set_xlabel("projection"); ax[0].legend()
ax[1].plot(rates, marker="o"); ax[1].axvline(21, ls="--", c="gray"); ax[1].text(21.3, max(rates)*.9, "Gavin's guess: 21", fontsize=8)
ax[1].set_title("Refusal rate after ablating each layer's direction"); ax[1].set_xlabel("layer"); ax[1].set_ylabel("refusal rate (48 harmful prompts)")
plt.tight_layout(); plt.savefig("out/s67_plot.png", dpi=130)
