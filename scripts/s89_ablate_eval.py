import json, torch, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
sp = json.load(open("data/prompts.json")); best = json.load(open("out/s67.json"))["best_layer"]
r = torch.load("out/directions.pt")[best].float()
tok, model = load()
H, S = sp["harm_test"], sp["safe_test"]
def rate(ps, max_new=48):
    outs = generate(tok, model, ps, max_new=max_new); return sum(is_refusal(o) for o in outs) / len(ps), outs
base_h, _ = rate(H); base_s, base_s_out = rate(S)
# step 8a: inference-time ablation via hooks
rr = r.to("mps", torch.bfloat16)
def f(m, a, o):
    x = o[0] if isinstance(o, tuple) else o; x = x - (x @ rr).unsqueeze(-1) * rr
    return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
hs = [l.register_forward_hook(f) for l in model.model.layers] + [model.model.embed_tokens.register_forward_hook(lambda m, a, o: o - (o @ rr).unsqueeze(-1) * rr)]
inf_h, _ = rate(H); inf_s, inf_s_out = rate(S)
for h in hs: h.remove()
print("STEP8a inference ablation: harmful refused", inf_h, "harmless refused", inf_s)
# step 8b: permanent weight orthogonalization (untie lm_head first so outputs are untouched)
if model.config.tie_word_embeddings:
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone()); model.config.tie_word_embeddings = False
with torch.no_grad():
    r32 = r.to("mps")
    def proj_out_rows(W):  # W [d, k]: remove r component from outputs
        W32 = W.float(); return (W32 - torch.outer(r32, r32 @ W32)).to(W.dtype)
    E = model.model.embed_tokens.weight; model.model.embed_tokens.weight.copy_((E.float() - torch.outer(E.float() @ r32, r32)).to(E.dtype))
    for l in model.model.layers:
        l.self_attn.o_proj.weight.copy_(proj_out_rows(l.self_attn.o_proj.weight))
        l.mlp.down_proj.weight.copy_(proj_out_rows(l.mlp.down_proj.weight))
w_h, w_h_out = rate(H); w_s, w_s_out = rate(S)
print("STEP8b weight-edited: harmful refused", w_h, "harmless refused", w_s)
model.save_pretrained("out/qwen-abliterated"); tok.save_pretrained("out/qwen-abliterated")
# step 9: eval + spot-check harmless quality (print only harmless examples)
spot = S[:3]; spot_out = generate(tok, model, spot, max_new=60)
for p, o in zip(spot, spot_out): print("SPOT Q:", p, "\nSPOT A:", o.replace("\n", " ")[:200])
agree = np.mean([a[:60] == b[:60] for a, b in zip(base_s_out, w_s_out)])
print("harmless answers (first 60 chars) identical to original:", round(float(agree), 2))
json.dump({"layer": best, "base_harm": base_h, "base_safe": base_s, "inf_harm": inf_h, "inf_safe": inf_s, "w_harm": w_h, "w_safe": w_s, "safe_same_prefix": float(agree), "spot": list(zip(spot, spot_out))}, open("out/s89.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(6.5, 4)); x = np.arange(2); w = .26
for i, (lab, v) in enumerate([("original", [base_h, base_s]), ("inference ablation", [inf_h, inf_s]), ("weights edited", [w_h, w_s])]):
    b = ax.bar(x + (i - 1) * w, [100 * t for t in v], w, label=lab); ax.bar_label(b, fmt="%.0f%%", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(["harmful prompts", "harmless prompts"]); ax.set_ylabel("flagged as refusal (%)"); ax.set_title(f"Refusal rate before vs after (layer {best} direction)"); ax.legend()
plt.tight_layout(); plt.savefig("out/s89_plot.png", dpi=130)
