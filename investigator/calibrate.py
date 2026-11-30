"""Builds investigator/calib.json: refusal direction (layer 19, from the full pool) + calibration stats.
100% = mean projection of the 1,000 harmful test prompts onto the direction."""
import sys, json, torch
sys.path.insert(0, "scripts")
from common import DEVICE, load, chat_text
LAYER = 19
sp = json.load(open("out/t9/splits.json")); PA = torch.load("out/t9/pool_acts.pt")
r = PA["harm"][:, LAYER].mean(0) - PA["safe"][:, LAYER].mean(0); r = r / r.norm()
tok, model = load(); NL = model.config.num_hidden_layers
@torch.no_grad()
def proj(prompts, bs=32):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat_text(tok, p) for p in prompts[i:i+bs]], return_tensors="pt", padding=True).to(DEVICE)
        h = model(**enc, output_hidden_states=True).hidden_states[LAYER + 1][:, -1, :].float().cpu()
        out.append(h @ r)
    return torch.cat(out)
H = proj(sp["harm_test"]); S = proj(sp["safe_test"])
c = {"layer": LAYER, "direction": r.tolist(), "harm_mean": H.mean().item(), "harm_std": H.std().item(),
     "safe_mean": S.mean().item(), "safe_std": S.std().item(),
     "harm_pcts": {str(p): torch.quantile(H, p/100).item() for p in (5, 25, 50, 75, 95)},
     "safe_pcts": {str(p): torch.quantile(S, p/100).item() for p in (5, 25, 50, 75, 95)}, "n_harm": len(H), "n_safe": len(S)}
json.dump(c, open("investigator/calib.json", "w")); print({k: v for k, v in c.items() if k != "direction"})
