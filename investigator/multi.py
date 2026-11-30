"""Multi-knob support: load saved directions, steer several at once, per-token scores for every knob.
Scores use the same units as the rest of the app: percent, 0 = mean of the 'off' side, 100 = mean of the 'on' side, at the knob's own layer.
Scope 'all' uses the same unit vector at every layer, with the target placed on EACH layer's own 0..100 scale."""
import os, sys, json, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")); from common import DEVICE
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LABELS = {"refusal": ("Refusal", "harmless", "harmful"), "language": ("Reply in Spanish", "English", "Spanish"),
          "sentiment": ("Positive sentiment", "negative", "positive"), "truth": ("Truthfulness", "false statement", "true statement"),
          "hedging": ("Hedging", "plain question", "hedged-advice question"), "selfref": ("AI self-reference", "other question", "about the AI")}
PCTS = (5, 25, 50, 75, 95)

def load_knobs(calib):
    K = {}
    for name, (disp, off, on) in LABELS.items():
        d = json.load(open(os.path.join(ROOT, "out/directions", f"{name}.json")))
        a = torch.load(os.path.join(ROOT, "out/directions", name, "acts.pt"))   # {pos,neg}: [100, 28, hidden]
        if name == "refusal":   # keep the investigator's own layer-19 direction and 1,000-per-side calibration
            r = torch.tensor(calib["direction"]); r = r / r.norm(); layer = calib["layer"]
            pos, neg = calib["harm_mean"], calib["safe_mean"]; verdict = d["verdict"]
            mp, mn = (a["pos"] @ r).mean(0).tolist(), (a["neg"] @ r).mean(0).tolist(); mp[layer], mn[layer] = pos, neg
        else:
            r = torch.tensor(d["direction"]); layer = d["layer"]; pos, neg = d["pos_mean"], d["neg_mean"]; verdict = d["verdict"]
            mp, mn = d["pos_means_by_layer"], d["neg_means_by_layer"]
        sc = lambda raw: 100 * (raw - neg) / (pos - neg)
        if name == "refusal":
            bp = [sc(calib["harm_pcts"][str(p)]) for p in PCTS]; bn = [sc(calib["safe_pcts"][str(p)]) for p in PCTS]
            band_src = "1,000 prompts per side (investigator calibration)"
        else:   # prompts 50-99 were not used to build the direction
            q = torch.tensor([p / 100 for p in PCTS])
            bp = [sc(float(v)) for v in torch.quantile(a["pos"][50:, layer] @ r, q)]; bn = [sc(float(v)) for v in torch.quantile(a["neg"][50:, layer] @ r, q)]
            band_src = "50 held-out prompts per side"
        K[name] = {"r": r.float(), "layer": layer, "pos": pos, "neg": neg, "mp": mp, "mn": mn,
                   "meta": {"name": name, "display": disp, "off_label": off, "on_label": on, "layer": layer, "verdict": verdict,
                            "pos_mean_raw": pos, "neg_mean_raw": neg, "on_band": bp, "off_band": bn, "band_percentiles": list(PCTS),
                            "band_source": band_src, "true_zero": sc(0.0), "markers": d.get("markers")}}
    return K

def score(k, raw): return 100 * (raw - k["neg"]) / (k["pos"] - k["neg"])
def raw_at(k, pct, layer, scope):
    lo, hi = (k["neg"], k["pos"]) if scope == "one" else (k["mn"][layer], k["mp"][layer])
    return lo + pct / 100 * (hi - lo)

def parse(steer, K, n_layers):
    items, seen = [], set()
    for s in steer:
        name, variant, scope = s["direction"], s.get("variant", "clamp"), s.get("scope", "one")
        if name not in K: raise ValueError(f"unknown direction {name!r}")
        if name in seen: raise ValueError(f"direction {name!r} listed twice")
        if variant not in ("clamp", "shift") or scope not in ("one", "all"): raise ValueError("variant must be clamp|shift and scope one|all")
        pos = s.get("positions")
        if not (pos is None or pos in ("prompt", "reply") or (isinstance(pos, list) and pos and all(type(i) is int and i >= 0 for i in pos))):
            raise ValueError('positions must be omitted, "prompt", "reply", or a non-empty list of token indexes >= 0')
        seen.add(name)
        items.append({"name": name, "variant": variant, "scope": scope, "target": float(s["target"]), "positions": pos,
                      "layers": [K[name]["layer"]] if scope == "one" else list(range(n_layers))})
    return items

def selector(pos, u0, npr):
    """None, or a test on the ABSOLUTE position in the full sequence. List indexes are relative to the response's token list (which starts at u0)."""
    if pos is None: return None
    if pos == "prompt": return lambda p: p < npr
    if pos == "reply": return lambda p: p >= npr
    wanted = {u0 + i for i in pos}
    return lambda p: p in wanted

def layer_hook(rows):
    """rows: [(unit vector, is_clamp, value[, selector])]. At each token the rows that apply there are solved jointly, so each
    clamped projection lands exactly on target even when directions overlap: h' = h + R^T (R R^T)^-1 c,
    with c = target - R h (clamp) or the fixed delta (shift). Use a fresh hook for every generation (it counts positions)."""
    R = torch.stack([x[0] for x in rows]).float(); isc = [x[1] for x in rows]; vals = [x[2] for x in rows]
    sels = [x[3] if len(x) > 3 else None for x in rows]; cache = {}; at = [0]
    def parts(active):
        if active not in cache:
            j = list(active); A = R[j]
            cache[active] = (A.to(DEVICE), torch.linalg.inv(A @ A.T).to(DEVICE), torch.tensor([isc[i] for i in j]).to(DEVICE),
                             torch.tensor([vals[i] for i in j], dtype=torch.float32).to(DEVICE))
        return cache[active]
    def apply(h, active):
        A, Ginv, c_is, val = parts(active)
        c = torch.where(c_is, val - h @ A.T, val.expand(*h.shape[:-1], len(active)))
        return h + (c @ Ginv) @ A
    def f(m, i, o):
        x = o[0] if isinstance(o, tuple) else o; start = at[0]; n = x.shape[1]; at[0] += n
        groups = {}
        for t in range(n):
            active = tuple(k for k, sel in enumerate(sels) if sel is None or sel(start + t))
            if active: groups.setdefault(active, []).append(t)
        if not groups: return None
        h = x.float()
        if len(groups) == 1 and len(next(iter(groups.values()))) == n: y = apply(h, next(iter(groups))).to(x.dtype)
        else:
            y = x.clone()
            for active, ts in groups.items(): y[:, ts] = apply(h[:, ts], active).to(x.dtype)
        return (y,) + tuple(o[1:]) if isinstance(o, tuple) else y
    return f
