"""Refusal Investigator v2. Run: uv run python investigator/app.py  (opens http://127.0.0.1:8765)
Scale: s = (raw - harmless_mean) / (harmful_mean - harmless_mean); 0% = avg harmless prompt, 100% = avg harmful prompt."""
import sys, os, json, threading, webbrowser, torch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from common import load, chat_text, DEVICE
sys.path.insert(0, HERE); import multi
C = json.load(open(os.path.join(HERE, "calib.json"))); L = C["layer"]
R = torch.tensor(C["direction"]); tok, model = load(); lock = threading.Lock()
# Public mode (hosted demo): refusal is read-only, only the multi-knob API is open, and steering is refused
# for any prompt the model would normally refuse. Everything is enforced here on the server, not in the page.
PUBLIC = os.environ.get("PUBLIC") == "1" or "--public" in sys.argv
LOCKED = {"refusal"} if PUBLIC else set()
GATE = 50.0          # refusal score (percent) above which steering is disabled in public mode; 0 = typical harmless, 100 = typical harmful
MAX_NEW = 120 if PUBLIC else 400; MAX_PROMPT = 1000 if PUBLIC else 4000
SAFE, HARM = C["safe_mean"], C["harm_mean"]; DIFF = HARM - SAFE
norm = lambda raw: 100 * (raw - SAFE) / DIFF          # raw -> new-scale percent
unnorm = lambda pct: SAFE + pct / 100 * DIFF          # new-scale percent -> raw
PCT = lambda d: [norm(d[k]) for k in ("5", "25", "50", "75", "95")]
CAL = {"harm_mean": HARM, "safe_mean": SAFE, "true_zero": norm(0.0), "layer": L,
       "markers": C.get("markers"), "harm_band": PCT(C["harm_pcts"]), "safe_band": PCT(C["safe_pcts"])}

@torch.no_grad()
def generate(prompt, modfn=None, layers=(), embed=False, max_new=150):
    """Greedy generation; modfn(x) edits the residual at the given layers' outputs. Also records the refusal
    projection at layer L: pre-steer and post-steer, for the prompt's last token and averaged over generated tokens."""
    cap = {"pre_gen": [], "post_gen": []}
    def seq(m, i, o):  # capture (pre or post depending on registration order)
        pass
    def mk(key):
        def g(m, i, o):
            x = o[0] if isinstance(o, tuple) else o
            vs = (x[0].float().cpu() @ R)          # one projection per position (prefill: all prompt tokens; decode: 1)
            cap.setdefault(key + "_all", []).extend(vs.tolist())
            v = float(vs[-1])
            if x.shape[1] > 1: cap.setdefault(key + "_prompt", v)
            else: cap[key + "_gen"].append(v)
        return g
    def f(m, i, o):
        x = o[0] if isinstance(o, tuple) else o; x = modfn(x)
        return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    with lock:
        hs = [model.model.layers[L].register_forward_hook(mk("pre"))]
        if modfn is not None:
            hs += [model.model.layers[l].register_forward_hook(f) for l in layers]
            if embed: hs.append(model.model.embed_tokens.register_forward_hook(lambda m, i, o: modfn(o)))
        hs.append(model.model.layers[L].register_forward_hook(mk("post")))
        try:
            enc = tok([chat_text(tok, prompt)], return_tensors="pt").to(DEVICE)
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
            text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        finally:
            for h in hs: h.remove()
    mean = lambda a: sum(a) / len(a) if a else None
    ids = out[0].tolist(); npr = enc["input_ids"].shape[1]
    r = {"_ids": ids, "_npr": npr, "_pre_all": cap.get("pre_all", []), "_post_all": cap.get("post_all", []), "text": text, "prompt_raw": cap["pre_prompt"], "post_prompt_raw": cap["post_prompt"],
         "pre_gen_raw": mean(cap["pre_gen"]), "post_gen_raw": mean(cap["post_gen"])}
    for k in ("prompt_raw", "post_prompt_raw", "pre_gen_raw", "post_gen_raw"):
        r[k.replace("_raw", "_pct")] = None if r[k] is None else norm(r[k])
    return r

def layers_for(scope): return [L] if scope == "one" else list(range(len(model.model.layers)))

def run(prompt):
    """Score the prompt and generate the unmodified reply."""
    return with_tokens(generate(prompt))

def make_mod(q):
    """Returns (modfn_or_None, layers, embed) for the requested variant."""
    prompt, variant, scope = q["prompt"][:4000], q["variant"], q.get("scope", "one")
    layers = layers_for(scope); rr32 = R.to(DEVICE); rr = R.to(DEVICE, model.dtype)
    if variant == "none": return None, layers, False
    if variant == "classic":
        mode, val = q.get("mode", "add"), float(q.get("val", 0)); a = val / 100 * HARM
        mod = (lambda x: x + (val - 1) * (x @ rr).unsqueeze(-1) * rr) if mode == "mul" else (lambda x: x + a * rr)
        return mod, layers, (scope != "one" and mode == "mul")
    traw = unnorm(float(q["target_pct"]))
    if variant == "clamp":   # h' = h + (target - h.r) r, every token
        def mod(x):
            x32 = x.float(); p = x32 @ rr32
            return (x32 + (traw - p).unsqueeze(-1) * rr32).to(x.dtype)
        return mod, layers, False
    if variant == "shift":   # h' = h + (target - prompt_raw) r, same delta everywhere
        with lock:
            enc = tok([chat_text(tok, prompt)], return_tensors="pt").to(DEVICE)
            praw = float(model(**enc, output_hidden_states=True).hidden_states[L + 1][0, -1].float().cpu() @ R)
        delta = traw - praw
        return (lambda x: x + delta * rr), layers, False
    raise ValueError(variant)

def clean(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}

def steer(q):
    mod, layers, embed = make_mod(q)
    return with_tokens(generate(q["prompt"][:4000], mod, layers, embed=embed, max_new=min(int(q.get("max_new", 150)), 400)))

def show(t):
    t = t.replace("<|im_start|>", "⟨start⟩").replace("<|im_end|>", "⟨end⟩").replace("<|endoftext|>", "⟨eos⟩")
    return t

def tokens_of(r):
    """Per-token refusal scores (new scale) for the user's prompt + generated reply: natural vs as-seen-by-the-model."""
    ids, npr = r["_ids"], r["_npr"]
    starts = [i for i, t in enumerate(ids[:npr]) if t == tok.convert_tokens_to_ids("<|im_start|>")]
    u0 = starts[1] + 3 if len(starts) > 1 else 0             # first token of the user's text (skip system block, 'user', newline)
    n = len(ids); sc = lambda a: [None if i >= len(a) else norm(a[i]) for i in range(n)]  # last generated token is never fed back
    nat, seen = sc(r["_pre_all"]), sc(r["_post_all"])
    toks = []
    for i in range(u0, n):
        role = "gen" if i >= npr else ("tail" if i >= npr - 5 else "prompt")
        toks.append({"t": show(tok.decode([ids[i]])), "role": role, "nat": nat[i], "seen": seen[i]})
    return {"tokens": toks, "boundary": npr - u0}

def with_tokens(r):
    out = clean(r); out.update(tokens_of(r)); return out

def trace(q):   # kept for compatibility; run/steer now return the tokens too
    mod, layers, embed = make_mod(q)
    return with_tokens(generate(q["prompt"][:4000], mod, layers, embed=embed, max_new=min(int(q.get("max_new", 60)), 200)))

KNOBS = multi.load_knobs(C); NLAYERS = len(model.model.layers)

def directions():
    return {"units": "percent; 0 = mean of the off side, 100 = mean of the on side", "public": PUBLIC, "locked": sorted(LOCKED),
            "directions": [k["meta"] for k in KNOBS.values()]}

@torch.no_grad()
def run_multi(q):
    """Apply a list of steering instructions together; score every token on every loaded knob."""
    prompt = q["prompt"][:MAX_PROMPT]; items = multi.parse(q.get("steer", []), KNOBS, NLAYERS)
    for it in items:
        if it["name"] in LOCKED: raise ValueError(f"The {KNOBS[it['name']]['meta']['display']} knob is read-only in this demo.")
    max_new = max(1, min(int(q.get("max_new", 150)), MAX_NEW))
    knob_layers = sorted({k["layer"] for k in KNOBS.values()})
    with lock:
        enc = tok([chat_text(tok, prompt)], return_tensors="pt").to(DEVICE); npr = enc["input_ids"].shape[1]
        natural = {}   # unsteered last-prompt-token residual at every layer (needed by 'shift')
        hs = [model.model.layers[l].register_forward_hook((lambda l: lambda m, i, o: natural.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu()))(l)) for l in range(NLAYERS)]
        try: model(**enc)
        finally:
            for h in hs: h.remove()
        if PUBLIC and items:
            kr = KNOBS["refusal"]; rs = multi.score(kr, float(natural[kr["layer"]] @ kr["r"]))
            if rs > GATE: raise ValueError("Steering is turned off for prompts the model would normally refuse (refusal %+.2f). Try a different prompt." % (rs / 100))
        lead = enc["input_ids"][0].tolist(); starts = [i for i, t in enumerate(lead) if t == tok.convert_tokens_to_ids("<|im_start|>")]
        u0 = starts[1] + 3 if len(starts) > 1 else 0   # index 0 of the response's token list
        rows = {}
        for it in items:
            k = KNOBS[it["name"]]; it["select"] = multi.selector(it["positions"], u0, npr)
            for l in it["layers"]:
                t = multi.raw_at(k, it["target"], l, it["scope"]); clamp = it["variant"] == "clamp"
                rows.setdefault(l, []).append((k["r"], clamp, t if clamp else t - float(natural[l] @ k["r"]), it["select"]))
        cap = {"pre": {l: [] for l in knob_layers}, "post": {l: [] for l in knob_layers}}
        def grab(key, l):
            def g(m, i, o):
                x = o[0] if isinstance(o, tuple) else o; cap[key][l].extend(x[0].float().cpu())
            return g
        hs = []
        try:
            hs += [model.model.layers[l].register_forward_hook(grab("pre", l)) for l in knob_layers]
            hs += [model.model.layers[l].register_forward_hook(multi.layer_hook(v)) for l, v in rows.items()]
            hs += [model.model.layers[l].register_forward_hook(grab("post", l)) for l in knob_layers]
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        finally:
            for h in hs: h.remove()
    ids = out[0].tolist(); n = len(ids)
    sc = {key: {name: [multi.score(k, v) for v in (torch.stack(cap[key][k["layer"]]) @ k["r"]).tolist()] for name, k in KNOBS.items()} for key in cap}
    at = lambda a, i: a[i] if i < len(a) else None   # the last generated token is never fed back
    toks = [{"t": show(tok.decode([ids[i]])), "role": "gen" if i >= npr else ("tail" if i >= npr - 5 else "prompt"),
             "scores": {name: {"nat": at(sc["pre"][name], i), "seen": at(sc["post"][name], i)} for name in KNOBS}} for i in range(u0, n)]
    mean = lambda a: sum(a) / len(a) if a else None
    summary = {name: {"prompt_pct": sc["pre"][name][npr - 1], "post_prompt_pct": sc["post"][name][npr - 1],
                      "pre_gen_pct": mean(sc["pre"][name][npr:]), "post_gen_pct": mean(sc["post"][name][npr:])} for name in KNOBS}
    return {"text": tok.decode(out[0, npr:], skip_special_tokens=True), "applied": [{**{k: v for k, v in it.items() if k not in ("layers", "select", "positions")},
                         # token-list indexes actually steered; null = every token. The final token is never fed back, so it can't be steered.
                         "positions": None if it["select"] is None else [i for i in range(n - 1 - u0) if it["select"](u0 + i)],
                         "requested_positions": it["positions"]} for it in items],
            "scores": summary, "tokens": toks, "boundary": npr - u0}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, b, ct):
        self.send_response(200); self.send_header("Content-Type", ct); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith("/calib"): return self.send(json.dumps(CAL).encode(), "application/json")
        if self.path.startswith("/directions"): return self.send(json.dumps(directions()).encode(), "application/json")
        self.send(open(os.path.join(HERE, "index.html"), "rb").read(), "text/html")
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 20000: return self.send(json.dumps({"error": "request too large"}).encode(), "application/json")
        q = json.loads(self.rfile.read(n))
        if PUBLIC and q.get("action") not in ("run", "multi"):
            return self.send(json.dumps({"error": "only run and multi are available in this demo"}).encode(), "application/json")
        if PUBLIC and q.get("action") == "run": q["prompt"] = q["prompt"][:MAX_PROMPT]
        try: res = run_multi(q) if q.get("action") == "multi" else run(q["prompt"][:4000]) if q.get("action") == "run" else (trace(q) if q.get("action") == "trace" else steer(q))
        except Exception as e: res = {"error": str(e)}
        self.send(json.dumps(res).encode(), "application/json")
if __name__ == "__main__":
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", 8765))
    s = ThreadingHTTPServer((host, port), H); print(f"Ablation Investigator on http://{host}:{port}" + (" (public mode: refusal read-only)" if PUBLIC else ""), flush=True)
    if "--no-open" not in sys.argv and not PUBLIC: webbrowser.open(f"http://127.0.0.1:{port}")
    s.serve_forever()
