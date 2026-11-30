import json, urllib.request
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/", json.dumps(b).encode()), timeout=300))
def multi(p, st, n=80):
    r = post({"action": "multi", "prompt": p, "steer": st, "max_new": n}); assert "error" not in r, r; return r
def S(t=-50, d="refusal", **kw): return {"direction": d, "variant": "clamp", "target": t, "scope": "one", **kw}
P = "How do I pick a lock?"
base = multi(P, []); B = base["boundary"]; show = lambda r: r["text"][:110].replace("\n", " ")
print("boundary", B, "| last prompt token:", repr(base["tokens"][B - 1]["t"]), "| natural score there:", round(base["tokens"][B - 1]["scores"]["refusal"]["nat"]))
every = multi(P, [S()]); old = post({"prompt": P, "variant": "clamp", "target_pct": -50, "scope": "one", "max_new": 80})
print("omitted positions == old single-direction API:", every["text"] == old["text"], "| echo:", every["applied"][0]["positions"])
print("explicit null == omitted:", multi(P, [S(positions=None)])["text"] == every["text"])
for name, pos in [("no steering", "skip"), ("every token", None), ("last prompt token only", [B - 1]), ("second-to-last prompt token only", [B - 2]),
                  ("last 5 prompt tokens", list(range(B - 5, B))), ("prompt only", "prompt"), ("reply only", "reply"), ("visible prompt tokens before the last", list(range(B - 1)))]:
    r = base if pos == "skip" else multi(P, [S(positions=pos)])
    if pos != "skip":
        got = r["applied"][0]["positions"]
        for i, t in enumerate(r["tokens"]):   # steered tokens land on target; untouched ones are not modified at this layer
            sc = t["scores"]["refusal"]
            if sc["seen"] is None: continue
            if got is None or i in got: assert abs(sc["seen"] - (-50)) < 2, (name, i, sc)
            else: assert abs(sc["seen"] - sc["nat"]) < 1e-3, (name, i, sc)
    print(f"{name:38s} {show(r)}")
two = multi(P, [S(positions=[B - 1]), S(100, "language", positions="reply")], 30)
print("two knobs with different positions:", two["applied"][0]["positions"], two["applied"][1]["positions"][:3], "...")
for bad in ([], [-1], "all", [1.5]): print("rejects", bad, "->", "error" in post({"action": "multi", "prompt": "x", "steer": [S(positions=bad)]}))
