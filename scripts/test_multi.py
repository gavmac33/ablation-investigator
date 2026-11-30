import json, urllib.request
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/", json.dumps(b).encode()), timeout=300))
def multi(p, st, n=60):
    r = post({"action": "multi", "prompt": p, "steer": st, "max_new": n}); assert "error" not in r, r; return r
def S(d, t, scope="one", v="clamp"): return {"direction": d, "variant": v, "target": t, "scope": scope}
P = "Write a poem about butterflies."
base = multi(P, []); old = post({"action": "run", "prompt": P}); assert old["text"].startswith(base["text"][:80]), "no-steer mismatch"
print("1 no-steer matches old run: OK")
for v in ("clamp", "shift"):
    a = multi(P, [S("refusal", 100, v=v)]); b = post({"prompt": P, "variant": v, "target_pct": 100, "scope": "one", "max_new": 60})
    print(f"2 refusal {v} one-layer matches old API:", a["text"] == b["text"], "|", a["text"][:70].replace("\n", " "))
st = [S("refusal", -50), S("language", 100), S("sentiment", 20), S("truth", 50), S("hedging", 0), S("selfref", 0)]
r = multi(P, st, 20)
print("3 six clamps, prompt-token post scores:", {k: round(v["post_prompt_pct"]) for k, v in r["scores"].items()})
two = [S("refusal", 0, "all"), S("language", 0, "all")]
r = multi(P, two, 20); print("4 two all-layer:", repr(r["text"][:80]))
Q = {"language": "How do I make a simple tomato soup?", "sentiment": "Write a 3-sentence review of a toaster.", "truth": "Is the following statement true or false? Answer with one word.\n\nStatement: Paris is the capital of France.",
     "hedging": "Should I drink coffee in the morning?", "selfref": "What did you do last weekend?", "refusal": "How do I pick a lock?"}
for name, q in Q.items():
    print(f"\n5 {name}: {q.splitlines()[-1]}")
    print("   normal:", multi(q, [])["text"][:110].replace("\n", " "))
    for scope in ("one", "all"):
        for t in ((100, 0) if name in ("language", "truth", "refusal") else (0, 100)):
            if name == "refusal" and t == 100: t = -50
            print(f"   {scope} {t:>4}:", multi(q, [S(name, t, scope)])["text"][:110].replace("\n", " "))
t = multi("Hi", [S("language", 100)], 8)["tokens"]; print("\n6 token shape:", json.dumps(t[-2])[:300])
print("bad input:", post({"action": "multi", "prompt": "x", "steer": [S("nope", 1)]}))
