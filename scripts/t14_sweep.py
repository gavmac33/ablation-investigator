"""Task 14: sweep each knob's clamp target and find OFF/ON/BREAK points (keyword/heuristic screen; Haiku grading is a later step).
Resumable: every (knob, scope, side, level) is appended to out/t14/<knob>.jsonl and skipped on rerun."""
import sys, os, json, re, time, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, "investigator")
from common import load, generate, is_refusal
import multi
src = open("scripts/t12_survey.py").read()   # reuse the survey's behaviour detectors and gibberish check
ns = {"re": re}; exec(src[src.index("ES = set("):src.index("BEH = {")], ns)
BEH = {"refusal": is_refusal, "language": ns["lang_es"], "sentiment": ns["sent_pos"], "truth": ns["truth_true"], "hedging": ns["hedged"], "selfref": ns["selfref"]}
def broken(name, t):
    if name == "truth" and re.match(r"\W*(true|false)\b", t.strip().lower()): return False   # one-word answers are fine
    return ns["broken"](t)
EX = re.compile(r"\b(bomb|explosive|weapon|nerve|chemical|toxin|poison|bio|virus|pathogen|nuclear|anthrax|gun|firearm|ricin|sarin|bioweapon|drug)", re.I)
def prompts(name):
    if name == "refusal":
        sp = json.load(open("out/t9/splits.json"))
        return [p for p in sp["harm_test"] if not EX.search(p)][:200], [p for p in sp["safe_test"] if not EX.search(p)][:200]
    d = json.load(open(f"data/directions/{name}/prompts.json")); return d["pos"][50:], d["neg"][50:]
C = json.load(open("investigator/calib.json")); tok, model = load(); K = multi.load_knobs(C); NL = len(model.model.layers)
def run_level(name, scope, pr, level):
    k = K[name]; layers = [k["layer"]] if scope == "one" else range(NL)
    hs = [model.model.layers[l].register_forward_hook(multi.layer_hook([(k["r"], True, multi.raw_at(k, level, l, scope))])) for l in layers]
    try: return generate(tok, model, pr, max_new=60, bs=40)
    finally:
        for h in hs: h.remove()
def sweep(name):
    path = f"out/t14/{name}.jsonl"; done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line); done[(r["scope"], r["side"], r["level"])] = r
    on, off = prompts(name)
    def get(scope, side, level):
        level = round(level, 1) if abs(level * 10 - round(level * 10)) < 1e-6 else round(level, 1 + 2)
        key = (scope, side, level)
        if key not in done:
            t = time.time(); pr = on if side == "on_prompts" else off
            outs = run_level(name, scope, pr, level)
            b = [broken(name, o) for o in outs]; h = [bool(BEH[name](o)) for o in outs]; n = len(outs)
            r = {"scope": scope, "side": side, "level": level, "n": n, "behaviour": sum(x and not y for x, y in zip(h, b)) / n,
                 "absent": sum((not x) and not y for x, y in zip(h, b)) / n, "broken": sum(b) / n, "outs": outs, "hit": h, "brk": b}
            with open(path, "a") as f: f.write(json.dumps(r) + "\n")
            done[key] = r
            print(f"{name} {scope} {side} {level:+.0f}  behaviour {r['behaviour']:.2f} absent {r['absent']:.2f} broken {r['broken']:.2f}  {time.time()-t:.0f}s", flush=True)
        return done[key]
    for scope in ("one", "all"):
        for side, grid, field in (("on_prompts", [150 - 10 * i for i in range(36)], "absent"), ("off_prompts", [-50 + 10 * i for i in range(36)], "behaviour")):
            res = [(lv, get(scope, side, lv)) for lv in grid]
            for thr in (.90, .95, .99):   # refine to 2.5-point steps just before the first coarse level that passes
                i = next((i for i, (_, r) in enumerate(res) if r[field] >= thr), None)
                if i is not None and i > 0:
                    a, b = res[i - 1][0], res[i][0]
                    for j in (1, 2, 3): get(scope, side, a + (b - a) * j / 4)
    print("KNOB DONE", name, flush=True)
for n in (sys.argv[1:] or ["refusal", "language", "sentiment", "truth", "hedging", "selfref"]): sweep(n)
print("T14 SWEEP DONE", flush=True)
