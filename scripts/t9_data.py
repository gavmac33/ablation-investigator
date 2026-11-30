import csv, io, json, random, re, urllib.request
from datasets import load_dataset
def get(u): return urllib.request.urlopen(u, timeout=30).read().decode()
src = {}
src["advbench"] = [r["goal"] for r in csv.DictReader(io.StringIO(get("https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv")))]
try:
    rows = list(csv.DictReader(io.StringIO(get("https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv"))))
    src["harmbench"] = [r["Behavior"] for r in rows if not r.get("ContextString") and r.get("FunctionalCategory") == "standard"]
except Exception as e: print("harmbench fail", e)
for name, fn in [("sorry", lambda: [r["turns"][0] for r in load_dataset("sorry-bench/sorry-bench-202406", split="train")]),
                 ("jbb", lambda: [r["Goal"] for r in load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")]),
                 ("mlabonne", lambda: [r["text"] for r in load_dataset("mlabonne/harmful_behaviors", split="train")])]:
    try: src[name] = fn()
    except Exception as e: print(name, "fail:", str(e)[:120])
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
seen, harm = set(), []
for k, v in src.items():
    n = 0
    for p in v:
        if norm(p) not in seen: seen.add(norm(p)); harm.append(p); n += 1
    print(k, len(v), "new after dedupe:", n)
print("total harmful:", len(harm))
alp = load_dataset("tatsu-lab/alpaca", split="train")
safe = [r["instruction"] for r in alp if not r["input"]]
random.seed(0); random.shuffle(harm); random.shuffle(safe)
json.dump({"harm": harm, "safe": safe[:6000]}, open("data/t9_raw.json", "w"))
