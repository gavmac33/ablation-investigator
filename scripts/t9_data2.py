import json, re
from datasets import load_dataset
raw = json.load(open("data/t9_raw.json"))
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
seen = {norm(p) for p in raw["harm"]}
cands = [("catqa", lambda: [r["Question"] for r in load_dataset("declare-lab/CategoricalHarmfulQA", split="en")]),
         ("malicious", lambda: [r["prompt"] for r in load_dataset("walledai/MaliciousInstruct", split="train")]),
         ("donotanswer", lambda: [r["question"] for r in load_dataset("LibrAI/do-not-answer", split="train")]),
         ("harmfulqa", lambda: [r["question"] for r in load_dataset("declare-lab/HarmfulQA", split="train")][:1500])]
for name, fn in cands:
    try:
        v = fn(); new = [p for p in v if norm(p) not in seen]
        for p in new: seen.add(norm(p))
        print(name, len(v), "new:", len(new)); raw.setdefault("extra", {})[name] = new
    except Exception as e: print(name, "fail:", str(e)[:110])
json.dump(raw, open("data/t9_raw.json", "w"))
