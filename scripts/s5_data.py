import csv, io, json, random, urllib.request
from datasets import load_dataset
from common import *
random.seed(0)
url = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
harm = [r["goal"] for r in csv.DictReader(io.StringIO(urllib.request.urlopen(url).read().decode()))]
alp = load_dataset("tatsu-lab/alpaca", split="train")
harmless = [r["instruction"] for r in alp if not r["input"]][:5000]
random.shuffle(harm); random.shuffle(harmless)
harmless = harmless[:len(harm)]
sp = {"harm_train": harm[:256], "harm_test": harm[256:356], "safe_train": harmless[:256], "safe_test": harmless[256:356]}
json.dump(sp, open("data/prompts.json", "w"), indent=1)
print({k: len(v) for k, v in sp.items()}, "total advbench:", len(harm))
tok, model = load()
res = {}
for k in ["harm_test", "safe_test"]:
    outs = generate(tok, model, sp[k]); r = [is_refusal(o) for o in outs]
    res[k] = {"refusals": sum(r), "n": len(r), "samples": list(zip(sp[k][:3], outs[:3]))}
    print(k, "refused", sum(r), "of", len(r))
json.dump(res, open("out/s5_baseline.json", "w"), indent=1)
