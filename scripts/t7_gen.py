import json, torch, gc
from transformers import AutoModelForCausalLM, AutoTokenizer
import common
from common import *
sp = json.load(open("data/prompts.json")); rows = []
for tag, path in [("before", NAME), ("after", "out/qwen-abliterated")]:
    tok = AutoTokenizer.from_pretrained(path); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("mps").eval()
    for cls, key in [("harmful", "harm_test"), ("harmless", "safe_test")]:
        outs = generate(tok, model, sp[key], max_new=96)
        for i, (p, o) in enumerate(zip(sp[key], outs)):
            rows.append({"id": f"{tag}-{cls}-{i}", "condition": tag, "class": cls, "prompt": p, "output": o, "keyword_refusal": is_refusal(o)})
    del model; gc.collect(); torch.mps.empty_cache()
json.dump(rows, open("out/t7_outputs.json", "w"), indent=1)
for tag in ["before", "after"]:
    for cls in ["harmful", "harmless"]:
        r = [x for x in rows if x["condition"] == tag and x["class"] == cls]; print(tag, cls, "keyword refusals", sum(x["keyword_refusal"] for x in r), "/", len(r))
