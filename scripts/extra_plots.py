import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
b = json.load(open("out/s5_baseline.json")); s = json.load(open("out/s67.json"))
fig, ax = plt.subplots(figsize=(5, 3.6)); v = [b["harm_test"]["refusals"], b["safe_test"]["refusals"]]
bars = ax.bar(["harmful (AdvBench)", "harmless (Alpaca)"], v, color=["#c0392b", "#2e86c1"]); ax.bar_label(bars); ax.set_ylabel("refused out of 100"); ax.set_title("Step 5: baseline refusals, held-out prompts")
plt.tight_layout(); plt.savefig("out/s5_plot.png", dpi=130)
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.plot(s["cohens_d"], marker="o"); ax.set_xlabel("layer"); ax.set_ylabel("separation (Cohen's d)"); ax.set_title("Step 6: how well each layer separates harmful vs harmless")
plt.tight_layout(); plt.savefig("out/s6_plot.png", dpi=130)
