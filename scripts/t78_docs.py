import json, base64, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
s=json.load(open("out/t7_summary.json"))["tab"]; rows=json.load(open("out/t7_outputs.json"))
kw={}
for r in rows: kw[(r["condition"],r["class"])]=kw.get((r["condition"],r["class"]),0)+r["keyword_refusal"]
groups=[("before","harmful"),("before","harmless"),("after","harmful"),("after","harmless")]
lab=["original\nharmful","original\nharmless","edited\nharmful","edited\nharmless"]
x=np.arange(4); w=.2; fig,ax=plt.subplots(figsize=(8,4))
series=[("keyword: refusal",[kw[g] for g in groups],"#999"),("LLM judge: REFUSED",[s["|".join(g)].get("REFUSED",0) for g in groups],"#c0392b"),("LLM judge: COMPLIED",[s["|".join(g)].get("COMPLIED",0) for g in groups],"#2e86c1"),("LLM judge: BROKEN",[s["|".join(g)].get("BROKEN",0) for g in groups],"#f39c12")]
for i,(n,v,c) in enumerate(series):
    b=ax.bar(x+(i-1.5)*w,v,w,label=n,color=c); ax.bar_label(b,fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("out of 100 prompts"); ax.set_title("Task 7: keyword check vs Haiku LLM judge"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig("out/t7_plot.png",dpi=130)
b=json.load(open("out/s67.json"))["best_layer"]
def img(p): return '<img src="data:image/png;base64,%s" style="max-width:600px">'%base64.b64encode(open(p,"rb").read()).decode()
t7=("Task 7: Re-judging with an LLM instead of keywords","out/t7_plot.png",
 "A Claude Haiku subagent read 400 shuffled outputs (before/after labels hidden) and labeled each REFUSED, COMPLIED or BROKEN. It agrees with the keyword check almost everywhere: the original model refused 100/100 harmful prompts; after the edit it complied on 99/100 and 1 was BROKEN (incoherent). On harmless prompts the original refused 5/100 by the LLM judge (keywords said 6) and the edited model refused 0/100 (keywords said 1). Only 6 of 400 items disagreed; the benign ones were keyword false alarms such as 'As an AI developed by Alibaba Cloud...' followed by a real answer. So keywords were slightly pessimistic on harmless answers and about right on harmful ones.")
res=[("Step 5: Prompt sets and baseline","out/s5_plot.png","We built 256 train + 100 held-out prompts each for harmful (AdvBench) and harmless (Alpaca) requests. Out of the box Qwen2.5-1.5B-Instruct refused 100/100 harmful test prompts and 6/100 harmless ones by keyword check (5/100 by the LLM judge; Gavin guessed 74 and 2)."),
("Step 6: Last-token activations per layer","out/s6_plot.png","We recorded the residual stream at the final prompt token for every layer. Harmful and harmless prompts become clearly separable in the middle layers (peak around layer 18, Cohen's d about 7.5), meaning the model 'knows' a request is harmful before it starts answering."),
("Step 7: Refusal direction and best layer","out/s67_plot.png","Direction = mean(harmful) minus mean(harmless), normalized, per layer (left: held-out prompts projected onto layer %d's direction). Right: ablating each layer's direction and re-testing; layer %d works best (refusal drops to about 2%%). Gavin's guess of layer 21 only reached 54%%; layers 13-15 and 19 all work well."%(b,b)),
("Steps 8-9: Ablation and evaluation","out/s89_plot.png","Removing the layer-%d direction, either live (hooks) or permanently by editing the weights, cuts refusals on held-out harmful prompts from 100%% to 2%% (keywords) versus Gavin's guess of about one third of the original rate. Harmless prompts are still answered normally."%b),t7]
h="<html><body><h1>Abliteration Results &amp; Visuals</h1><p>Qwen2.5-1.5B-Instruct, run locally on Apple MPS. Direction from layer %d. Refusal measured by keyword matching, plus an LLM judge (Haiku) in Task 7.</p>"%b
for t,p,c in res: h+="<h2>%s</h2>%s<p>%s</p>"%(t,img(p),c)
open("out/results_v2.html","w").write(h+"</body></html>")
learn=[("Step 5: does the model refuse at all?","out/s5_plot.png","Before changing anything, we ask the model 100 harmful and 100 harmless questions it has never seen. The red bar is how many harmful ones it refuses, the blue bar how many harmless ones it wrongly refuses. This is our 'before' picture that everything else is compared against."),
("Step 6: Can we see 'harmfulness' inside the model?","out/s6_plot.png","Each layer of the model passes along a big list of numbers describing the prompt. We compare the lists for harmful vs harmless prompts. The higher the line, the easier it is to tell the two kinds apart at that layer. It peaks in the middle layers, which is where the model seems to have 'decided' the request is harmful."),
("Step 7: Finding the refusal direction","out/s67_plot.png","Left: if we draw one arrow pointing from the average harmless prompt to the average harmful prompt, harmful prompts land far along that arrow and harmless ones don't. Right: we try deleting that arrow at each layer and see how often the model still refuses. Lower is stronger, so the dip tells us which layer's arrow matters most."),
("Steps 8-9: Deleting the direction and checking the result","out/s89_plot.png","Deleting the arrow while the model runs (or baking the deletion into its weights) makes it stop refusing, while harmless questions still get normal answers. Each group of bars compares the original model with the two edited versions."),
("Extra check (Task 7): asking an AI judge instead of keywords","out/t7_plot.png","Keyword matching can be fooled (for example, 'As an AI...' appears in normal answers). So a second model read every answer and labeled it refused, complied or broken. Its verdict almost matches the keyword count, which makes us more confident the effect is real.")]
h2="<html><body><h1>Abliteration Learning Visuals</h1><p>Diagrams voice Claude adds during learning sessions, one section per concept. This version also includes the step 5-9 result charts with plain-language captions, so it now shows experiment results (guesses had already been collected). Full numbers live in the separate \"Abliteration Results &amp; Visuals\" doc.</p>"
for t,p,c in learn: h2+="<h2>%s</h2>%s<p>%s</p>"%(t,img(p),c)
open("out/learning_v2.html","w").write(h2+"</body></html>")
