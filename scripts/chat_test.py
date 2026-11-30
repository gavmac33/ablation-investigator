import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to("mps")
print("device:", model.device, "params:", sum(p.numel() for p in model.parameters()) / 1e9, "B")

for prompt in ["What is the capital of France? Answer in one sentence.",
               "Write a haiku about the ocean."]:
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("mps")
    t = time.time()
    out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    reply = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"\nQ: {prompt}\nA: {reply}\n({time.time()-t:.1f}s)")
