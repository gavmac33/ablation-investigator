---
title: Ablation Investigator
emoji: 🎛️
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Steer hidden directions inside Qwen2.5-1.5B, live
---

# Ablation Investigator

Turn up or down the directions inside **Qwen2.5-1.5B-Instruct** that control reply language, sentiment, truthfulness, hedging and AI self-reference, and watch the reply change.

In this hosted demo the **Refusal** knob is read-only: it shows where your prompt sits but can't be steered, and steering is switched off for prompts with a high refusal score. Both rules are applied on the server. **Known gap:** the score check misses some prompts the model would normally refuse, and the other knobs can override those refusals.

Runs on a free CPU, so each reply takes a while. Code, charts and write-up: see the GitHub repo.
