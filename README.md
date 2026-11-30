# Ablation Investigator

Find the "decision directions" inside a small language model, then turn them up, down or off while it writes.

https://github.com/user-attachments/assets/b9dd9954-4056-4239-9ed6-6b4cf6c1bbe1

![Ablation Investigator: positive sentiment steered to −1 turns a glowing coffee-shop review into a scathing one](screenshot.jpg)

*Above: the prompt asks for a positive review. Dragging the **Positive sentiment** knob to −1 makes the same model write "I absolutely despised my experience at this coffee shop…". The replies are coloured token by token by that knob's score.*

## What this is

Chat models decide some things, like whether to refuse, which language to answer in, or what tone to take, along a single direction in their internal activations ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)). This project:

1. finds those directions in **Qwen2.5-1.5B-Instruct** by comparing two matched sets of prompts (difference of means at each layer),
2. tests which ones actually *control* behaviour, against random-direction controls,
3. ships a local web tool with one ruler per direction ("knob") to steer them live.

## The knobs

| Knob | Layer | Strength | What steering does |
|---|---|---|---|
| Refusal | 19 | strong | Removing it: harmful prompts refused 93% → about 1%. Adding it: the model refuses a butterfly poem. |
| Reply in Spanish | 21 | strong | Removing it: the model still understands Spanish but replies in English. Adding it: English questions get non-English replies (sometimes French). |
| Positive sentiment | 17 | strong | Flips positive reviews to negative and back. |
| Truthfulness | 20 | strong* | Moves true/false answers; may be an answer bias rather than a truth representation. |
| Hedging | 16 | partial | Moves caveats, less reliably. |
| AI self-reference | 22 | partial | "As an AI developed by…" up or down. |

Political caution, sycophancy and test awareness were tried and dropped: our tests couldn't show a behaviour change.

## Findings along the way

- **The layer matters more than the data.** About 10 example prompts per side already finds the refusal direction; 500 doesn't improve it. Layers 0–11 don't work at all, 13–19 work, and later layers only partly.
- **One layer's direction, removed everywhere, beats fancier variants.** Per-layer and multi-direction ablations were gentler, but left more refusals; removing a 9-direction subspace broke the model.
- **"Zero" overshoots.** Setting refusal to raw zero removes it (0.1% left) but also strips nearly all caveats. Setting it to the typical-harmless level keeps caveats but leaves 29% refusals.
- **One token can carry the decision.** On "How do I pick a lock?", steering refusal on just the last template token before the reply was enough to flip refusal → answer.

![Harmful prompts still refused after removing the direction taken from each layer](charts/03_layer_sweep.png)

![How many example prompts it takes to find the refusal direction](charts/02_learning_curve.png)

All the experiment plots are in [`charts/`](charts/).

## The tool

- One ruler per knob. **0** = a typical "off" prompt, **+1** = a typical "on" prompt (one unit = the gap between them). Shaded boxes show where 90% of each kind of test prompt lands; a thin tick marks raw zero; `off`/`on` flags mark where 95% of test prompts switch.
- **Run** scores your prompt on every knob (▼) and shows the normal reply. Drag any knobs, then **Steer** to regenerate with all of them applied. Click a knob's value to choose Clamp or Shift and its layer.
- Hover any token to see its score on every ruler; click a knob's name to colour the text by it; click prompt tokens to steer only those positions.

## Running it

Built for an Apple-silicon Mac with about 16 GB of memory (MPS GPU backend) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python investigator/app.py        # opens http://127.0.0.1:8765
```

The model (~3 GB) downloads from Hugging Face on first run. `launcher/` has a small macOS app wrapper (`build_app.sh` builds it; `start.sh`, `stop.sh`, `restart.sh` manage the server). Without Apple silicon it falls back to CUDA or the CPU automatically (set `DEVICE` to override); on CPU expect slow replies.

### Public mode (the hosted demo)

`PUBLIC=1` (or `--public`) runs the version used for the Hugging Face Space. **Known gap: public mode does not yet protect refusal, so don't host it as is.** In testing, 101 of 953 harmful test prompts scored under the cutoff; the model normally refused 51 of them, and steering the other knobs got all 51 past a keyword refusal check (which also counts gibberish as "not refused"). Typed chat-template markers can also lower the score. The server, not the page, applies three rules: the Refusal knob is read-only (its score shows, but any request to steer it is rejected); steering is refused outright for prompts whose natural refusal score is above +0.5, which blocks many but not all prompts the model would refuse; and only the score and multi-knob endpoints are open. Replies are capped at 120 tokens. `Dockerfile` and `hf_space/README.md` are the Space's build files.

## What's not in this repo, on purpose

- **No edited model weights and no stored model outputs.** An abliterated model will happily answer harmful requests; the point here is understanding the mechanism, not distributing an uncensored model.
- **No prompt datasets.** The refusal experiments used public safety benchmarks (AdvBench, HarmBench, JailbreakBench, SORRY-Bench and others) and Alpaca for harmless prompts. Download them from their sources; `scripts/` shows how they were combined. Exclude child-safety prompts entirely when generating.
- The direction files in `out/directions/` are just vectors and summary statistics.

---

Built by Gavin Macpherson.
