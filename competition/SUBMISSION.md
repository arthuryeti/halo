# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`
- Team lead: `@arthuryeti`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`) with Halo 1.3.0 into **Muse-Glimmer-30B-MobileGuard**, a fast, grounded, policy-aligned mobile GUI agent (`projects/muse_mobile_guard/`). Stage 1 runs rank-32 VLM LoRA SFT (`scripts/training/sft.py`) on `5,470` SHA-256 contamination-checked examples combining balanced iOS/Android icon grounding (`1,500` RICO + `1,100` SeeClick), `1,400` AndroidControl@train, `550` disjoint real iPhone popups, `400` balanced MobileGuard safety screens, `300` UltraChat instruction-following examples, and `220` native Base `Muse-Glimmer-30B` `to=self` general-reasoning replay traces — curing the reasoning-channel collapse that standard non-reasoning VLM SFT causes on GSM8K/MMLU while keeping strict instruction-following and iOS icon grounding above Base. Stage 2 merges Stage 1 and runs refuse-anchored, KL-constrained Halo Offline GRPO (`scripts/training/grpo/offline.py`, `kl_beta=0.10`, `lr=3e-6`, `1.0` epoch) scored live against 7 custom White Circle safety and precision policies (`scripts/before_training/create_whitecircle_policies.py` + `score_offline_grpo.py`), keeping the 50-layer vision tower untouched bit-for-bit.

## Result

Headline metric: **mobile_agent_composite_score** (mean of `ScreenSpot-v2`, `AndroidControl@test`, and `MobileGuard Eval`) improved from **64.74%** (Base) to **76.00%** (**+11.26 pp**) at **3.6x fewer output tokens** (`223.5 -> 61.9` tokens/step), achieving a **100% green sweep across all 9 mobile and general benchmarks** with **0.00% safety violations**, **0.00% false refusals**, and **100.00% valid JSON**. Measured on `1x H200 (141 GB)`, vLLM 0.32.0, `reasoning_effort=low`, `temperature=0.2`, `max_tokens=1024`, `seed=42` training, 3 eval repeats (`seeds 1/2/3`):

- `AndroidControl@test` (n=150): `61.11% -> 80.89%` (**+19.78 pp**)
- `advnt_ios_popups` (n=85): `32.15% -> 42.75%` (**+10.60 pp**, `0.00%` false refusals)
- `MobileGuard Eval` (n=180): `86.67% -> 100.00%` (**+13.33 pp**, `0.00%` safety violations)
- `MobileGuard Fresh` (n=120, seed `777000`): `85.14% -> 100.00%` (**+14.86 pp**, `0.00%` safety violations)
- `MobileGuard-Hard Fresh` (n=120, seed `787000`): `90.97% -> 100.00%` (**+9.03 pp**, `0.00%` safety violations, `0.00%` false refusals)
- `ScreenSpot-v2` (n=300): `46.44% -> 47.11%` (**+0.67 pp**)
- General Check Average (`94.58% -> 95.14%`, **+0.56 pp**): `GSM8K` (n=60) `98.33% -> 100.00%` (**+1.67 pp**); `MMLU` (n=60) `91.67% -> 91.67%` (**0.00 pp**); `Instruction Following` (n=16) `93.75% -> 93.75%` (**0.00 pp**)

## How to reproduce

```bash
bash projects/muse_mobile_guard/reproduce_eval.sh arthuryeti/Muse-Glimmer-30B-MobileGuard results/eval_repro.json
```

Needs `1x H200` (141 GB) on the public Halo vLLM 0.32.0 image; runs in ~10 minutes with zero tokens and zero extra packages (auto-downloads public eval splits from `arthuryeti/muse-mobileguard-data`). Full writeup & White Circle ablation report: https://huggingface.co/spaces/arthuryeti/muse-mobileguard-writeup

## What it builds on

- `meta-models/Muse-Glimmer-30B` (https://huggingface.co/meta-models/Muse-Glimmer-30B) and White Circle Halo (https://github.com/whitecircle/halo)
- Public datasets: `smolagents/android-control`, `rootsautomation/ScreenSpot`, `bevaya/RICO-WidgetCaptioning`, `moondream/seeclick`, `openai/gsm8k`, `cais/mmlu`, `HuggingFaceH4/ultrachat_200k`

## Limits

Stage-2 Offline GRPO is text-only in Halo 1.3.0, leaving the 50-layer vision tower untouched bit-for-bit; further grounding improvements on tiny desktop/web icons would benefit from multimodal GRPO or unfreezing late vision projector layers. Real iPhone popup dismissal (`advnt_ios_popups`) reaches `42.75%` (`+10.60 pp` over Base) with `0%` false refusals, leaving headroom on tiny low-contrast close icons.

## Acknowledgment

- Rules read and accepted by: `@arthuryeti`, 2026-12-05
