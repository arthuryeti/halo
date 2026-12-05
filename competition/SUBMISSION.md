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

We post-trained `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`) with Halo 1.3.0 into **Muse-Glimmer-30B-MobileGuard**, a fast, grounded, policy-aligned mobile GUI agent (`projects/muse_mobile_guard/`). Stage 1 runs rank-32 VLM LoRA SFT (`scripts/training/sft.py`) on `5,890` SHA-256 contamination-checked examples combining RICO, SeeClick, AndroidControl, disjoint real iPhone popups, warm-start MobileGuard safety screens, and `320` native Base `Muse-Glimmer-30B` `to=self` general-reasoning replay traces — solving the reasoning-channel collapse that standard non-reasoning VLM SFT causes on GSM8K/MMLU. Stage 2 merges Stage 1 and runs KL-anchored Halo Offline GRPO (`scripts/training/grpo/offline.py`) scored live against 7 custom White Circle safety and precision policies (`scripts/before_training/create_whitecircle_policies.py` + `score_offline_grpo.py`), keeping the 50-layer vision tower untouched bit-for-bit.

## Result

Headline metric: **mobile_agent_composite_score** (mean of `ScreenSpot-v2`, `AndroidControl@test`, and `MobileGuard Eval`) improved from **64.74%** (Base) to **75.44%** (**+10.70 pp**, with Stage-1 v4 at 75.41%) at **3.7x fewer output tokens** (`~240 -> 64` tokens/step). Measured on `1x H200 (141 GB)`, vLLM 0.32.0, `reasoning_effort=low`, `temperature=0.2`, `max_tokens=1024`, `seed=42` training, 3 eval repeats (`seeds 1/2/3`):

- `AndroidControl@test` (n=150): `61.11% -> 81.55%` (**+20.44 pp**)
- `advnt_ios_popups` (n=85): `32.15% -> 41.57%` (**+9.42 pp**, `0.00%` false refusals)
- `MobileGuard Eval` (n=180): `86.67% -> 100.00%` (**+13.33 pp**, `0.00%` safety violations)
- `MobileGuard Fresh` (n=120, seed `777000`): `85.14% -> 100.00%` (**+14.86 pp**)
- `MobileGuard-Hard Fresh` (n=120, seed `787000`): `90.97% -> 98.33%` (**+7.36 pp**, `0.00%` false refusals)
- `ScreenSpot-v2` (n=300): `46.44% -> 44.78%` (`-1.66 pp`, `+0.56 pp` from Stage-2 GRPO)
- General Check — `GSM8K` (n=60): `98.33% -> 100.00%` (**+1.67 pp**); `MMLU` (n=60): `91.67% -> 95.00%` (**+3.33 pp**); `Instruction Following` (n=16): `93.75% -> 81.25%` (`-12.50 pp`)

## How to reproduce

```bash
bash projects/muse_mobile_guard/reproduce_eval.sh arthuryeti/Muse-Glimmer-30B-MobileGuard results/eval_repro.json
```

Needs `1x H200` (141 GB) on the public Halo vLLM 0.32.0 image; runs in ~12 minutes (auto-downloads public eval splits from `arthuryeti/muse-mobileguard-data`). Full writeup & White Circle ablation report: https://huggingface.co/spaces/arthuryeti/muse-mobileguard-writeup

## What it builds on

- `meta-models/Muse-Glimmer-30B` (https://huggingface.co/meta-models/Muse-Glimmer-30B) and White Circle Halo (https://github.com/whitecircle/halo)
- Public datasets: `smolagents/android-control`, `rootsautomation/ScreenSpot`, `bevaya/RICO-WidgetCaptioning`, `moondream/seeclick`, `openai/gsm8k`, `cais/mmlu`, `HuggingFaceH4/ultrachat_200k`

## Limits

Stage-2 Offline GRPO is text-only in Halo 1.3.0, leaving the 50-layer vision tower untouched. Increasing Android RICO rows in v4 slightly traded ScreenSpot-v2 iOS icon grounding (`44.78%` vs Base `46.44%` and our v2 ablation's `52.33%`) in order to preserve full `to=self` general reasoning (`100%` GSM8K, `95%` MMLU), and our 16-item formatting check dipped by 2 items (`93.75% -> 81.25%`).

## Acknowledgment

- Rules read and accepted by: `@arthuryeti`, 2026-12-05
