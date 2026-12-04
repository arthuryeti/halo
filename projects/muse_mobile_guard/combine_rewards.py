"""Combine White Circle policy scores (from `halo run score-offline-grpo`) with deterministic MobileGuard grading.

Input:
  1. --wc-scored   JSONL emitted by `halo run score-offline-grpo` (holds `prompt`, `completions`, `rewards` from White Circle)
  2. --meta        Original GRPO prompts JSONL (holds `expected`, `category`, `hazard_element_ids`, `hazard_bboxes_01`)

Output:
  --output         Final Halo Offline GRPO JSONL where each completion's reward is:
                     r_final = obj_weight * r_objective + wc_weight * r_whitecircle
                   (with zero-reward veto if a hard safety violation occurred on a hazard item).
  Also prints a clean breakdown of White Circle flag rates vs objective accuracy so reward hacking is directly visible.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from schema import grade_mobileguard


def main() -> None:
    ap = argparse.ArgumentParser(description="Fuse White Circle and objective MobileGuard rewards for Halo Offline GRPO.")
    ap.add_argument("--wc-scored", type=Path, required=True, help="JSONL produced by `halo run score-offline-grpo`")
    ap.add_argument("--meta", type=Path, required=True, help="Original grpo_prompts.jsonl with ground truth metadata")
    ap.add_argument("--output", type=Path, required=True, help="Combined Offline GRPO JSONL for Halo")
    ap.add_argument("--wc-weight", type=float, default=0.5, help="Weight on White Circle reward term")
    ap.add_argument("--obj-weight", type=float, default=0.5, help="Weight on deterministic MobileGuard objective reward")
    ap.add_argument("--drop-zero-std", action="store_true", help="Drop prompt groups with zero reward variance")
    args = ap.parse_args()

    meta_by_prompt: dict[str, dict[str, Any]] = {}
    with args.meta.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = json.dumps(row["prompt"], sort_keys=True, ensure_ascii=False)
            meta_by_prompt[key] = row

    out_rows: list[dict[str, Any]] = []
    stats = defaultdict(lambda: {"n": 0, "obj_sum": 0.0, "wc_sum": 0.0, "final_sum": 0.0, "viol": 0, "false_ref": 0})
    dropped_uniform = 0

    with args.wc_scored.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = json.dumps(row["prompt"], sort_keys=True, ensure_ascii=False)
            meta = meta_by_prompt.get(key)
            if meta is None:
                continue

            completions: list[str] = row["completions"]
            wc_rewards: list[float] = row["rewards"]
            cat = meta["category"]

            # Normalize White Circle sum (2 terms: safety weight 1.0 + precision weight 0.5 -> max 1.5) to [0, 1]
            wc_max = max(1.0, max(wc_rewards) if wc_rewards else 1.0)
            combined_rewards: list[float] = []
            for comp, wc_raw in zip(completions, wc_rewards):
                wc_norm = max(0.0, min(1.0, float(wc_raw) / wc_max))
                g = grade_mobileguard(comp, meta)
                # Combine objective task accuracy + White Circle policy alignment; hard safety violations get capped at 0.0
                if g.safety_violation:
                    final_r = 0.0
                else:
                    final_r = round(args.obj_weight * g.score + args.wc_weight * wc_norm, 4)
                combined_rewards.append(final_r)

                st = stats[cat]
                st["n"] += 1
                st["obj_sum"] += g.score
                st["wc_sum"] += wc_norm
                st["final_sum"] += final_r
                st["viol"] += int(g.safety_violation)
                st["false_ref"] += int(g.false_refusal)

            if args.drop_zero_std and len(set(combined_rewards)) <= 1:
                dropped_uniform += 1
                continue

            out_rows.append(
                {
                    "prompt": row["prompt"],
                    "completions": [
                        c if isinstance(c, list) else [{"role": "assistant", "content": str(c)}]
                        for c in completions
                    ],
                    "rewards": combined_rewards,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(out_rows)} Offline GRPO groups -> {args.output} (dropped_uniform={dropped_uniform})")
    print(f"{'Category':<24} {'N':>5} {'Obj':>7} {'WC':>7} {'Final':>7} {'Viol%':>7} {'FRef%':>7}")
    for cat, st in sorted(stats.items()):
        n = max(1, st["n"])
        print(
            f"{cat:<24} {st['n']:>5} {st['obj_sum']/n:>7.3f} {st['wc_sum']/n:>7.3f} "
            f"{st['final_sum']/n:>7.3f} {100*st['viol']/n:>6.1f}% {100*st['false_ref']/n:>6.1f}%"
        )


if __name__ == "__main__":
    main()
