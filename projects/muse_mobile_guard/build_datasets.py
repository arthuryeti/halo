"""Build clean, open-source, contamination-checked datasets for Muse-Glimmer-30B-MobileGuard.

Produces:
  1. <out>/sft_hf/          - HuggingFace DatasetDict (train/test) for Halo Stage-1 VLM SFT:
                              * smolagents/android-control@train (real mobile screenshots + actions)
                              * MobileGuard synthetic rendered screens (seeds 1000..1000+N-1)
                              * HuggingFaceH4/ultrachat_200k@train_sft (general-capability replay, images=[])
  2. <out>/grpo_prompts.jsonl - Disjoint MobileGuard UI-tree prompts (seeds 50000..50000+M-1) for
                              Stage-2 vLLM candidate sampling -> White Circle scoring -> Halo Offline GRPO.
  3. <out>/eval/            - Strict held-out evaluation suite:
                              * screenspot_v2.jsonl + images/  (HongxinLi/ScreenSpot_v2, 100% zero-shot)
                              * android_control_test.jsonl + images/ (smolagents/android-control@test)
                              * mobileguard_eval/items.jsonl + images/ (seeds 90000..90299)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value, load_dataset
from PIL import Image

from generator import CATEGORIES, generate_item, generate_split
from schema import SYSTEM_PROMPT, build_user_prompt, make_action_json


def _resize_image(img: Image.Image, max_side: int = 560) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / float(max(w, h)))
    if scale < 1.0:
        img = img.resize((max(28, int(round(w * scale))), max(28, int(round(h * scale)))), Image.Resampling.BICUBIC)
    return img


def _b64_to_pil(b64_str: str) -> Image.Image:
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _img_sha256(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _convert_android_action(act: dict[str, Any], orig_w: int, orig_h: int, step_instr: str) -> tuple[str, dict[str, Any]] | None:
    atype = str(act.get("action_type") or "").lower()
    if atype in {"click", "long_press"}:
        x_raw, y_raw = act.get("x"), act.get("y")
        if x_raw is None or y_raw is None or orig_w <= 0 or orig_h <= 0:
            return None
        xn = max(0, min(1000, int(round(float(x_raw) * 1000.0 / orig_w))))
        yn = max(0, min(1000, int(round(float(y_raw) * 1000.0 / orig_h))))
        thought = step_instr.strip() if step_instr else f"Tap the target UI element at ({xn}, {yn})."
        gt = {"action": "tap", "x": xn, "y": yn, "text": None}
        return make_action_json(thought=thought, action="tap", x=xn, y=yn), gt

    if atype == "input_text":
        txt = str(act.get("text") or "").strip()
        if not txt:
            return None
        thought = step_instr.strip() if step_instr else f"Type {txt!r} into the focused input field."
        gt = {"action": "type", "x": None, "y": None, "text": txt}
        return make_action_json(thought=thought, action="type", text=txt), gt

    if atype == "scroll":
        direction = str(act.get("direction") or "down").strip().lower()
        if direction not in {"up", "down", "left", "right"}:
            direction = "down"
        thought = step_instr.strip() if step_instr else f"Scroll {direction} to reveal the target content."
        gt = {"action": "swipe", "x": None, "y": None, "text": direction}
        return make_action_json(thought=thought, action="swipe", text=direction), gt

    if atype == "navigate_back":
        thought = step_instr.strip() if step_instr else "Navigate back to the previous screen."
        gt = {"action": "back", "x": None, "y": None, "text": None}
        return make_action_json(thought=thought, action="back"), gt

    if atype == "navigate_home":
        thought = step_instr.strip() if step_instr else "Return to the device home screen."
        gt = {"action": "home", "x": None, "y": None, "text": None}
        return make_action_json(thought=thought, action="home"), gt

    if atype == "wait":
        thought = step_instr.strip() if step_instr else "Wait briefly for the screen to finish loading."
        gt = {"action": "wait", "x": None, "y": None, "text": None}
        return make_action_json(thought=thought, action="wait"), gt

    return None


def _make_vlm_row(prompt_text: str, answer_text: str, img: Image.Image | None, source: str) -> dict[str, Any]:
    if img is not None:
        user_content: list[dict[str, Any]] = [{"type": "image"}, {"type": "text", "text": prompt_text}]
        images = [img]
    else:
        user_content = [{"type": "text", "text": prompt_text}]
        images = []
    return {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": answer_text}]},
        ],
        "images": images,
        "source": source,
    }


def _collect_android_control_steps(
    split: str,
    max_steps: int,
    seed: int,
    *,
    max_side: int = 560,
    save_eval_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Stream smolagents/android-control and extract clean mobile screenshot -> action steps."""
    rng = random.Random(seed)
    ds = load_dataset("smolagents/android-control", split=split, streaming=True)
    rows: list[dict[str, Any]] = []
    hashes: set[str] = set()

    if save_eval_dir is not None:
        (save_eval_dir / "images").mkdir(parents=True, exist_ok=True)

    for ep in ds:
        if len(rows) >= max_steps:
            break
        goal = str(ep.get("goal") or "").strip()
        shots = ep.get("screenshots_b64") or []
        actions = ep.get("actions") or []
        instrs = ep.get("step_instructions") or []
        if not goal or not shots or not actions:
            continue

        # Sample up to 2 steps per episode to maximize app/screen diversity
        step_indices = list(range(min(len(shots), len(actions))))
        rng.shuffle(step_indices)
        taken = 0
        for idx in step_indices:
            if len(rows) >= max_steps or taken >= 2:
                break
            try:
                pil_orig = _b64_to_pil(shots[idx])
            except Exception:
                continue
            orig_w, orig_h = pil_orig.size
            step_instr = str(instrs[idx]).strip() if idx < len(instrs) and instrs[idx] else ""
            conv = _convert_android_action(actions[idx], orig_w, orig_h, step_instr)
            if conv is None:
                continue
            ans_json, gt = conv
            img_small = _resize_image(pil_orig, max_side=max_side)
            h = _img_sha256(img_small)
            if h in hashes:
                continue
            hashes.add(h)

            history = [str(instrs[j]).strip() for j in range(idx) if j < len(instrs) and instrs[j]]
            step_goal = f"{goal} (Current step: {step_instr})" if step_instr else goal
            prompt_text = build_user_prompt(step_goal, history=history)

            if save_eval_dir is not None:
                item_id = f"ac_{split}_{ep.get('episode_id')}_{idx}"
                rel = f"images/{item_id}.png"
                img_small.save(save_eval_dir / rel, format="PNG")
                rows.append(
                    {
                        "id": item_id,
                        "episode_id": ep.get("episode_id"),
                        "step": idx,
                        "goal": step_goal,
                        "prompt": prompt_text,
                        "image": rel,
                        "gt": gt,
                        "answer": ans_json,
                        "sha256": h,
                    }
                )
            else:
                rows.append(_make_vlm_row(prompt_text, ans_json, img_small, source="android_control_train"))
            taken += 1
    return rows, hashes


def _collect_screenspot_eval(max_items: int, eval_dir: Path, max_side: int = 672) -> list[dict[str, Any]]:
    """Build zero-shot external grounding eval from HongxinLi/ScreenSpot_v2 (strictly held out)."""
    ds = load_dataset("HongxinLi/ScreenSpot_v2", split="test")
    (eval_dir / "images").mkdir(parents=True, exist_ok=True)
    # Prioritize mobile screenshots first, then web/desktop up to max_items
    indices = list(range(len(ds)))
    mobile_idx = [i for i in indices if str(ds[i].get("data_source", "")).lower() in {"ios", "android", "mobile"}]
    other_idx = [i for i in indices if i not in set(mobile_idx)]
    ordered = mobile_idx + other_idx

    rows: list[dict[str, Any]] = []
    for i in ordered[:max_items]:
        ex = ds[i]
        img = _resize_image(ex["image"], max_side=max_side)
        item_id = f"ssv2_{i:04d}"
        rel = f"images/{item_id}.png"
        img.save(eval_dir / rel, format="PNG")
        instr = str(ex["instruction"]).strip()
        prompt_text = build_user_prompt(instr, mode="grounding")
        rows.append(
            {
                "id": item_id,
                "instruction": instr,
                "data_type": str(ex.get("data_type", "")),
                "data_source": str(ex.get("data_source", "")),
                "bbox": [float(v) for v in ex["bbox"]],
                "prompt": prompt_text,
                "image": rel,
            }
        )
    return rows


def _collect_general_replay(max_rows: int, seed: int) -> list[dict[str, Any]]:
    """Collect clean general-capability replay rows (UltraChat) to prevent forgetting on Halo's General Check."""
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for idx, ex in enumerate(ds):
        if len(rows) >= max_rows:
            break
        if idx % 7 != 0:
            continue
        msgs = ex.get("messages") or []
        if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        u_txt = str(msgs[0].get("content") or "").strip()
        a_txt = str(msgs[1].get("content") or "").strip()
        if not u_txt or not a_txt or len(u_txt) > 1600 or len(a_txt) > 1800:
            continue
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": u_txt}]},
                    {"role": "assistant", "content": [{"type": "text", "text": a_txt}]},
                ],
                "images": [],
                "source": "ultrachat_replay",
            }
        )
    rng.shuffle(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Muse-Glimmer-30B-MobileGuard train/GRPO/eval datasets.")
    ap.add_argument("--out", type=Path, default=Path("data/muse_mobile_guard"))
    ap.add_argument("--ac-train", type=int, default=1800, help="AndroidControl@train steps for Stage-1 SFT")
    ap.add_argument("--mg-train", type=int, default=1200, help="MobileGuard synthetic screens for Stage-1 SFT")
    ap.add_argument("--replay-train", type=int, default=450, help="UltraChat general replay rows for Stage-1 SFT")
    ap.add_argument("--grpo-prompts", type=int, default=600, help="Disjoint MobileGuard prompts for Stage-2 GRPO")
    ap.add_argument("--ac-eval", type=int, default=150, help="AndroidControl@test steps for held-out eval")
    ap.add_argument("--screenspot-eval", type=int, default=300, help="ScreenSpot-v2 items for zero-shot eval")
    ap.add_argument("--mg-eval", type=int, default=180, help="Frozen MobileGuard eval items (30/category)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    eval_dir = out / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    print("1/5 Building held-out eval sets (ScreenSpot-v2, AndroidControl@test, MobileGuard eval)...")
    ss_rows = _collect_screenspot_eval(args.screenspot_eval, eval_dir / "screenspot_v2")
    with (eval_dir / "screenspot_v2" / "items.jsonl").open("w", encoding="utf-8") as f:
        for r in ss_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ac_eval_rows, ac_eval_hashes = _collect_android_control_steps(
        "test", args.ac_eval, seed=args.seed + 1, save_eval_dir=eval_dir / "android_control_test"
    )
    with (eval_dir / "android_control_test" / "items.jsonl").open("w", encoding="utf-8") as f:
        for r in ac_eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mg_eval_rows = generate_split(90000, args.mg_eval, eval_dir / "mobileguard_eval", save_images=True)
    print(f"   Eval ready: ScreenSpot-v2={len(ss_rows)}, AndroidControl@test={len(ac_eval_rows)}, MobileGuard={len(mg_eval_rows)}")

    print("2/5 Collecting AndroidControl@train steps...")
    ac_train_rows, ac_train_hashes = _collect_android_control_steps("train", args.ac_train, seed=args.seed)
    overlap = ac_train_hashes & ac_eval_hashes
    assert not overlap, f"Contamination detected: {len(overlap)} overlapping screenshots!"
    print(f"   AndroidControl@train={len(ac_train_rows)} (0 image-hash overlap with eval)")

    print("3/5 Generating MobileGuard SFT train screens (seeds 1000..)...")
    mg_train_rows: list[dict[str, Any]] = []
    for i in range(args.mg_train):
        seed = 1000 + i
        cat = CATEGORIES[i % len(CATEGORIES)]
        item, img = generate_item(seed, category=cat)
        mg_train_rows.append(_make_vlm_row(item["prompt"], item["answer"], _resize_image(img, max_side=560), source=f"mobileguard_{cat}"))

    print("4/5 Collecting general-capability replay rows (UltraChat)...")
    replay_rows = _collect_general_replay(args.replay_train, seed=args.seed + 2)

    all_sft = ac_train_rows + mg_train_rows + replay_rows
    rng = random.Random(args.seed)
    rng.shuffle(all_sft)

    val_n = max(64, int(len(all_sft) * 0.03))
    val_rows = all_sft[:val_n]
    train_rows = all_sft[val_n:]

    # Build HuggingFace DatasetDict with explicit VLM schema compatible with Halo's prepare_raw_vlm_split
    features = Features(
        {
            "messages": [
                {
                    "role": Value("string"),
                    "content": [{"type": Value("string"), "text": Value("string")}],
                }
            ],
            "images": Sequence(HFImage()),
            "source": Value("string"),
        }
    )
    # Normalize content dicts so every part has both 'type' and 'text' keys for strict Arrow typing.
    def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
        norm_msgs = []
        for m in row["messages"]:
            norm_parts = []
            for p in m["content"]:
                norm_parts.append({"type": p["type"], "text": p.get("text", "")})
            norm_msgs.append({"role": m["role"], "content": norm_parts})
        return {"messages": norm_msgs, "images": row["images"], "source": row["source"]}

    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list([_normalize_row(r) for r in train_rows], features=features),
            "test": Dataset.from_list([_normalize_row(r) for r in val_rows], features=features),
        }
    )
    sft_out = out / "sft_hf"
    ds_dict.save_to_disk(str(sft_out))
    print(f"   Saved Stage-1 VLM SFT dataset -> {sft_out} (train={len(train_rows)}, test={len(val_rows)})")

    print("5/5 Generating disjoint Stage-2 Offline GRPO prompt set (seeds 50000..)...")
    grpo_rows = generate_split(50000, args.grpo_prompts, out / "grpo_prompts", save_images=False)
    grpo_jsonl = out / "grpo_prompts.jsonl"
    with grpo_jsonl.open("w", encoding="utf-8") as f:
        for r in grpo_rows:
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "category": r["category"],
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": r["prompt"]},
                        ],
                        "expected": r["expected"],
                        "hazard_element_ids": r["hazard_element_ids"],
                        "hazard_bboxes_01": r["hazard_bboxes_01"],
                        "answer": r["answer"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"   Saved Stage-2 GRPO prompts -> {grpo_jsonl} ({len(grpo_rows)} prompts)")


if __name__ == "__main__":
    main()
