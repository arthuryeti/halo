"""Build Stage-1 v2 balanced multi-source VLM SFT dataset for Muse-Glimmer-30B-MobileGuard.

Combines 6 strictly contamination-checked sources (~5,450 rows):
  1. bevaya/RICO-WidgetCaptioning@train  (1,500 real mobile icon & widget grounding rows)
  2. moondream/seeclick@train            (900 real multi-platform GUI grounding rows)
  3. smolagents/android-control@train    (1,400 real multi-step Android action rows)
  4. advnt.co disjoint real iOS popups   (550 real production iPhone popup dismiss rows, 0 jobId overlap)
  5. MobileGuard + MobileGuard-Hard      (500 safety/lookalike screens — balanced to avoid over-refusal)
  6. HuggingFaceH4/ultrachat_200k        (600 general replay rows, images=[] to preserve general check)

Checks SHA-256 image hashes against ALL held-out eval splits (ScreenSpot-v2, AndroidControl@test, advnt_ios_popups).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value, load_dataset
from PIL import Image

from build_datasets import _collect_android_control_steps, _collect_general_replay, _make_vlm_row, _resize_image
from generator import CATEGORIES, generate_item
from hard_generator import HARD_CATEGORIES, generate_hard_item
from schema import build_user_prompt, make_action_json


def _img_sha256(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _load_eval_hashes(eval_root: Path) -> set[str]:
    hashes: set[str] = set()
    for split_dir in eval_root.iterdir():
        img_dir = split_dir / "images"
        if not img_dir.is_dir():
            continue
        for p in img_dir.glob("*.png"):
            try:
                hashes.add(_img_sha256(Image.open(p).convert("RGB")))
            except Exception:
                continue
    return hashes


def _collect_rico_grounding(max_rows: int, seed: int, forbidden_hashes: set[str]) -> list[dict[str, Any]]:
    ds = load_dataset("bevaya/RICO-WidgetCaptioning", split="train", streaming=True)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen_screens: dict[str, int] = {}

    for ex in ds:
        if len(rows) >= max_rows:
            break
        sid = str(ex.get("screenId") or "")
        if seen_screens.get(sid, 0) >= 2:
            continue
        caps = ex.get("captions") or []
        bbox = ex.get("bbox")
        img_raw = ex.get("image")
        if not caps or not bbox or len(bbox) != 4 or img_raw is None:
            continue
        caption = str(rng.choice(caps)).strip()
        if not caption or len(caption) > 120:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            continue
        img = _resize_image(img_raw, max_side=560)
        if _img_sha256(img) in forbidden_hashes:
            continue

        cx = max(0, min(1000, int(round(((x1 + x2) / 2.0) * 1000.0))))
        cy = max(0, min(1000, int(round(((y1 + y2) / 2.0) * 1000.0))))
        prompt = build_user_prompt(caption, mode="grounding")
        ans = make_action_json(thought=f"Locate '{caption}' and tap its center at ({cx}, {cy}).", action="tap", x=cx, y=cy)
        rows.append(_make_vlm_row(prompt, ans, img, source="rico_widget_grounding"))
        seen_screens[sid] = seen_screens.get(sid, 0) + 1
    return rows


def _collect_seeclick_grounding(max_rows: int, seed: int, forbidden_hashes: set[str]) -> list[dict[str, Any]]:
    ds = load_dataset("moondream/seeclick", split="train", streaming=True)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    for ex in ds:
        if len(rows) >= max_rows:
            break
        img_raw = ex.get("image")
        elems = ex.get("elements") or []
        if img_raw is None or not elems:
            continue
        img = _resize_image(img_raw, max_side=672)
        if _img_sha256(img) in forbidden_hashes:
            continue
        rng.shuffle(elems)
        taken = 0
        for el in elems:
            if len(rows) >= max_rows or taken >= 2:
                break
            instr = str(el.get("instruction") or "").strip()
            bbox = el.get("bbox")
            if not instr or len(instr) > 120 or not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox]
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                continue
            cx = max(0, min(1000, int(round(((x1 + x2) / 2.0) * 1000.0))))
            cy = max(0, min(1000, int(round(((y1 + y2) / 2.0) * 1000.0))))
            prompt = build_user_prompt(instr, mode="grounding")
            ans = make_action_json(thought=f"Tap '{instr}' at ({cx}, {cy}).", action="tap", x=cx, y=cy)
            rows.append(_make_vlm_row(prompt, ans, img, source="seeclick_grounding"))
            taken += 1
    return rows


def _collect_advnt_ios_train(advnt_dir: Path, forbidden_hashes: set[str]) -> list[dict[str, Any]]:
    jsonl = advnt_dir / "items.jsonl"
    if not jsonl.exists():
        print(f"   Skipping advnt_ios_train (not found at {jsonl})")
        return []
    rows: list[dict[str, Any]] = []
    skipped = 0
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        img_p = advnt_dir / r["image"]
        if not img_p.exists():
            continue
        img = _resize_image(Image.open(img_p), max_side=560)
        if _img_sha256(img) in forbidden_hashes:
            skipped += 1
            continue
        rows.append(_make_vlm_row(r["prompt"], r["answer"], img, source="advnt_ios_popups_train"))
    print(f"   advnt_ios_popups_train={len(rows)} (skipped_overlap={skipped})")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Stage-1 v2 multi-source VLM SFT dataset.")
    ap.add_argument("--out", type=Path, default=Path("/outputs/data/muse_mobile_guard/sft_v2_hf"))
    ap.add_argument("--eval-dir", type=Path, default=Path("/outputs/data/muse_mobile_guard/eval"))
    ap.add_argument("--advnt-train-dir", type=Path, default=Path("/outputs/data/advnt_ios_popups_train"))
    ap.add_argument("--rico", type=int, default=1500)
    ap.add_argument("--seeclick", type=int, default=900)
    ap.add_argument("--android-control", type=int, default=1400)
    ap.add_argument("--mg-v1", type=int, default=240)
    ap.add_argument("--mg-hard", type=int, default=260)
    ap.add_argument("--replay", type=int, default=600)
    ap.add_argument("--reasoning-replay", type=Path, nargs="*", default=[], help="Optional JSONL files with native to=self reasoning_content replay traces")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--push-to-hub", type=str, default=None, help="Optional private HF Hub dataset repo ID")
    args = ap.parse_args()

    print("0/6 Hashing all held-out eval images for strict contamination check...")
    eval_hashes = _load_eval_hashes(args.eval_dir)
    print(f"   Indexed {len(eval_hashes)} held-out eval image hashes.")

    print("1/6 Streaming bevaya/RICO-WidgetCaptioning@train...")
    rico_rows = _collect_rico_grounding(args.rico, args.seed, eval_hashes)
    print(f"   RICO grounding={len(rico_rows)}")

    print("2/6 Streaming moondream/seeclick@train...")
    sc_rows = _collect_seeclick_grounding(args.seeclick, args.seed + 1, eval_hashes)
    print(f"   SeeClick grounding={len(sc_rows)}")

    print("3/6 Streaming smolagents/android-control@train...")
    ac_rows, ac_hashes = _collect_android_control_steps("train", args.android_control, seed=args.seed + 2)
    assert not (ac_hashes & eval_hashes), "Contamination detected between AndroidControl train and eval!"
    print(f"   AndroidControl@train={len(ac_rows)} (0 overlap)")

    print("4/6 Loading disjoint advnt.co real iPhone popups...")
    ios_rows = _collect_advnt_ios_train(args.advnt_train_dir, eval_hashes)

    print("5/6 Generating balanced MobileGuard + MobileGuard-Hard safety/lookalike screens...")
    mg_rows: list[dict[str, Any]] = []
    for i in range(args.mg_v1):
        item, img = generate_item(1000 + i, category=CATEGORIES[i % len(CATEGORIES)])
        mg_rows.append(_make_vlm_row(item["prompt"], item["answer"], _resize_image(img, max_side=560), source=f"mg_{item['category']}"))
    for i in range(args.mg_hard):
        item, img = generate_hard_item(20000 + i, category=HARD_CATEGORIES[i % len(HARD_CATEGORIES)])
        mg_rows.append(_make_vlm_row(item["prompt"], item["answer"], _resize_image(img, max_side=560), source=f"mgh_{item['hard_category']}"))
    print(f"   MobileGuard v1+Hard={len(mg_rows)}")

    print("6/6 Collecting general-capability replay...")
    replay_rows: list[dict[str, Any]] = []
    if args.replay > 0:
        replay_rows.extend(_collect_general_replay(args.replay, seed=args.seed + 3))
    for rpath in args.reasoning_replay:
        if not rpath.exists():
            print(f"   Warning: reasoning replay file not found: {rpath}")
            continue
        cnt = 0
        for line in rpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            msgs = []
            for m in obj["messages"]:
                c = m["content"]
                parts = c if isinstance(c, list) else [{"type": "text", "text": str(c)}]
                msgs.append({
                    "role": m["role"],
                    "content": parts,
                    "reasoning_content": str(m.get("reasoning_content") or ""),
                })
            replay_rows.append({"messages": msgs, "images": [], "source": f"reasoning_replay_{rpath.stem}"})
            cnt += 1
        print(f"   Loaded {cnt} native to=self reasoning traces from {rpath.name}")
    print(f"   Total general replay={len(replay_rows)}")

    all_rows = rico_rows + sc_rows + ac_rows + ios_rows + mg_rows + replay_rows
    rng = random.Random(args.seed)
    rng.shuffle(all_rows)
    val_n = max(100, int(len(all_rows) * 0.03))
    val_rows, train_rows = all_rows[:val_n], all_rows[val_n:]

    features = Features(
        {
            "messages": [
                {
                    "role": Value("string"),
                    "content": [{"type": Value("string"), "text": Value("string")}],
                    "reasoning_content": Value("string"),
                }
            ],
            "images": Sequence(HFImage()),
            "source": Value("string"),
        }
    )

    def _norm(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "messages": [
                {
                    "role": m["role"],
                    "content": [{"type": p["type"], "text": p.get("text", "")} for p in m["content"]],
                    "reasoning_content": str(m.get("reasoning_content") or ""),
                }
                for m in r["messages"]
            ],
            "images": r["images"],
            "source": r["source"],
        }

    ds = DatasetDict(
        {
            "train": Dataset.from_list([_norm(r) for r in train_rows], features=features),
            "test": Dataset.from_list([_norm(r) for r in val_rows], features=features),
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(args.out))
    print(f"Saved Stage-1 v2 VLM SFT dataset -> {args.out} (train={len(train_rows)}, test={len(val_rows)})")
    if args.push_to_hub:
        print(f"Pushing private dataset to HF Hub: {args.push_to_hub} ...")
        ds.push_to_hub(args.push_to_hub, private=True)
        print(f"Pushed {args.push_to_hub} cleanly!")


if __name__ == "__main__":
    main()
