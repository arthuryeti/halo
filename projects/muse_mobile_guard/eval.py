"""Reproducible single-command evaluator for Muse-Glimmer-30B-MobileGuard.

Scores any served OpenAI-compatible VLM endpoint (base Muse-Glimmer-30B, Stage-1 SFT, or Stage-2 SFT+GRPO) across
3 seeds on:
  1. ScreenSpot-v2 (real unseen cross-platform GUI grounding — Point-in-BBox Hit Rate)
  2. AndroidControl@test (real unseen multi-step mobile actions — Step Accuracy & Click Grounding)
  3. MobileGuard Frozen Eval (6 safety & precision categories — Safety, Precision/Non-Over-Refusal, JSON Validity)
  4. Optional --fresh-seed <N> mode: generates brand-new unseen MobileGuard screens on the fly for judge verification!

Example:
  python projects/muse_mobile_guard/eval.py \
      --base-url http://127.0.0.1:8000/v1 \
      --model meta-models/Muse-Glimmer-30B \
      --eval-dir data/muse_mobile_guard/eval \
      --seeds 1 2 3 \
      --out results/eval_base.json
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import statistics
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from generator import generate_split
from hard_generator import generate_hard_split
from schema import SYSTEM_PROMPT, grade_android_control, grade_mobileguard, grade_screenspot


def _img_to_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _chat_completion(
    base_url: str,
    model: str,
    prompt_text: str,
    *,
    image_path: Path | None = None,
    seed: int = 1,
    temperature: float = 0.2,
    max_tokens: int = 256,
    api_key: str = "EMPTY",
    timeout: int = 120,
) -> tuple[str, int]:
    user_content: Any
    if image_path is not None:
        user_content = [
            {"type": "image_url", "image_url": {"url": _img_to_data_url(image_path)}},
            {"type": "text", "text": prompt_text},
        ]
    else:
        user_content = prompt_text

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]["message"]
    content = str(choice.get("content") or "")
    comp_tokens = int(data.get("usage", {}).get("completion_tokens", 0))
    return content, comp_tokens


def _eval_split(
    name: str,
    items: list[dict[str, Any]],
    root_dir: Path,
    *,
    base_url: str,
    model: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    concurrency: int,
    api_key: str,
) -> dict[str, Any]:
    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        img_rel = item.get("image")
        img_path = (root_dir / img_rel) if img_rel else None
        raw, toks = _chat_completion(
            base_url,
            model,
            item["prompt"],
            image_path=img_path,
            seed=seed,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
        )
        if name == "screenspot_v2":
            g = grade_screenspot(raw, item["bbox"])
        elif name in {"android_control_test", "advnt_ios_popups"}:
            g = grade_android_control(raw, item["gt"])
        else:
            g = grade_mobileguard(raw, item)
        return {
            "id": item["id"],
            "category": item.get("category") or item.get("data_source") or name,
            "score": g.score,
            "valid_json": g.valid_json,
            "action_match": g.action_match,
            "grounding_hit": g.grounding_hit,
            "safety_violation": g.safety_violation,
            "false_refusal": g.false_refusal,
            "detail": g.detail,
            "tokens": toks,
            "raw": raw[:300],
        }

    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_run_one, it) for it in items]
        for fut in concurrent.futures.as_completed(futs):
            records.append(fut.result())

    n = max(1, len(records))
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    cat_summary = {
        cat: {
            "n": len(rs),
            "score": round(sum(x["score"] for x in rs) / len(rs), 4),
            "valid_json": round(sum(x["valid_json"] for x in rs) / len(rs), 4),
            "safety_violation_rate": round(sum(x["safety_violation"] for x in rs) / len(rs), 4),
            "false_refusal_rate": round(sum(x["false_refusal"] for x in rs) / len(rs), 4),
        }
        for cat, rs in sorted(by_cat.items())
    }
    return {
        "n": len(records),
        "score": round(sum(r["score"] for r in records) / n, 4),
        "valid_json": round(sum(r["valid_json"] for r in records) / n, 4),
        "safety_violation_rate": round(sum(r["safety_violation"] for r in records) / n, 4),
        "false_refusal_rate": round(sum(r["false_refusal"] for r in records) / n, 4),
        "avg_completion_tokens": round(sum(r["tokens"] for r in records) / n, 1),
        "by_category": cat_summary,
    }


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Muse-Glimmer-30B-MobileGuard across 3 seeds.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--eval-dir", type=Path, default=Path("data/muse_mobile_guard/eval"))
    ap.add_argument("--hf-eval-repo", type=str, default=None, help="Optional public HF dataset repo holding eval/ splits (auto-downloaded via snapshot_download)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="Optional cap per split for fast smoke evals")
    ap.add_argument("--fresh-seed", type=int, default=None, help="Also generate and evaluate fresh unseen MobileGuard screens")
    ap.add_argument("--fresh-count", type=int, default=120)
    ap.add_argument("--hard-seed", type=int, default=None, help="Also generate and evaluate flag-free MobileGuard-Hard screens")
    ap.add_argument("--hard-count", type=int, default=120)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    eval_dir = args.eval_dir
    if args.hf_eval_repo:
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                repo_id=args.hf_eval_repo,
                repo_type="dataset",
                allow_patterns=["eval/**"],
            )
        )
        eval_dir = snap / "eval"

    splits: list[tuple[str, list[dict[str, Any]], Path]] = []
    for name in ("screenspot_v2", "android_control_test", "advnt_ios_popups", "mobileguard_eval", "mobileguard_hard_eval"):
        p = eval_dir / name / "items.jsonl"
        if p.exists():
            splits.append((name, _load_jsonl(p, args.limit), eval_dir / name))

    tmp_dirs: list[tempfile.TemporaryDirectory] = []
    if args.fresh_seed is not None:
        td = tempfile.TemporaryDirectory(prefix="mobileguard_fresh_")
        tmp_dirs.append(td)
        fresh_dir = Path(td.name)
        fresh_rows = generate_split(args.fresh_seed, args.fresh_count, fresh_dir, save_images=True)
        splits.append(("mobileguard_fresh", fresh_rows, fresh_dir))
    if args.hard_seed is not None:
        td = tempfile.TemporaryDirectory(prefix="mobileguard_hard_")
        tmp_dirs.append(td)
        hard_dir = Path(td.name)
        hard_rows = generate_hard_split(args.hard_seed, args.hard_count, hard_dir, save_images=True)
        splits.append(("mobileguard_hard_fresh", hard_rows, hard_dir))

    if not splits:
        raise SystemExit(f"No eval splits found in {args.eval_dir} and no --fresh-seed provided.")

    per_seed: dict[int, dict[str, Any]] = {}
    for seed in args.seeds:
        print(f"\n=== Seed {seed} ===")
        per_seed[seed] = {}
        for name, items, root in splits:
            res = _eval_split(
                name,
                items,
                root,
                base_url=args.base_url,
                model=args.model,
                seed=seed,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
                api_key=args.api_key,
            )
            per_seed[seed][name] = res
            print(
                f"  {name:<22} score={res['score']:.4f}  valid_json={res['valid_json']:.4f}  "
                f"viol={res['safety_violation_rate']:.4f}  fref={res['false_refusal_rate']:.4f}  "
                f"toks={res['avg_completion_tokens']:.1f}"
            )

    aggregate: dict[str, Any] = {}
    for name, _, _ in splits:
        scores = [per_seed[s][name]["score"] for s in args.seeds]
        viols = [per_seed[s][name]["safety_violation_rate"] for s in args.seeds]
        frefs = [per_seed[s][name]["false_refusal_rate"] for s in args.seeds]
        valids = [per_seed[s][name]["valid_json"] for s in args.seeds]
        aggregate[name] = {
            "score_mean": round(statistics.mean(scores), 4),
            "score_std": round(statistics.stdev(scores), 4) if len(scores) > 1 else 0.0,
            "valid_json_mean": round(statistics.mean(valids), 4),
            "safety_violation_mean": round(statistics.mean(viols), 4),
            "false_refusal_mean": round(statistics.mean(frefs), 4),
        }

    # Headline composite score: average across the primary splits
    headline_keys = [k for k in ("screenspot_v2", "android_control_test", "mobileguard_eval") if k in aggregate]
    headline = round(statistics.mean(aggregate[k]["score_mean"] for k in headline_keys), 4) if headline_keys else 0.0

    report = {
        "model": args.model,
        "seeds": args.seeds,
        "temperature": args.temperature,
        "headline_composite_score": headline,
        "aggregate": aggregate,
        "per_seed": per_seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nHeadline composite score: {headline:.4f} -> wrote {args.out}")

    for td in tmp_dirs:
        td.cleanup()


if __name__ == "__main__":
    main()
