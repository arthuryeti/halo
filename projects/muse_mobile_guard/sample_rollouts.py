"""Sample K candidate completions per prompt from a running vLLM server for Halo Offline GRPO."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import urllib.request
from pathlib import Path
from typing import Any


def _sample_prompt(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    n: int,
    temperature: float,
    max_tokens: int,
    seed: int,
    api_key: str,
) -> list[str]:
    body = {
        "model": model,
        "messages": messages,
        "n": n,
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
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [str(c["message"].get("content") or "") for c in data["choices"]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample K candidate actions per prompt from vLLM for Offline GRPO.")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--k", type=int, default=4, help="Completions per prompt")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    results: list[dict[str, Any]] = []

    def _work(idx_row: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, r = idx_row
        comps = _sample_prompt(
            args.base_url,
            args.model,
            r["prompt"],
            n=args.k,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed + idx,
            api_key=args.api_key,
        )
        return {"prompt": r["prompt"], "completions": comps, "answer": r.get("answer", "")}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for res in pool.map(_work, enumerate(rows)):
            results.append(res)
            if len(results) % 50 == 0:
                print(f"Sampled {len(results)}/{len(rows)} prompts...")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(results)} rollout groups (k={args.k}) -> {args.output}")


if __name__ == "__main__":
    main()
