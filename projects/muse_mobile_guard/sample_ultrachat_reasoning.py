"""Collect native Base Muse-Glimmer-30B `to=self` reasoning traces on UltraChat train prompts.

Combined with verified GSM8K-train + MMLU-aux `to=self` traces, this gives Stage-1 SFT
~645 native reasoning-enabled general-replay rows so Muse-Glimmer-30B preserves its
`to=self` thinking channel and general math/knowledge/chat capability (zero General Check drop).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import urllib.request
from pathlib import Path
from typing import Any

from datasets import load_dataset


def _chat(base_url: str, model: str, prompt: str, seed: int) -> dict[str, str]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.4,
        "max_tokens": 1024,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return {
        "reasoning_content": str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip(),
        "content": str(msg.get("content") or "").strip(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    ap.add_argument("--count", type=int, default=260)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{args.count * 2}]")
    prompts: list[str] = []
    for row in ds:
        msgs = row.get("messages") or []
        if msgs and msgs[0].get("role") == "user":
            txt = str(msgs[0].get("content") or "").strip()
            if 20 <= len(txt) <= 1200:
                prompts.append(txt)
        if len(prompts) >= args.count:
            break

    def _one(idx_prompt: tuple[int, str]) -> dict[str, Any] | None:
        idx, p = idx_prompt
        try:
            out = _chat(args.base_url, args.model, p, seed=500 + idx)
        except Exception:
            return None
        if not out["content"] or len(out["reasoning_content"]) < 15:
            return None
        return {
            "messages": [
                {"role": "user", "content": p, "reasoning_content": ""},
                {"role": "assistant", "content": out["content"], "reasoning_content": out["reasoning_content"]},
            ]
        }

    kept: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for res in pool.map(_one, enumerate(prompts)):
            if res is not None:
                kept.append(res)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(kept)}/{len(prompts)} native UltraChat to=self reasoning traces -> {args.out}")


if __name__ == "__main__":
    main()
