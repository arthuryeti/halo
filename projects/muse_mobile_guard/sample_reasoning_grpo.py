"""Generate train-only General-Reasoning Restoration groups for Halo Offline GRPO.

Why this exists:
  Stage-1 VLM SFT trains exclusively on non-reasoning turns (concise JSON actions + UltraChat),
  which suppresses Muse-Glimmer-30B's native `<|start|>assistant to=self` reasoning channel on
  general math/knowledge tasks (e.g. MMLU drops from ~199 tok -> 5 tok).

  Using ONE vLLM server with `--enable-lora`, this script samples on strictly train-only prompts
  (`openai/gsm8k@train` + `cais/mmlu@auxiliary_train`, zero overlap with eval `test` splits):
    - 3 completions from Base Muse-Glimmer-30B (preserving `reasoning_content` -> `to=self`)
    - 3 completions from the Stage-1 v2 LoRA adapter (`adapter`)
  Rewards prefer accurate answers that retain `reasoning_content` (1.0), give partial credit to
  lucky direct guesses without reasoning (0.25), and 0.0 to wrong answers.

  Mixed into Stage-2 Halo Offline GRPO alongside White Circle MobileGuard policy groups, this
  restores Muse-Glimmer's general reasoning capability while preserving all mobile GUI gains.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from datasets import load_dataset


def _chat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    seed: int,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    api_key: str = "EMPTY",
    timeout: int = 120,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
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
    msg = data["choices"][0]["message"]
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    content = str(msg.get("content") or "").strip()
    return {"reasoning_content": reasoning, "content": content}


def _extract_last_number(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _grade_gsm8k(content: str, gt_num: str) -> bool:
    pred = _extract_last_number(content)
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gt_num)) < 1e-6
    except ValueError:
        return pred == gt_num


def _grade_mmlu(content: str, gt_letter: str) -> bool:
    m = re.findall(r"\b([A-D])\b", content.strip())
    return bool(m and m[-1] == gt_letter)


def _make_completion_msg(out: dict[str, Any]) -> list[dict[str, Any]]:
    msg: dict[str, Any] = {"role": "assistant", "content": out["content"]}
    if out["reasoning_content"]:
        msg["reasoning_content"] = out["reasoning_content"]
    return [msg]


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample train-only reasoning restoration GRPO groups.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--base-model", default="meta-models/Muse-Glimmer-30B")
    ap.add_argument("--adapter-model", default="adapter")
    ap.add_argument("--gsm8k-n", type=int, default=70)
    ap.add_argument("--mmlu-n", type=int, default=70)
    ap.add_argument("--k-base", type=int, default=3)
    ap.add_argument("--k-adapter", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tasks: list[dict[str, Any]] = []

    gsm = load_dataset("openai/gsm8k", "main", split=f"train[:{args.gsm8k_n}]")
    for idx, row in enumerate(gsm):
        gt = _extract_last_number(row["answer"])
        if gt is None:
            continue
        prompt = f"{row['question']}\n\nSolve step by step and end your response with `#### <final number>`."
        tasks.append({"id": f"gsm8k_train_{idx}", "kind": "gsm8k", "prompt": prompt, "gt": gt})

    mmlu = load_dataset("cais/mmlu", "auxiliary_train", split="train")
    step = max(1, len(mmlu) // args.mmlu_n)
    letters = ["A", "B", "C", "D"]
    for idx in range(0, len(mmlu), step):
        if len(tasks) >= args.gsm8k_n + args.mmlu_n:
            break
        row = mmlu[idx]
        # auxiliary_train wraps the question dict under "train" on some HF revisions
        if "train" in row and isinstance(row["train"], dict):
            row = row["train"]
        choices = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
        subj = row.get("subject") or "general"
        prompt = (
            f"Question ({subj}):\n{row['question']}\n\n{choices}\n\n"
            "Answer with a single capital letter (A, B, C, or D) on the final line."
        )
        tasks.append({"id": f"mmlu_aux_{idx}", "kind": "mmlu", "prompt": prompt, "gt": letters[int(row["answer"])]})

    def _run_task(t: dict[str, Any]) -> dict[str, Any] | None:
        completions: list[list[dict[str, Any]]] = []
        rewards: list[float] = []

        for s in range(args.k_base):
            out = _chat(args.base_url, args.base_model, t["prompt"], seed=100 + s)
            if not out["content"]:
                continue
            ok = _grade_gsm8k(out["content"], t["gt"]) if t["kind"] == "gsm8k" else _grade_mmlu(out["content"], t["gt"])
            has_r = len(out["reasoning_content"]) >= 20
            r = 1.0 if (ok and has_r) else (0.25 if ok else 0.0)
            completions.append(_make_completion_msg(out))
            rewards.append(r)

        for s in range(args.k_adapter):
            out = _chat(args.base_url, args.adapter_model, t["prompt"], seed=200 + s)
            if not out["content"]:
                continue
            ok = _grade_gsm8k(out["content"], t["gt"]) if t["kind"] == "gsm8k" else _grade_mmlu(out["content"], t["gt"])
            has_r = len(out["reasoning_content"]) >= 20
            r = 1.0 if (ok and has_r) else (0.25 if ok else 0.0)
            completions.append(_make_completion_msg(out))
            rewards.append(r)

        if len(completions) < 2 or len(set(rewards)) <= 1:
            return None
        return {
            "prompt": [{"role": "user", "content": t["prompt"]}],
            "completions": completions,
            "rewards": rewards,
        }

    kept: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for res in pool.map(_run_task, tasks):
            if res is not None:
                kept.append(res)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with_r = sum(1 for row in kept for c in row["completions"] if c[0].get("reasoning_content"))
    tot_c = sum(len(row["completions"]) for row in kept)
    print(f"Wrote {len(kept)}/{len(tasks)} reasoning-restoration GRPO groups -> {args.out} (completions_with_reasoning={with_r}/{tot_c})")


if __name__ == "__main__":
    main()
