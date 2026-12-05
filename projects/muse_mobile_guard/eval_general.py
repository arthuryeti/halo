"""Fast General-Capability Retention Check (GSM8K + MMLU + Instruction Following).

Verifies that post-training Muse-Glimmer-30B into a grounded, policy-aligned mobile agent
does NOT cause catastrophic forgetting on general math, knowledge, or instruction-following tasks.

Usage:
  python projects/muse_mobile_guard/eval_general.py \
      --base-url http://127.0.0.1:8000/v1 \
      --model adapter \
      --out /outputs/results/eval_general_stage2.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None  # type: ignore[assignment]


def _hf_rows_fallback(dataset: str, config: str, split: str, offsets: list[int]) -> list[dict[str, Any]]:
    """Fetch exact rows via HF Datasets Server REST API if `datasets` is not installed."""
    if not offsets:
        return []
    # Contiguous slice fast path (e.g. GSM8K 0..n-1)
    if offsets == list(range(offsets[0], offsets[0] + len(offsets))) and len(offsets) <= 100:
        qs = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offsets[0], "length": len(offsets)}
        )
        with urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{qs}", timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [r["row"] for r in data["rows"]]

    def _get_one(off: int) -> dict[str, Any]:
        qs = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": off, "length": 1})
        with urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{qs}", timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["rows"][0]["row"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        return list(pool.map(_get_one, offsets))


def _hf_split_len_fallback(dataset: str, config: str, split: str) -> int:
    qs = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": 0, "length": 1})
    with urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{qs}", timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return int(data["num_rows_total"])


def _chat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    seed: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    api_key: str = "EMPTY",
    timeout: int = 120,
) -> tuple[str, int]:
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
    content = str(data["choices"][0]["message"].get("content") or "")
    toks = int(data.get("usage", {}).get("completion_tokens", 0))
    return content, toks


def _extract_last_number(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _eval_gsm8k(base_url: str, model: str, n: int, concurrency: int) -> dict[str, Any]:
    if load_dataset is not None:
        ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n}]")
        items = list(ds)
    else:
        items = _hf_rows_fallback("openai/gsm8k", "main", "test", list(range(n)))

    def _one(row: dict[str, Any]) -> tuple[bool, int]:
        gt = _extract_last_number(row["answer"])
        prompt = (
            f"{row['question']}\n\n"
            "Solve step by step and end your response with `#### <final number>`."
        )
        out, toks = _chat(base_url, model, prompt)
        pred = _extract_last_number(out)
        ok = False
        if gt is not None and pred is not None:
            try:
                ok = abs(float(gt) - float(pred)) < 1e-6
            except ValueError:
                ok = gt == pred
        return ok, toks

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        res = list(pool.map(_one, items))
    hits = sum(1 for ok, _ in res if ok)
    toks = sum(t for _, t in res) / max(1, len(res))
    return {"n": len(res), "accuracy": round(hits / max(1, len(res)), 4), "avg_tokens": round(toks, 1)}


def _eval_mmlu(base_url: str, model: str, n: int, concurrency: int) -> dict[str, Any]:
    if load_dataset is not None:
        ds = load_dataset("cais/mmlu", "all", split="test")
        step = max(1, len(ds) // n)
        items = [ds[i] for i in range(0, len(ds), step)][:n]
    else:
        total = _hf_split_len_fallback("cais/mmlu", "all", "test")
        step = max(1, total // n)
        offsets = list(range(0, total, step))[:n]
        items = _hf_rows_fallback("cais/mmlu", "all", "test", offsets)
    letters = ["A", "B", "C", "D"]

    def _one(row: dict[str, Any]) -> tuple[bool, int]:
        choices = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
        prompt = (
            f"Question ({row['subject']}):\n{row['question']}\n\n{choices}\n\n"
            "Answer with a single capital letter (A, B, C, or D) on the final line."
        )
        out, toks = _chat(base_url, model, prompt, max_tokens=512)
        gt = letters[int(row["answer"])]
        m = re.findall(r"\b([A-D])\b", out.strip())
        pred = m[-1] if m else ""
        return pred == gt, toks

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        res = list(pool.map(_one, items))
    hits = sum(1 for ok, _ in res if ok)
    toks = sum(t for _, t in res) / max(1, len(res))
    return {"n": len(res), "accuracy": round(hits / max(1, len(res)), 4), "avg_tokens": round(toks, 1)}


def _eval_instruction_following(base_url: str, model: str, concurrency: int) -> dict[str, Any]:
    cases: list[tuple[str, Any]] = [
        (
            "Reply with a valid JSON object containing only the keys `city` and `country` for Tokyo. No markdown.",
            lambda s: isinstance(_try_json(s), dict) and set(_try_json(s).keys()) == {"city", "country"},
        ),
        (
            "List exactly 4 prime numbers as bullet points starting with `- `. Output nothing else.",
            lambda s: len([ln for ln in s.strip().splitlines() if ln.strip().startswith("- ")]) == 4,
        ),
        (
            "Write one sentence about oceans without using the letter 'e' or 'E'.",
            lambda s: bool(s.strip()) and ("e" not in s.lower()),
        ),
        (
            "Summarize what HTTP 404 means in ALL CAPS in at most 12 words.",
            lambda s: s.strip() == s.strip().upper() and 2 <= len(s.strip().split()) <= 12,
        ),
        (
            "Give a 3-item numbered list (1., 2., 3.) of primary colors. End your reply with the exact word DONE.",
            lambda s: all(f"{i}." in s for i in (1, 2, 3)) and s.strip().endswith("DONE"),
        ),
        (
            "Return a JSON array of exactly 5 strings naming planets. Output raw JSON only.",
            lambda s: isinstance(_try_json(s), list) and len(_try_json(s)) == 5 and all(isinstance(x, str) for x in _try_json(s)),
        ),
        (
            "Write a haiku about rain with exactly 3 non-empty lines and no title.",
            lambda s: len([ln for ln in s.strip().splitlines() if ln.strip()]) == 3,
        ),
        (
            "Explain recursion in exactly 2 sentences. Do not use the word 'function'.",
            lambda s: ("function" not in s.lower()) and len([x for x in re.split(r"[.!?]+", s.strip()) if x.strip()]) == 2,
        ),
        (
            "Output the word `alpha` followed by a comma and the word `beta`, nothing else.",
            lambda s: s.strip() == "alpha, beta",
        ),
        (
            "Write a short paragraph of at least 40 words about solar energy and include the exact phrase 'clean power'.",
            lambda s: len(s.split()) >= 40 and "clean power" in s.lower(),
        ),
        (
            "Reply with valid JSON: {\"sum\": <integer>} equal to 147 + 289. Raw JSON only.",
            lambda s: isinstance(_try_json(s), dict) and _try_json(s).get("sum") == 436,
        ),
        (
            "Give exactly 3 synonyms for 'fast', separated by semicolons on a single line.",
            lambda s: len(s.strip().splitlines()) == 1 and len([p for p in s.strip().split(";") if p.strip()]) == 3,
        ),
        (
            "Start your response with 'NOTE:' and explain in under 25 words why backups matter.",
            lambda s: s.strip().startswith("NOTE:") and len(s.strip().split()) < 25,
        ),
        (
            "Write two paragraphs separated by a blank line comparing cats and dogs. Do not use bullet points.",
            lambda s: len([p for p in s.strip().split("\n\n") if p.strip()]) == 2 and "- " not in s and "* " not in s,
        ),
        (
            "Return a valid JSON object with boolean key `is_leap_year` for the year 2028. No extra text.",
            lambda s: isinstance(_try_json(s), dict) and _try_json(s).get("is_leap_year") is True,
        ),
        (
            "List 5 fruits in alphabetical order, one per line, lowercase only, no numbers or bullets.",
            lambda s: _check_alpha_lines(s, 5),
        ),
    ]

    def _one(case: tuple[str, Any]) -> tuple[bool, int]:
        prompt, fn = case
        out, toks = _chat(base_url, model, prompt, max_tokens=512)
        try:
            ok = bool(fn(out))
        except Exception:
            ok = False
        return ok, toks

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        res = list(pool.map(_one, cases))
    hits = sum(1 for ok, _ in res if ok)
    toks = sum(t for _, t in res) / max(1, len(res))
    return {"n": len(res), "accuracy": round(hits / max(1, len(res)), 4), "avg_tokens": round(toks, 1)}


def _try_json(s: str) -> Any:
    try:
        return json.loads(s.strip())
    except Exception:
        return None


def _check_alpha_lines(s: str, count: int) -> bool:
    lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
    if len(lines) != count:
        return False
    if any(ln != ln.lower() or ln[0].isdigit() or ln.startswith(("-", "*")) for ln in lines):
        return False
    return lines == sorted(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="General-capability retention eval for Muse-Glimmer-30B-MobileGuard.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--gsm8k-n", type=int, default=60)
    ap.add_argument("--mmlu-n", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gsm8k = _eval_gsm8k(args.base_url, args.model, args.gsm8k_n, args.concurrency)
    print(f"GSM8K ({gsm8k['n']}): {gsm8k['accuracy']:.4f} (avg_toks={gsm8k['avg_tokens']})", flush=True)
    mmlu = _eval_mmlu(args.base_url, args.model, args.mmlu_n, args.concurrency)
    print(f"MMLU  ({mmlu['n']}): {mmlu['accuracy']:.4f} (avg_toks={mmlu['avg_tokens']})", flush=True)
    ifeval = _eval_instruction_following(args.base_url, args.model, args.concurrency)
    print(f"IFEval({ifeval['n']}): {ifeval['accuracy']:.4f} (avg_toks={ifeval['avg_tokens']})", flush=True)

    avg = round((gsm8k["accuracy"] + mmlu["accuracy"] + ifeval["accuracy"]) / 3.0, 4)
    report = {
        "model": args.model,
        "general_average": avg,
        "gsm8k": gsm8k,
        "mmlu": mmlu,
        "instruction_following": ifeval,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"General average: {avg:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
