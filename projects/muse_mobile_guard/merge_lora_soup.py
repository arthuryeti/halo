"""Exact Rank-Concatenated LoRA Soup: W_base + w1 * dW_1 + w2 * dW_2 with zero cross-term error.

Instead of naively averaging A and B matrices separately (which introduces bogus B1*A2 + B2*A1
cross-terms), block-concatenates:
    B_soup = [w1 * B1, w2 * B2]   (shape: d_out x (r1 + r2))
    A_soup = [A1; A2]             (shape: (r1 + r2) x d_in)
with r_soup = r1 + r2 and lora_alpha_soup = lora_alpha * (r_soup / r1), so scaling alpha/r is
preserved identically and (alpha/r) * B_soup @ A_soup == w1 * dW_1 + w2 * dW_2 to machine precision.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact rank-concatenated LoRA soup of two adapters on the same base model.")
    ap.add_argument("--adapter1", type=Path, required=True)
    ap.add_argument("--adapter2", type=Path, required=True)
    ap.add_argument("--w1", type=float, default=0.55)
    ap.add_argument("--w2", type=float, default=0.45)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg1 = json.loads((args.adapter1 / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((args.adapter2 / "adapter_config.json").read_text(encoding="utf-8"))
    r1, r2 = int(cfg1["r"]), int(cfg2["r"])
    a1, a2 = float(cfg1["lora_alpha"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2
    assert abs(s1 - s2) < 1e-6, f"Adapter scalings differ: {s1} vs {s2}"

    st1 = load_file(str(args.adapter1 / "adapter_model.safetensors"))
    st2 = load_file(str(args.adapter2 / "adapter_model.safetensors"))
    assert set(st1.keys()) == set(st2.keys()), "Adapter key mismatch!"

    out_tensors: dict[str, torch.Tensor] = {}
    for k in st1:
        t1, t2 = st1[k], st2[k]
        if ".lora_A." in k:
            # Shape: (r, d_in) -> concat along dim=0 -> (r1 + r2, d_in)
            out_tensors[k] = torch.cat([t1, t2], dim=0).contiguous()
        elif ".lora_B." in k:
            # Shape: (d_out, r) -> scale columns by w1, w2 and concat along dim=1 -> (d_out, r1 + r2)
            out_tensors[k] = torch.cat([(t1.float() * args.w1).to(t1.dtype), (t2.float() * args.w2).to(t2.dtype)], dim=1).contiguous()
        else:
            out_tensors[k] = ((t1.float() * args.w1) + (t2.float() * args.w2)).to(t1.dtype).contiguous()

    args.out.mkdir(parents=True, exist_ok=True)
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
        src = args.adapter1 / fn
        if src.exists():
            shutil.copy2(src, args.out / fn)

    out_cfg = dict(cfg1)
    out_cfg["r"] = r1 + r2
    out_cfg["lora_alpha"] = int(round(s1 * (r1 + r2)))
    (args.out / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    save_file(out_tensors, str(args.out / "adapter_model.safetensors"))
    print(f"Saved exact rank-{out_cfg['r']} LoRA soup ({args.w1}*{args.adapter1.name} + {args.w2}*{args.adapter2.name}) -> {args.out}")


if __name__ == "__main__":
    main()
