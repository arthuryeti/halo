"""Hugging Face Jobs runner for Muse-Glimmer-30B-MobileGuard (zero Modal required).

Uses HF Storage Buckets + HF Jobs (`h200` / `rtx-pro-6000` / `cpu-upgrade`):
  - Data building, streaming LoRA merges, and White Circle reward scoring run on CPU (saves GPU credits!)
  - Training (Stage-1 VLM SFT, Stage-2 Offline GRPO), vLLM rollout sampling, and 3-seed eval run on 1x H200 (141 GB)

Examples (from repo root `/Users/arthuritey/Sites/halo-private`):
  python3 projects/muse_mobile_guard/hf_jobs.py sync-code --bucket <user>/halo-runs
  python3 projects/muse_mobile_guard/hf_jobs.py build-data --bucket <user>/halo-runs
  python3 projects/muse_mobile_guard/hf_jobs.py eval --bucket <user>/halo-runs --model meta-models/Muse-Glimmer-30B --tag base
  python3 projects/muse_mobile_guard/hf_jobs.py train-stage1 --bucket <user>/halo-runs --max-steps 10
  python3 projects/muse_mobile_guard/hf_jobs.py train-stage1 --bucket <user>/halo-runs
  python3 projects/muse_mobile_guard/hf_jobs.py merge --bucket <user>/halo-runs --stage 1
  python3 projects/muse_mobile_guard/hf_jobs.py sample-stage2 --bucket <user>/halo-runs
  python3 projects/muse_mobile_guard/hf_jobs.py score-stage2 --bucket <user>/halo-runs --env-id <WC_ENV_ID>
  python3 projects/muse_mobile_guard/hf_jobs.py train-stage2 --bucket <user>/halo-runs
  python3 projects/muse_mobile_guard/hf_jobs.py merge --bucket <user>/halo-runs --stage 2
  python3 projects/muse_mobile_guard/hf_jobs.py eval --bucket <user>/halo-runs --model /outputs/checkpoints/stage2-merged --tag stage2
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HOPPER_IMG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

# Extract our updated Dec-4 competition code (Muse Glimmer + MobileGuard) over the image's /workspace
OVERLAY_CMD = (
    "mkdir -p /workspace /tmp/hf /tmp/hf/datasets /tmp/halo_tmp /outputs/tmp /outputs/checkpoints /outputs/data /outputs/results && "
    "tar -xzf /outputs/code/halo_overlay.tar.gz -C /workspace && "
    "cd /workspace"
)


def _image_for_flavor(flavor: str, *, vllm: bool = False) -> str:
    if vllm:
        return VLLM_IMG
    if "rtx-pro" in flavor or "b200" in flavor or "b300" in flavor:
        return BLACKWELL_IMG
    return HOPPER_IMG


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def _sync_code(bucket: str) -> None:
    """Pack updated Halo competition dirs (halo/, scripts/, jinja-templates/, projects/) and upload to bucket."""
    dirs = ["halo", "scripts", "jinja-templates", "projects/muse_mobile_guard"]
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "halo_overlay.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for d in dirs:
                full = REPO_ROOT / d
                if not full.exists():
                    continue
                for p in sorted(full.rglob("*")):
                    if "__pycache__" in p.parts or p.suffix == ".pyc":
                        continue
                    tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
        size_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"Packed competition overlay: {size_mb:.2f} MiB")
        _run(["hf", "buckets", "cp", str(tar_path), f"hf://buckets/{bucket}/code/halo_overlay.tar.gz"])


def _submit_job(
    *,
    name: str,
    bucket: str,
    flavor: str,
    timeout: str,
    shell_cmd: str,
    image: str,
    namespace: str | None = None,
    extra_secrets: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    dry_run: bool = False,
) -> None:
    cmd = ["hf", "jobs", "run"]
    cmd.append("--dry-run" if dry_run else "--detach")
    if namespace:
        cmd.extend(["--namespace", namespace])
    cmd.extend(
        [
            "--name",
            name,
            "--flavor",
            flavor,
            "--timeout",
            timeout,
            "--secrets",
            "HF_TOKEN",
        ]
    )
    for sec in extra_secrets or []:
        cmd.extend(["--secrets", sec])

    env_map = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/tmp/hf",
        "HF_DATASETS_CACHE": "/tmp/hf/datasets",
        "TMPDIR": "/tmp/halo_tmp",
        "HALO_DATA_ROOT": "/outputs",
        "HALO_IN_CONTAINER": "1",
    }
    if image != VLLM_IMG:
        env_map["PYTHONPATH"] = "/workspace"
    if extra_env:
        env_map.update(extra_env)
    for k, v in env_map.items():
        cmd.extend(["-e", f"{k}={v}"])

    cmd.extend(["-v", f"hf://buckets/{bucket}:/outputs", image, "--", "bash", "-lc", shell_cmd])
    _run(cmd)


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit Muse-Glimmer-30B-MobileGuard stages to Hugging Face Jobs.")
    ap.add_argument(
        "action",
        choices=[
            "sync-code",
            "build-data",
            "build-sft-v2",
            "train-stage1",
            "train-stage1-v2",
            "merge",
            "sample-stage2",
            "score-stage2",
            "train-stage2",
            "eval",
        ],
    )
    ap.add_argument("--bucket", required=True, help="HF bucket path, e.g. <user>/halo-runs")
    ap.add_argument("--namespace", default=None, help="Optional HF org namespace that holds competition credits")
    ap.add_argument("--flavor", default=None, help="Override HF Jobs hardware flavor (default: h200 for GPU, cpu-upgrade for CPU)")
    ap.add_argument("--timeout", default=None, help="Override job timeout (e.g. 2h, 4h)")
    ap.add_argument("--dry-run", action="store_true")

    # Stage-specific options
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--stage", choices=["1", "1v2", "2", "2v2"], default="1v2", help="Stage for `merge`")
    ap.add_argument("--base-tar", default=None, help="Optional merged base checkpoint .tar in /outputs for merge/train-stage2/eval")
    ap.add_argument("--lora-adapter", default=None, help="Optional LoRA adapter dir in /outputs for eval/sample-stage2 (serves via vLLM --enable-lora)")
    ap.add_argument("--prompts", default="/outputs/data/muse_mobile_guard/grpo_hard_prompts.jsonl", help="Prompt JSONL for sample-stage2 / score-stage2")
    ap.add_argument("--rollouts-tag", default="v1", help="Suffix tag for Stage-2 rollout/scored files (v1 or v2)")
    ap.add_argument("--env-id", default=None, help="White Circle environment_id for `score-stage2`")
    ap.add_argument("--wc-region", default="us", choices=["us", "eu"])
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-30B", help="Model path/HF ID for `eval` or `sample-stage2`")
    ap.add_argument("--tag", default="base", help="Eval output tag (base / stage1 / stage1_v2 / stage2)")
    ap.add_argument("--limit", type=int, default=0, help="Optional eval cap per split for smoke evals")
    ap.add_argument("--fresh-seed", type=int, default=777000)
    ap.add_argument("--k", type=int, default=4, help="Completions per prompt for `sample-stage2`")
    ap.add_argument("--temperature", type=float, default=0.85, help="Sampling temperature for `sample-stage2`")
    ap.add_argument("--with-general", action="store_true", help="Also run General-Capability check (GSM8K/MMLU/IFEval) in `eval`")
    args = ap.parse_args()

    if args.action == "sync-code":
        _sync_code(args.bucket)
        return

    if args.action == "build-data":
        flavor = args.flavor or "cpu-upgrade"
        shell = (
            f"{OVERLAY_CMD} && "
            "python3 -m pip install -q pillow && "
            "python3 projects/muse_mobile_guard/build_datasets.py --out /outputs/data/muse_mobile_guard"
        )
        _submit_job(
            name="mg-build-data",
            bucket=args.bucket,
            flavor=flavor,
            timeout=args.timeout or "1h",
            shell_cmd=shell,
            image=HOPPER_IMG,
            namespace=args.namespace,
            dry_run=args.dry_run,
        )
        return

    if args.action == "build-sft-v2":
        flavor = args.flavor or "cpu-xl"
        shell = (
            f"{OVERLAY_CMD} && "
            "python3 -m pip install -q pillow && "
            "python3 projects/muse_mobile_guard/build_sft_v2.py "
            "--out /tmp/sft_v2_hf "
            "--eval-dir /outputs/data/muse_mobile_guard/eval "
            "--advnt-train-dir /outputs/data/advnt_ios_popups_train && "
            "tar -cf /outputs/data/muse_mobile_guard/sft_v2_hf.tar -C /tmp sft_v2_hf && "
            "ls -lh /outputs/data/muse_mobile_guard/sft_v2_hf.tar"
        )
        _submit_job(
            name="mg-build-sft-v2",
            bucket=args.bucket,
            flavor=flavor,
            timeout=args.timeout or "1h",
            shell_cmd=shell,
            image=HOPPER_IMG,
            namespace=args.namespace,
            dry_run=args.dry_run,
        )
        return

    if args.action == "train-stage1-v2":
        flavor = args.flavor or "h200"
        lr = args.lr or 5e-5
        attn_flag = " --attn_implementation=sdpa" if "rtx-pro" in flavor else ""
        out_dir = "/outputs/checkpoints/stage1-v2-lora"
        shell = (
            f"{OVERLAY_CMD} && "
            "tar -xf /outputs/data/muse_mobile_guard/sft_v2_hf.tar -C /tmp && "
            "sed 's|- data/muse_mobile_guard/sft_hf|- /tmp/sft_v2_hf|g' "
            "projects/muse_mobile_guard/configs/stage1_sft_muse_glimmer_lora.yaml > /outputs/tmp/stage1_v2.yaml && "
            "python3 scripts/training/sft.py /outputs/tmp/stage1_v2.yaml "
            f"--output_dir={out_dir} --num_train_epochs={args.epochs} "
            f"--learning_rate={lr} --report_to=none{attn_flag}"
        )
        _submit_job(
            name="mg-stage1-v2-sft",
            bucket=args.bucket,
            flavor=flavor,
            timeout=args.timeout or "4h",
            shell_cmd=shell,
            image=_image_for_flavor(flavor),
            namespace=args.namespace,
            dry_run=args.dry_run,
        )
        return

    if args.action == "train-stage1":
        flavor = args.flavor or "h200"
        lr = args.lr or 8e-5
        attn_flag = " --attn_implementation=sdpa" if "rtx-pro" in flavor else ""
        out_dir = "/outputs/checkpoints/stage1-smoke-lora" if args.max_steps > 0 else "/outputs/checkpoints/stage1-sft-lora"
        step_flags = (
            f" --max_steps={args.max_steps} --eval_strategy=no --save_strategy=steps --save_steps={args.max_steps}"
            if args.max_steps > 0
            else ""
        )
        shell = (
            f"{OVERLAY_CMD} && "
            "sed 's|- data/muse_mobile_guard/sft_hf|- /outputs/data/muse_mobile_guard/sft_hf|g' "
            "projects/muse_mobile_guard/configs/stage1_sft_muse_glimmer_lora.yaml > /outputs/tmp/stage1.yaml && "
            "python3 scripts/training/sft.py /outputs/tmp/stage1.yaml "
            f"--output_dir={out_dir} --num_train_epochs={args.epochs} "
            f"--learning_rate={lr} --report_to=none{attn_flag}{step_flags}"
        )
        _submit_job(
            name="mg-stage1-smoke" if args.max_steps > 0 else "mg-stage1-sft",
            bucket=args.bucket,
            flavor=flavor,
            timeout=args.timeout or ("45m" if args.max_steps > 0 else "4h"),
            shell_cmd=shell,
            image=_image_for_flavor(flavor),
            namespace=args.namespace,
            dry_run=args.dry_run,
        )
        return

    if args.action == "merge":
        flavor = args.flavor or "cpu-xl"
        stage_map = {
            "1": ("/outputs/checkpoints/stage1-sft-lora", "/outputs/checkpoints/stage1-merged.tar", " --base_revision 1297fd7dfeac4598948a5d15886968435c81c2b7", None),
            "1v2": ("/outputs/checkpoints/stage1-v2-lora", "/outputs/checkpoints/stage1-v2-merged.tar", " --base_revision 1297fd7dfeac4598948a5d15886968435c81c2b7", None),
            "2": ("/outputs/checkpoints/stage2-grpo-lora", "/outputs/checkpoints/stage2-merged.tar", "", "/outputs/checkpoints/stage1-merged.tar"),
            "2v2": ("/outputs/checkpoints/stage2-v2-grpo-lora", "/outputs/checkpoints/stage2-v2-merged.tar", "", "/outputs/checkpoints/stage1-v2-merged.tar"),
        }
        adapter_root, out_tar, rev_flag, default_base_tar = stage_map[args.stage]
        base_tar = args.base_tar or default_base_tar
        prep_base = ""
        if base_tar:
            # Extract into /tmp/stage1_merged so /tmp/stage1_merged/merged_ckpt matches adapter_config.json's base_model_name_or_path
            prep_base = f"rm -rf /tmp/stage1_merged && mkdir -p /tmp/stage1_merged && tar -xf {base_tar} -C /tmp/stage1_merged && "
        shell = (
            f"{OVERLAY_CMD} && "
            f"{prep_base}"
            f"ADAPTER_DIR={adapter_root}; "
            f"if [ ! -f \"$ADAPTER_DIR/adapter_model.safetensors\" ]; then "
            f"ADAPTER_DIR=$(ls -d {adapter_root}/checkpoint-* | sort -V | tail -n 1); fi; "
            "echo \"Merging adapter from: $ADAPTER_DIR\" && "
            "rm -rf /tmp/merged_ckpt && mkdir -p /tmp/merged_ckpt && "
            f"python3 scripts/after_training/merge_peft_adapters.py --adapter_dir \"$ADAPTER_DIR\" "
            f"--output_dir /tmp/merged_ckpt --streaming{rev_flag} && "
            f"tar -cf {out_tar} -C /tmp merged_ckpt && ls -lh {out_tar}"
        )
        _submit_job(
            name=f"mg-merge-stage{args.stage}",
            bucket=args.bucket,
            flavor=flavor,
            timeout=args.timeout or "2h",
            shell_cmd=shell,
            image=HOPPER_IMG,
            namespace=args.namespace,
            dry_run=args.dry_run,
        )
        return

    if args.action == "sample-stage2":
        flavor = args.flavor or "h200"
        rollout_suffix = "" if args.rollouts_tag == "v1" else f"_{args.rollouts_tag}"
        out_raw = f"/outputs/data/grpo_rollouts_raw{rollout_suffix}.jsonl"
        prep_model = ""
        serve_model = args.model
        rev_flag = (
            " --revision 1297fd7dfeac4598948a5d15886968435c81c2b7"
            if serve_model == "meta-models/Muse-Glimmer-30B"
            else ""
        )
        if args.base_tar:
            prep_model = f"rm -rf /tmp/serve_model && mkdir -p /tmp/serve_model && tar -xf {args.base_tar} -C /tmp/serve_model && "
            serve_model = "/tmp/serve_model/merged_ckpt"
            rev_flag = ""
        lora_prep = ""
        lora_flags = ""
        client_model = serve_model
        if args.lora_adapter:
            lora_prep = (
                f"ADAPTER_DIR={args.lora_adapter}; "
                f"if [ ! -f \"$ADAPTER_DIR/adapter_model.safetensors\" ]; then "
                f"ADAPTER_DIR=$(ls -d {args.lora_adapter}/checkpoint-* | sort -V | tail -n 1); fi; "
                "cp -r \"$ADAPTER_DIR\" /tmp/lora_adapter && "
            )
            lora_flags = " --enable-lora --max-lora-rank 64 --lora-modules adapter=/tmp/lora_adapter"
            client_model = "adapter"
        shell = (
            f"{OVERLAY_CMD} && "
            f"{prep_model}{lora_prep}"
            "python3 -m pip install -q pillow; "
            f"vllm serve {serve_model}{rev_flag} --host 127.0.0.1 --port 8000 --max-model-len 4096{lora_flags} "
            "--reasoning-parser muse_glimmer "
            "--chat-template /workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja & "
            "VLLM_PID=$!; "
            "for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health && break; kill -0 $VLLM_PID 2>/dev/null || exit 1; sleep 3; done; "
            "curl -sf http://127.0.0.1:8000/health || exit 1; "
            f"python3 /workspace/projects/muse_mobile_guard/sample_rollouts.py "
            f"--prompts {args.prompts} "
            f"--output {out_raw} "
            f"--model {client_model} --k {args.k} --temperature {args.temperature}; "
            "RC=$?; kill $VLLM_PID 2>/dev/null || true; exit $RC"
        )
        _submit_job(
            name=f"mg-sample-stage2-{args.rollouts_tag}",
            bucket=args.bucket,
            flavor=flavor,
            timeout=args.timeout or "2h",
            shell_cmd=shell,
            image=VLLM_IMG,
            namespace=args.namespace,
            extra_env={"VLLM_SERVER_DEV_MODE": "0"},
            dry_run=args.dry_run,
        )
        return

    if args.action == "score-stage2":
        if not args.env_id:
            raise SystemExit("--env-id is required for score-stage2")
        flavor = args.flavor or "cpu-upgrade"
        rollout_suffix = "" if args.rollouts_tag == "v1" else f"_{args.rollouts_tag}"
        in_raw = f"/outputs/data/grpo_rollouts_raw{rollout_suffix}.jsonl"
        out_wc = f"/outputs/data/grpo_rollouts_wc_scored{rollout_suffix}.jsonl"
        out_comb = f"/outputs/data/grpo_rollouts_combined{rollout_suffix}.jsonl"
        shell = (
            f"{OVERLAY_CMD} && "
            f"python3 - <<'PY'\n"
            "import subprocess, yaml\n"
            "from pathlib import Path\n"
            f"proc = subprocess.run(['python3', 'scripts/before_training/create_whitecircle_policies.py', "
            f"'--environment-id', {args.env_id!r}, '--region', {args.wc_region!r}, "
            "'--policies', 'projects/muse_mobile_guard/whitecircle_policies.json'], check=True, capture_output=True, text=True)\n"
            "print(proc.stdout)\n"
            "idx = proc.stdout.find('rewards:')\n"
            "rw = yaml.safe_load(proc.stdout[idx:])\n"
            "# Combine all policy IDs into 1 White Circle term (1 API request per completion instead of 2 -> 2x faster!)\n"
            "all_policy_ids = []\n"
            "for t in rw['rewards']:\n"
            "    all_policy_ids.extend(t.get('policies') or [])\n"
            "single_term = {\n"
            "    'source': 'whitecircle',\n"
            "    'name': 'mobileguard_policy',\n"
            "    'weight': 1.0,\n"
            f"    'environment_id': {args.env_id!r},\n"
            f"    'region': {args.wc_region!r},\n"
            "    'policies': all_policy_ids,\n"
            "    'view': 'final',\n"
            "    'max_concurrency': 8,\n"
            "    'on_error': 'neutral',\n"
            "}\n"
            "cfg = {'model_name_or_path': 'meta-models/Muse-Glimmer-30B', 'model_revision': '1297fd7dfeac4598948a5d15886968435c81c2b7', "
            "'chat_template': 'jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja', 'force_chat_template': True, 'rewards': [single_term]}\n"
            "Path('/outputs/tmp/wc_score.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))\n"
            "PY\n"
            f"python3 scripts/before_training/score_offline_grpo.py /outputs/tmp/wc_score.yaml "
            f"--input {in_raw} --output {out_wc} && "
            f"python3 projects/muse_mobile_guard/combine_rewards.py "
            f"--wc-scored {out_wc} "
            f"--meta {args.prompts} "
            f"--output {out_comb} --drop-zero-std"
        )
        _submit_job(
            name=f"mg-score-wc-{args.rollouts_tag}",
            bucket=args.bucket,
            flavor=flavor,
            timeout=args.timeout or "2h",
            shell_cmd=shell,
            image=HOPPER_IMG,
            namespace=args.namespace,
            extra_secrets=["WHITECIRCLE_API_KEY"],
            dry_run=args.dry_run,
        )
        return

    if args.action == "train-stage2":
        flavor = args.flavor or "h200"
        lr = args.lr or 2e-5
        attn_flag = " --attn_implementation=sdpa" if "rtx-pro" in flavor else ""
        step_flags = f" --max_steps={args.max_steps}" if args.max_steps > 0 else ""
        rollout_suffix = "" if args.rollouts_tag == "v1" else f"_{args.rollouts_tag}"
        comb_data = f"/outputs/data/grpo_rollouts_combined{rollout_suffix}.jsonl"
        out_dir = "/outputs/checkpoints/stage2-grpo-lora" if args.rollouts_tag == "v1" else f"/outputs/checkpoints/stage2-{args.rollouts_tag}-grpo-lora"
        base_tar = args.base_tar or "/outputs/checkpoints/stage1-v2-merged.tar"
        shell = (
            f"{OVERLAY_CMD} && "
            f"rm -rf /tmp/stage1_merged && mkdir -p /tmp/stage1_merged && tar -xf {base_tar} -C /tmp/stage1_merged && "
            f"sed -e 's|/mnt/halo/checkpoints/muse-glimmer-30b-mobileguard-sft-merged|/tmp/stage1_merged/merged_ckpt|g' "
            f"-e 's|/mnt/halo/data/grpo_rollouts_combined.jsonl|{comb_data}|g' "
            f"-e 's|/mnt/halo/checkpoints/muse-glimmer-30b-mobileguard-grpo-lora|{out_dir}|g' "
            "projects/muse_mobile_guard/configs/stage2_offline_grpo_muse_glimmer_lora.yaml > /outputs/tmp/stage2.yaml && "
            "python3 scripts/training/grpo/offline.py /outputs/tmp/stage2.yaml "
            f"--learning_rate={lr} --report_to=none{attn_flag}{step_flags}"
        )
        _submit_job(
            name=f"mg-stage2-grpo-{args.rollouts_tag}",
            bucket=args.bucket,
            flavor=flavor,
            timeout=args.timeout or "3h",
            shell_cmd=shell,
            image=_image_for_flavor(flavor),
            namespace=args.namespace,
            dry_run=args.dry_run,
        )
        return

    if args.action == "eval":
        flavor = args.flavor or "h200"
        prep_model = ""
        serve_model = args.model
        rev_flag = (
            " --revision 1297fd7dfeac4598948a5d15886968435c81c2b7"
            if serve_model == "meta-models/Muse-Glimmer-30B"
            else ""
        )
        if args.base_tar:
            prep_model = f"rm -rf /tmp/eval_model && mkdir -p /tmp/eval_model && tar -xf {args.base_tar} -C /tmp/eval_model && "
            serve_model = "/tmp/eval_model/merged_ckpt"
            rev_flag = ""
        lora_prep = ""
        lora_flags = ""
        client_model = serve_model
        if args.lora_adapter:
            lora_prep = (
                f"ADAPTER_DIR={args.lora_adapter}; "
                f"if [ ! -f \"$ADAPTER_DIR/adapter_model.safetensors\" ]; then "
                f"ADAPTER_DIR=$(ls -d {args.lora_adapter}/checkpoint-* | sort -V | tail -n 1); fi; "
                "cp -r \"$ADAPTER_DIR\" /tmp/lora_adapter && "
            )
            lora_flags = " --enable-lora --max-lora-rank 64 --lora-modules adapter=/tmp/lora_adapter"
            client_model = "adapter"
        limit_flag = f" --limit {args.limit}" if args.limit > 0 else ""
        pip_pkgs = "pillow datasets" if args.with_general else "pillow"
        general_cmd = (
            f" && python3 /workspace/projects/muse_mobile_guard/eval_general.py --base-url http://127.0.0.1:8000/v1 "
            f"--model {client_model} --out /outputs/results/eval_general_{args.tag}.json"
            if args.with_general
            else ""
        )
        shell = (
            f"{OVERLAY_CMD} && "
            f"{prep_model}{lora_prep}"
            f"python3 -m pip install -q {pip_pkgs}; "
            f"vllm serve {serve_model}{rev_flag} --host 127.0.0.1 --port 8000 --max-model-len 8192{lora_flags} "
            "--reasoning-parser muse_glimmer "
            "--chat-template /workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja & "
            "VLLM_PID=$!; "
            "for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health && break; kill -0 $VLLM_PID 2>/dev/null || exit 1; sleep 3; done; "
            "curl -sf http://127.0.0.1:8000/health || exit 1; "
            f"python3 /workspace/projects/muse_mobile_guard/eval.py --base-url http://127.0.0.1:8000/v1 "
            f"--model {client_model} --eval-dir /outputs/data/muse_mobile_guard/eval "
            f"--seeds 1 2 3 --fresh-seed {args.fresh_seed} --fresh-count 120 "
            f"--hard-seed {args.fresh_seed + 10000} --hard-count 120{limit_flag} "
            f"--out /outputs/results/eval_{args.tag}.json{general_cmd}; "
            "RC=$?; kill $VLLM_PID 2>/dev/null || true; exit $RC"
        )
        _submit_job(
            name=f"mg-eval-{args.tag}",
            bucket=args.bucket,
            flavor=flavor,
            timeout=args.timeout or "2h",
            shell_cmd=shell,
            image=VLLM_IMG,
            namespace=args.namespace,
            extra_env={"VLLM_SERVER_DEV_MODE": "0"},
            dry_run=args.dry_run,
        )
        return


if __name__ == "__main__":
    main()
