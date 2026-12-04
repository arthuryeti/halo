"""End-to-end Modal B200 runner for Muse-Glimmer-30B-MobileGuard (Halo 1.3.0 + White Circle).

Prerequisites (run once locally):
  uv tool install modal && modal setup
  modal secret create huggingface-secret HF_TOKEN=hf_...
  modal secret create whitecircle-secret WHITECIRCLE_API_KEY=wcus-...

Usage examples (run from repo root `/Users/arthuritey/Sites/halo-private`):
  # 1. Build datasets directly onto Modal Volume (fast cloud bandwidth, zero local disk bloat)
  modal run projects/muse_mobile_guard/modal_runner.py::build_data

  # 2. 10-step Stage-1 VLM SFT smoke test (~$1.50 on 1x B200)
  modal run projects/muse_mobile_guard/modal_runner.py::train_stage1 --max-steps 10

  # 3. Full Stage-1 VLM SFT (~45-60 min on 1x B200)
  modal run projects/muse_mobile_guard/modal_runner.py::train_stage1

  # 4. Merge Stage-1 LoRA into a full Muse-Glimmer-30B checkpoint
  modal run projects/muse_mobile_guard/modal_runner.py::merge_adapter \
      --adapter /mnt/halo/checkpoints/muse-glimmer-30b-mobileguard-sft-lora \
      --output /mnt/halo/checkpoints/muse-glimmer-30b-mobileguard-sft-merged

  # 5. Sample Stage-2 candidate rollouts via vLLM on 1x B200
  modal run projects/muse_mobile_guard/modal_runner.py::sample_stage2_rollouts

  # 6. Score rollouts with White Circle (`score_offline_grpo.py`) + fuse objective rewards
  modal run projects/muse_mobile_guard/modal_runner.py::score_stage2_whitecircle \
      --env-id <YOUR_WC_ENV_ID>

  # 7. Train Stage-2 Offline GRPO (LoRA) on merged Stage-1 checkpoint
  modal run projects/muse_mobile_guard/modal_runner.py::train_stage2_grpo

  # 8. Evaluate any checkpoint (base, stage1, stage2) via vLLM across 3 seeds
  modal run projects/muse_mobile_guard/modal_runner.py::eval_model \
      --model-path meta-models/Muse-Glimmer-30B \
      --tag base
"""

from __future__ import annotations

import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "halo-muse-glimmer-mobileguard"
REPO_ROOT = Path(__file__).resolve().parents[2]
VOLUME_NAME = "halo-muse-mobileguard"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Sync our updated competition branch checkout onto /workspace so Dec 2-4 Muse Glimmer code & our project files
# override the older Halo 1.3.0 copy baked inside the base image.
IGNORE_PATTERNS = [
    ".git",
    "__pycache__",
    "*.pyc",
    "checkpoints",
    "data",
    "results",
    ".venv",
    "*.png",
    "*.jpg",
]

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --no-cache-dir 'whitehalo==1.3.0' pillow")
    .add_local_dir(str(REPO_ROOT), remote_path="/workspace", ignore=IGNORE_PATTERNS)
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' pillow")
    .add_local_dir(str(REPO_ROOT / "projects"), remote_path="/workspace/projects", ignore=IGNORE_PATTERNS)
    .add_local_dir(
        str(REPO_ROOT / "jinja-templates"), remote_path="/workspace/jinja-templates", ignore=IGNORE_PATTERNS
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
)


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "data", "results"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _wait_for_vllm(url: str = "http://127.0.0.1:8000/health", timeout_s: int = 600) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError(f"vLLM server did not become healthy at {url} within {timeout_s}s")


@app.function(
    image=train_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def build_data(
    ac_train: int = 1800,
    mg_train: int = 1200,
    replay_train: int = 450,
    grpo_prompts: int = 600,
    ac_eval: int = 150,
    screenspot_eval: int = 300,
    mg_eval: int = 180,
) -> None:
    _ensure_dirs()
    os.chdir("/workspace")
    subprocess.run(
        [
            "python3",
            "projects/muse_mobile_guard/build_datasets.py",
            "--out",
            "/mnt/halo/data/muse_mobile_guard",
            "--ac-train",
            str(ac_train),
            "--mg-train",
            str(mg_train),
            "--replay-train",
            str(replay_train),
            "--grpo-prompts",
            str(grpo_prompts),
            "--ac-eval",
            str(ac_eval),
            "--screenspot-eval",
            str(screenspot_eval),
            "--mg-eval",
            str(mg_eval),
        ],
        check=True,
    )
    volume.commit()


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def train_stage1(
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    learning_rate: float = 8e-5,
    output_dir: str = "/mnt/halo/checkpoints/muse-glimmer-30b-mobileguard-sft-lora",
) -> None:
    _ensure_dirs()
    os.chdir("/workspace")
    # Write a runtime config pointing dataset -> Modal Volume Arrow dataset
    cfg_src = Path("projects/muse_mobile_guard/configs/stage1_sft_muse_glimmer_lora.yaml").read_text()
    cfg_txt = cfg_src.replace("- data/muse_mobile_guard/sft_hf", "- /mnt/halo/data/muse_mobile_guard/sft_hf")
    runtime_cfg = Path("/mnt/halo/tmp/stage1_runtime.yaml")
    runtime_cfg.write_text(cfg_txt)

    cmd = [
        "python3",
        "scripts/training/sft.py",
        str(runtime_cfg),
        f"--output_dir={output_dir}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        "--report_to=none",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
        cmd.append("--eval_strategy=no")
        cmd.append("--save_strategy=steps")
        cmd.append(f"--save_steps={max_steps}")

    subprocess.run(cmd, check=True)
    volume.commit()


@app.function(
    image=train_image,
    cpu=4,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def merge_adapter(
    adapter: str = "/mnt/halo/checkpoints/muse-glimmer-30b-mobileguard-sft-lora",
    output: str = "/mnt/halo/checkpoints/muse-glimmer-30b-mobileguard-sft-merged",
    base_revision: str = "1297fd7dfeac4598948a5d15886968435c81c2b7",
) -> None:
    _ensure_dirs()
    os.chdir("/workspace")
    cmd = [
        "python3",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        adapter,
        "--output_dir",
        output,
        "--streaming",
    ]
    if base_revision:
        cmd.extend(["--base_revision", base_revision])
    subprocess.run(cmd, check=True)
    volume.commit()


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def sample_stage2_rollouts(
    model_path: str = "/mnt/halo/checkpoints/muse-glimmer-30b-mobileguard-sft-merged",
    k: int = 4,
    temperature: float = 0.8,
) -> None:
    _ensure_dirs()
    os.chdir("/workspace")
    tpl = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
    srv = subprocess.Popen(
        [
            "vllm",
            "serve",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--max-model-len",
            "4096",
            "--reasoning-parser",
            "muse_glimmer",
            "--chat-template",
            tpl,
        ]
    )
    try:
        _wait_for_vllm()
        subprocess.run(
            [
                "python3",
                "projects/muse_mobile_guard/sample_rollouts.py",
                "--prompts",
                "/mnt/halo/data/muse_mobile_guard/grpo_prompts.jsonl",
                "--output",
                "/mnt/halo/data/grpo_rollouts_raw.jsonl",
                "--model",
                model_path,
                "--k",
                str(k),
                "--temperature",
                str(temperature),
            ],
            check=True,
        )
    finally:
        srv.terminate()
        srv.wait(timeout=30)
    volume.commit()


@app.function(
    image=train_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=2 * 3600,
)
def score_stage2_whitecircle(env_id: str, region: str = "us") -> None:
    import yaml

    _ensure_dirs()
    os.chdir("/workspace")

    # 1. Create / sync policies in White Circle and parse printed YAML rewards block
    proc = subprocess.run(
        [
            "python3",
            "scripts/before_training/create_whitecircle_policies.py",
            "--environment-id",
            env_id,
            "--region",
            region,
            "--policies",
            "projects/muse_mobile_guard/whitecircle_policies.json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    print(proc.stdout)
    # Extract the `rewards:` block printed by create_whitecircle_policies.py
    idx = proc.stdout.find("rewards:")
    if idx == -1:
        raise RuntimeError(f"Could not find rewards: block in output:\n{proc.stdout}")
    rewards_yaml = yaml.safe_load(proc.stdout[idx:])
    for term in rewards_yaml.get("rewards", []):
        if term.get("name") == "mobileguard_precision":
            term["weight"] = 0.5
        else:
            term["weight"] = 1.0
        term["max_concurrency"] = 8
        term["on_error"] = "neutral"

    score_cfg = {
        "model_name_or_path": "meta-models/Muse-Glimmer-30B",
        "model_revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
        "chat_template": "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        "force_chat_template": True,
        "rewards": rewards_yaml["rewards"],
    }
    score_cfg_path = Path("/mnt/halo/tmp/stage2_score_runtime.yaml")
    score_cfg_path.write_text(yaml.safe_dump(score_cfg, sort_keys=False))

    # 2. Score all Stage-2 rollouts through Halo's native White Circle offline scorer
    subprocess.run(
        [
            "python3",
            "scripts/before_training/score_offline_grpo.py",
            str(score_cfg_path),
            "--input",
            "/mnt/halo/data/grpo_rollouts_raw.jsonl",
            "--output",
            "/mnt/halo/data/grpo_rollouts_wc_scored.jsonl",
        ],
        check=True,
    )

    # 3. Fuse White Circle policy scores + deterministic MobileGuard objective rewards
    subprocess.run(
        [
            "python3",
            "projects/muse_mobile_guard/combine_rewards.py",
            "--wc-scored",
            "/mnt/halo/data/grpo_rollouts_wc_scored.jsonl",
            "--meta",
            "/mnt/halo/data/muse_mobile_guard/grpo_prompts.jsonl",
            "--output",
            "/mnt/halo/data/grpo_rollouts_combined.jsonl",
            "--drop-zero-std",
        ],
        check=True,
    )
    volume.commit()


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_stage2_grpo(
    max_steps: int = -1,
    learning_rate: float = 2e-5,
) -> None:
    _ensure_dirs()
    os.chdir("/workspace")
    cmd = [
        "python3",
        "scripts/training/grpo/offline.py",
        "projects/muse_mobile_guard/configs/stage2_offline_grpo_muse_glimmer_lora.yaml",
        f"--learning_rate={learning_rate}",
        "--report_to=none",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    subprocess.run(cmd, check=True)
    volume.commit()


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def eval_model(
    model_path: str = "meta-models/Muse-Glimmer-30B",
    tag: str = "base",
    limit: int = 0,
    fresh_seed: int = 777000,
    fresh_count: int = 120,
) -> None:
    _ensure_dirs()
    os.chdir("/workspace")
    tpl = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
    vllm_cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--max-model-len",
        "4096",
        "--reasoning-parser",
        "muse_glimmer",
        "--chat-template",
        tpl,
    ]
    if model_path == "meta-models/Muse-Glimmer-30B":
        vllm_cmd.extend(["--revision", "1297fd7dfeac4598948a5d15886968435c81c2b7"])

    srv = subprocess.Popen(vllm_cmd)
    try:
        _wait_for_vllm()
        eval_cmd = [
            "python3",
            "projects/muse_mobile_guard/eval.py",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            model_path,
            "--eval-dir",
            "/mnt/halo/data/muse_mobile_guard/eval",
            "--seeds",
            "1",
            "2",
            "3",
            "--fresh-seed",
            str(fresh_seed),
            "--fresh-count",
            str(fresh_count),
            "--out",
            f"/mnt/halo/results/eval_{tag}.json",
        ]
        if limit > 0:
            eval_cmd.extend(["--limit", str(limit)])
        subprocess.run(eval_cmd, check=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)
    volume.commit()
