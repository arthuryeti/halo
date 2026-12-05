#!/usr/bin/env bash
# Single-command reproducible 3-seed evaluation for Muse-Glimmer-30B-MobileGuard (or Base).
# Usage:
#   bash projects/muse_mobile_guard/reproduce_eval.sh arthuryeti/Muse-Glimmer-30B-MobileGuard results/eval_final.json
#   bash projects/muse_mobile_guard/reproduce_eval.sh meta-models/Muse-Glimmer-30B results/eval_base.json

set -euo pipefail

MODEL="${1:-arthuryeti/Muse-Glimmer-30B-MobileGuard}"
OUT_JSON="${2:-results/eval_repro.json}"
GEN_JSON="${OUT_JSON%.json}_general.json"

REV_FLAG=""
if [ "$MODEL" = "meta-models/Muse-Glimmer-30B" ]; then
  REV_FLAG="--revision 1297fd7dfeac4598948a5d15886968435c81c2b7"
fi

vllm serve "$MODEL" $REV_FLAG \
  --host 127.0.0.1 --port 8000 --max-model-len 8192 \
  --reasoning-parser muse_glimmer \
  --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  kill -0 "$VLLM_PID" 2>/dev/null || exit 1
  sleep 3
done
curl -sf http://127.0.0.1:8000/health >/dev/null

python3 projects/muse_mobile_guard/eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model "$MODEL" \
  --hf-eval-repo arthuryeti/muse-mobileguard-data \
  --seeds 1 2 3 \
  --fresh-seed 777000 --fresh-count 120 \
  --hard-seed 787000 --hard-count 120 \
  --out "$OUT_JSON"

python3 projects/muse_mobile_guard/eval_general.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model "$MODEL" \
  --out "$GEN_JSON"
