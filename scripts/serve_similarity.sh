#!/usr/bin/env bash
set -euo pipefail

exec python -m vllm.entrypoints.openai.api_server \
    --host 127.0.0.1 \
    --port 6666 \
    --model "${JUDGE_MODEL_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}" \
    --served-model-name similarity \
    --max-model-len 4096 \
    "$@"
