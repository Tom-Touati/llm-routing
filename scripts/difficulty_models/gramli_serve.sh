#!/usr/bin/env bash
# Serve Qwen3-8B Q4_K_M with the Gramli complexity-scorer LoRA (llama.cpp, GPU) on port 8097.
#   bash scripts/difficulty_models/gramli_serve.sh [ngl] [parallel] [ctx_total]
# The LoRA GGUF is built once: tensors `base_model.model.model.unembed_tokens.*` renamed to `base_model.model.lm_head.*`,
# then ~/llama.cpp/convert_lora_to_gguf.py <adapter_dir> --base-model-id Qwen/Qwen3-8B --outtype f16.
set -euo pipefail
NGL=${1:-99}; PAR=${2:-16}; CTX=${3:-32768}
MODEL=$(readlink -f ~/llm_routing/models/qwen3-8b.gguf)
LORA=${LORA:-/opt/dlami/nvme/gramli/gramli-lora-f16.gguf}
docker rm -f llmr_gramli >/dev/null 2>&1 || true
docker run -d --name llmr_gramli --gpus all -p 127.0.0.1:8097:8097 -v "$MODEL":/model.gguf:ro -v "$LORA":/lora.gguf:ro \
  -v ~/.nv_cache:/root/.nv ghcr.io/ggml-org/llama.cpp:server-cuda -m /model.gguf --lora /lora.gguf --port 8097 \
  --host 0.0.0.0 -ngl "$NGL" --parallel "$PAR" -c "$CTX" --kv-unified -ctk q8_0 -ctv q8_0 --jinja --flash-attn on \
  --cont-batching --cache-ram 512 >/dev/null
for _ in $(seq 1 120); do
  curl -sf http://127.0.0.1:8097/health >/dev/null && { echo "gramli server ready"; exit 0; }
  sleep 2
done
docker logs --tail 30 llmr_gramli; exit 1
