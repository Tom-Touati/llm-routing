#!/usr/bin/env bash
# "Model's-eye" embedding: mean-pooled hidden states of Qwen3-0.6B for every benchmark prompt
# (requested by the representation work-stream). Run with nothing else on the GPU.
# Output: data/cache/emb_server_qwen3-0.6b-hidden.npz
cd ~/llm_routing
docker rm -f llmr_embed_q06 >/dev/null 2>&1
docker run -d --name llmr_embed_q06 --gpus all -p 127.0.0.1:8097:8097 \
  -v "$(readlink -f models/qwen3-0.6b.gguf)":/model.gguf:ro -v ~/.nv_cache:/root/.nv \
  ghcr.io/ggml-org/llama.cpp:server-cuda -m /model.gguf --port 8097 --host 0.0.0.0 -ngl 99 \
  --embeddings --pooling mean --parallel 1 -c 8192 -b 8192 -ub 8192 >/dev/null
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8097/health >/dev/null && break; sleep 2; done
.venv/bin/python scripts/embed_all.py --backend server --embedders "qwen3-0.6b-hidden@http://127.0.0.1:8097" > runs/logs/embed_hidden.log 2>&1
docker rm -f llmr_embed_q06 >/dev/null 2>&1
ls -la data/cache/emb_server_qwen3-0.6b-hidden.npz && echo EMBED_HIDDEN_DONE
