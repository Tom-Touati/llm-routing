#!/usr/bin/env bash
# Idempotent setup of the research box. Safe to re-run after a spot interruption or type switch.
#   ~/llm_routing         project code (pushed from the workstation)
#   ~/llm_routing/.venv   Python env (uv)
#   llama.cpp             official CUDA server image (docker, nvidia runtime) - no local CUDA toolkit needed;
#                         falls back to a source build if docker/nvidia runtime is unavailable but nvcc is.
set -euo pipefail
cd ~
bash ~/llm_routing/scripts/detect_machine.sh

command -v jq >/dev/null || { sudo apt-get update -y -qq && sudo apt-get install -y -qq jq tmux >/dev/null; }

# --- uv + python env
if ! command -v uv >/dev/null && [ ! -x ~/.local/bin/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi
export PATH="$HOME/.local/bin:$PATH"
cd ~/llm_routing
[ -x .venv/bin/python ] || uv venv -q --python 3.11 .venv
uv pip install -q --python .venv/bin/python -e ".[${EXTRAS:-research,dev,demo}]" nltk langdetect immutabledict
.venv/bin/python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt','punkt_tab')]" || true

# --- llama.cpp server
IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda
if docker info 2>/dev/null | grep nvidia >/dev/null; then
  docker image inspect $IMAGE >/dev/null 2>&1 || docker pull -q $IMAGE
  echo "llama.cpp: docker $IMAGE"
  docker run --rm --gpus all --entrypoint /app/llama-server $IMAGE --version 2>&1 | tail -2 || true
elif command -v nvcc >/dev/null || [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
  if [ ! -x ~/llama.cpp/build/bin/llama-server ]; then
    [ -d ~/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
    cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;86" -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build ~/llama.cpp/build -j"$(nproc)" --target llama-server llama-bench >/dev/null
  fi
else
  echo "no docker nvidia runtime and no nvcc: cannot serve on GPU" >&2; exit 2
fi
echo BOOTSTRAP_OK
