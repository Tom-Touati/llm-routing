#!/usr/bin/env bash
# Idempotent setup of the research box. Safe to re-run after a spot interruption or type switch.
#   ~/llm_routing         project code (pushed from the workstation)
#   ~/llama.cpp           llama.cpp built with CUDA for T4 (7.5) and A10G (8.6)
#   ~/llm_routing/.venv   Python env (uv)
set -euo pipefail
cd ~
bash ~/llm_routing/scripts/detect_machine.sh

# --- system packages
if ! command -v cmake >/dev/null || ! command -v tmux >/dev/null; then
  sudo apt-get update -y -qq && sudo apt-get install -y -qq build-essential cmake git tmux curl jq libcurl4-openssl-dev >/dev/null
fi

# --- uv + python env
if ! command -v uv >/dev/null && [ ! -x ~/.local/bin/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
cd ~/llm_routing
if [ ! -x .venv/bin/python ]; then uv venv --python 3.11 .venv; fi
uv pip install --python .venv/bin/python -q -e ".[research,dev]" "lm-eval[ifeval]" langdetect immutabledict nltk
.venv/bin/python - <<'PY'
import nltk
for pkg in ("punkt", "punkt_tab"):
    try: nltk.download(pkg, quiet=True)
    except Exception as e: print("nltk", pkg, e)
PY

# --- llama.cpp with CUDA (needs nvcc; Deep Learning AMIs ship it under /usr/local/cuda)
export PATH="/usr/local/cuda/bin:$PATH"
if [ ! -x ~/llama.cpp/build/bin/llama-server ]; then
  if ! command -v nvcc >/dev/null; then echo "nvcc not found: install CUDA toolkit or use the docker image" >&2; exit 2; fi
  [ -d ~/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
  cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;86" -DLLAMA_CURL=ON -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build ~/llama.cpp/build -j"$(nproc)" --target llama-server llama-bench llama-cli >/dev/null
fi
~/llama.cpp/build/bin/llama-server --version 2>&1 | head -2
echo BOOTSTRAP_OK
