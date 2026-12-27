#!/usr/bin/env bash
# Set up the pinned SN120 Qwen4-35B-A3B miner training environment.
#
#   bash v2/miner/setup-qwen4-miner.sh [venv_dir]      (default: ./.venv-qwen4)
#
# Needs Python 3.12 and an NVIDIA GPU with a driver that supports CUDA 13.0.
# Creates a fresh virtualenv; it does not touch any existing environment.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${1:-.venv-qwen4}"
PYTHON="${PYTHON:-python3.12}"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"

if [ -e "$VENV" ]; then
  echo "refusing to reuse existing $VENV; pass a new directory" >&2
  exit 2
fi

"$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
# torch 2.13.0 as the CUDA 13.0 build (2.13.0+cu130) used by the live trainer.
"$VENV/bin/python" -m pip install --index-url "$TORCH_INDEX" "torch==2.13.0"
"$VENV/bin/python" -m pip install -r "$HERE/requirements-qwen4.txt"

"$VENV/bin/python" - <<'PY'
import importlib.metadata as m
for name in ["torch", "transformers", "flash-linear-attention", "fla-core", "tiktoken", "kernels", "safetensors"]:
    print(f"{name}=={m.version(name)}")
import torch, fla  # noqa: F401
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu available", torch.cuda.is_available())
print("Qwen4 training environment ready")
PY

cat <<'EOF'

Rollouts/serving: use the same vLLM image as the SN120 eval pods:
  docker pull vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
Load the Qwen4 tokenizer with trust_remote_code=True (it ships tokenization_qwen4.py).
EOF
