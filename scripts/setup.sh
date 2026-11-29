#!/usr/bin/env bash
# One-time pod setup, run as root from the repo root. Installs everything the run may
# need, because agents cannot install anything later. Not yet tested on RunPod.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y tmux git build-essential cmake ninja-build clang lld gdb valgrind linux-tools-generic \
  stockfish curl iproute2 util-linux python3-pip python3-dev pkg-config libopenblas-dev zstd pigz || \
apt-get install -y tmux git build-essential cmake stockfish curl iproute2 util-linux python3-pip zstd
if ! command -v node >/dev/null; then
  curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
  apt-get install -y nodejs
fi
npm install -g @anthropic-ai/claude-code
# Tools agents may use for their own code (no chess content).
python3 -m pip install --break-system-packages numpy numba cython pybind11 psutil pytest 2>/dev/null || \
  python3 -m pip install numpy numba cython pybind11 psutil pytest
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
# Chess rules library for the harness's referee only, readable by root alone.
mkdir -p /opt/harness-libs
python3 -m pip install --target /opt/harness-libs chess
chmod 700 /opt/harness-libs
mkdir -p logs data checkpoints audit
echo "Setup done."
