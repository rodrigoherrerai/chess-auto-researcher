#!/usr/bin/env bash
# Entry point kept alive by the supervisor. Restart-safe: pipeline.py resumes from checkpoints/pipeline/state.json.
set -uo pipefail
cd "$(dirname "$0")/.."
[ -x engine/uci ] || bash engine/build.sh || { echo "build failed"; sleep 600; exit 1; }
exec python3 -u run/pipeline.py
