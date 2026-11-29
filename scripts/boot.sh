#!/usr/bin/env bash
# Runs as root every time the pod's container starts. The container disk is wiped on a
# restart, so this reinstalls the tools and restarts the run; state comes back from GitHub
# (cloned by the pod's start command) and training data from the persistent volume.
set -uo pipefail
cd "$(dirname "$0")/.."
exec >>/var/log/chess-zero-boot.log 2>&1
echo "== boot $(date -u +%FT%TZ)"
if [ ! -f /opt/.chess-zero-setup-done ]; then
  for attempt in 1 2 3; do
    bash scripts/setup.sh && { touch /opt/.chess-zero-setup-done; break; }
    echo "setup attempt $attempt failed"; sleep 30
  done
fi
[ -f /opt/.chess-zero-setup-done ] || { echo "setup failed; not starting"; exit 1; }
bash scripts/start.sh
