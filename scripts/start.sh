#!/usr/bin/env bash
# Start (or restart after a pod reboot) the dashboard and the supervisor in tmux, as root.
# Secrets come from the pod's environment (RunPod secrets) or, failing that, from .env.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
RUN='if [ -f .env ]; then set -a; . ./.env; set +a; fi;'
for v in ANTHROPIC_API_KEY DASH_KEY; do
  if [ -z "${!v:-}" ] && ! grep -qs "^$v=." .env; then echo "$v is not set"; exit 1; fi
done
tmux has-session -t dash 2>/dev/null || tmux new-session -d -s dash \
  "$RUN while true; do python3 -m harness.dashboard >>logs/dashboard.log 2>&1; sleep 5; done"
tmux has-session -t sup 2>/dev/null || tmux new-session -d -s sup \
  "$RUN while true; do python3 -m harness.supervisor >>logs/supervisor.log 2>&1; sleep 10; done"
echo "Started. Dashboard on port $(python3 -c 'import json;print(json.load(open("config.json"))["dashboard_port"])')."
