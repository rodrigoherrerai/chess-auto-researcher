#!/usr/bin/env bash
# Commit code, journal, metrics and best weights, and push. Run by the supervisor as root.
# The GitHub token comes from the environment and is never written to disk.
# Refuses to commit anything that looks like a credential, because agents write these files.
set -euo pipefail
cd "$(dirname "$0")/.."
git add -A
leak=""
staged() { git diff --cached --name-only -z; }
hits=$(staged | xargs -0 -r grep -I -l -E \
  -e 'sk-ant-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|rpa_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----' \
  -- 2>/dev/null || true)
[ -n "$hits" ] && leak="a file matches a known key format ($(echo "$hits" | head -1))"
for name in ANTHROPIC_API_KEY GITHUB_TOKEN DASH_KEY RUNPOD_API_KEY TELEGRAM_BOT_TOKEN; do
  value="${!name:-}"
  [ "${#value}" -ge 12 ] || continue
  hits=$(staged | xargs -0 -r grep -I -l -F -e "$value" -- 2>/dev/null || true)
  [ -n "$hits" ] && leak="a file contains the value of $name ($(echo "$hits" | head -1))"
done
if [ -n "$leak" ]; then
  git reset -q
  echo "refusing to commit: $leak. Remove it from the working tree, then the next sync will proceed." >&2
  exit 3
fi
if ! git diff --cached --quiet; then
  git -c user.name="chess-zero-run" -c user.email="run@localhost" commit -q -m "run: sync $(date -u +%Y-%m-%dT%H:%MZ)"
fi
if [ -n "${GITHUB_TOKEN:-}" ]; then
  git -c credential.helper= -c credential.helper='!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f' push -q origin HEAD
else
  git push -q origin HEAD
fi
