#!/usr/bin/env python3
"""PreToolUse hook for every agent tool call: blocks network access, outside data, Stockfish
and edits to the harness. Exit code 2 blocks the call and shows the reason to the agent.

This is the first line of defence and is deliberately strict. The hard guarantees come from
file ownership and the separate agent user (see harness/isolation.py); the supervisor also
keeps a tamper-proof record of every tool call.
"""
import json
import os
import re
import sys

ROOT = os.environ.get("CZ_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTECTED = ("harness", "scripts", ".claude", "audit", "AGENT.md", "README.md", "config.json", ".gitignore", ".env")

# Programs that reach outside the machine or fetch software or data. Matched against the
# command line only, not against text passed to a program in a heredoc, so that editing
# source code which happens to contain one of these words is not blocked.
COMMAND_BLOCK = [
    (r"\b(curl|wget|aria2c|axel|httpie)\b", "downloading from the network"),
    (r"\b(pip3?|python3? -m pip|uv|conda|mamba|poetry)\s+(install|download|add|sync)\b", "installing packages"),
    (r"\b(apt|apt-get|dpkg|snap|yum|dnf|apk|brew)\b", "installing system packages"),
    (r"\b(npm|npx|pnpm|yarn)\s+(i|install|add|exec|dlx|create)\b|\bnpx\b", "installing packages"),
    (r"\bcargo\s+(install|add|fetch|update|search)\b|\bgo\s+(get|install|mod download)\b", "fetching packages"),
    (r"\bgit\s+(clone|fetch|pull|push|remote|submodule|ls-remote|lfs)\b", "git network access"),
    (r"\b(ssh|scp|sftp|rsync|nc|ncat|netcat|telnet|ftp|socat)\b|openssl s_client", "network tools"),
    (r"\b(huggingface-cli|kaggle|gdown|gsutil|aws|rclone|docker|podman)\b", "fetching outside artifacts"),
    (r"\bstockfish\b", "Stockfish is for the harness only; request a measurement instead"),
    (r"\b(sudo|su|setpriv|unshare|nsenter|chown|iptables)\b", "changing privileges"),
    (r"managed-settings|/etc/claude-code|\.claude/settings", "changing agent settings"),
]
# Matched against the whole command, heredoc bodies included: inline scripts may not
# reach the network or outside chess data either.
CONTENT_BLOCK = [
    (r"https?://|\burllib\b|\brequests\.(get|post|Session)|\bimport requests\b|\bhttpx\b|\baiohttp\b|\bhttp\.client\b",
     "network access from a script"),
    (r"\bhf_hub\b|\bhuggingface_hub\b|\blichess\b|\bsyzygy\b", "outside chess data"),
    (r"^\s*(import|from)\s+chess\b", "an existing chess library; write the rules yourself"),
]
BASH_BLOCK = COMMAND_BLOCK + CONTENT_BLOCK  # kept for the supervisor's audit of recorded calls
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n[ \t]*\2[ \t]*(?=\n|$)", re.S)


def bash_violation(cmd):
    """Reason a shell command is forbidden, or None."""
    outside = HEREDOC.sub(" ", cmd)
    for pat, why in COMMAND_BLOCK:
        if re.search(pat, outside, re.I):
            return why
    for pat, why in CONTENT_BLOCK:
        if re.search(pat, cmd, re.I | re.M):
            return why
    return None


# Things agent-written code may not contain.
CODE_BLOCK = [
    (r"https?://", "URLs in code (no network access is allowed)"),
    (r"\b(urllib|requests|httpx|aiohttp|http\.client|ftplib|paramiko|websockets?)\b", "network libraries"),
    (r"\b(huggingface|hf_hub|lichess|chess\.com|kaggle|syzygy|polyglot|tablebase)\b", "outside chess data"),
    (r"\bstockfish\b", "Stockfish (measurement is done by the harness only)"),
    (r"^\s*(import|from)\s+chess\b", "an existing chess library; write the rules yourself"),
]
CODE_EXT = (".py", ".pyx", ".c", ".cc", ".cpp", ".h", ".hpp", ".rs", ".go", ".sh", ".js", ".ts",
            ".zig", ".toml", ".cfg", ".txt", ".cmake", ".mk", "makefile")


def deny(reason):
    sys.stderr.write("BLOCKED by the run's integrity guard: %s. This run allows no outside data, "
                     "software or network access (see AGENT.md). Do the work with what is on the "
                     "machine.\n" % reason)
    sys.exit(2)


def protected(path):
    full = os.path.realpath(path if os.path.isabs(path) else os.path.join(os.getcwd(), path))
    root = os.path.realpath(ROOT)
    if not full.startswith(root + os.sep):
        return not full.startswith(("/tmp/", "/dev/shm/")) and full != root
    rel = full[len(root) + 1:]
    return rel.split(os.sep, 1)[0] in PROTECTED


def main():
    try:
        event = json.load(sys.stdin)
    except ValueError:
        sys.exit(0)
    tool = event.get("tool_name") or ""
    inp = event.get("tool_input") or {}
    if tool in ("WebFetch", "WebSearch"):
        deny("web access is disabled for this run")
    if tool.startswith("mcp__"):
        deny("external tools are disabled for this run")
    if tool == "Bash":
        why = bash_violation(str(inp.get("command") or ""))
        if why:
            deny(why)
    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = str(inp.get("file_path") or inp.get("notebook_path") or "")
        if path and protected(path):
            deny("that path belongs to the harness and is read-only")
        text = " ".join(str(inp.get(k) or "") for k in ("content", "new_string", "new_source"))
        for e in inp.get("edits") or []:
            text += " " + str(e.get("new_string") or "")
        low = path.lower()
        if low.endswith(CODE_EXT):
            for pat, why in CODE_BLOCK:
                if re.search(pat, text, re.I | re.M):
                    deny("code may not contain " + why)
    sys.exit(0)


if __name__ == "__main__":
    main()
