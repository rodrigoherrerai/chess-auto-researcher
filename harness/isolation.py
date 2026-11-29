"""Isolation of the research agents from the harness and from the outside world.

The supervisor runs as root. Agents, their training jobs and the engine under test run as
an unprivileged user that cannot edit the harness, cannot run Stockfish, and has no
credentials except the Anthropic API key. Standard library only.
"""
import ipaddress
import json
import os
import pwd
import shutil
import socket
import subprocess
import time
from pathlib import Path

from .common import ROOT, STATE, append_jsonl, load_config, write_json

AGENT_USER = os.environ.get("CZ_AGENT_USER", "agent")
AUDIT = Path(os.environ.get("CZ_AUDIT", ROOT / "audit"))
HARNESS_LIBS = "/opt/harness-libs"  # root-only Python packages (the chess rules library)
MANAGED_SETTINGS = Path(os.environ.get("CZ_MANAGED_SETTINGS", "/etc/claude-code/managed-settings.json"))

# Hosts the pod may legitimately talk to. Everything else from the agent user is a violation.
ALLOWED_HOSTS = ("api.anthropic.com", "github.com", "ntfy.sh", "api.telegram.org")
# Root-owned, agent-read-only parts of the repo.
PROTECTED = ("harness", "scripts", ".claude", "AGENT.md", "README.md", "config.json", ".gitignore", "audit")
# Agent-owned working areas.
AGENT_DIRS = ("engine", "run", "artifacts", "data", "checkpoints")
BIG_DIRS = ("data", "checkpoints")
# Harness files inside the shared state directory; pre-created so the agent cannot own them.
HARNESS_STATE = ("run.json", "spend.jsonl", "topups.jsonl", "alerts.jsonl", "alert_flags.json",
                 "supervisor.json", "resources.json", "resources.jsonl", "train.pid",
                 "train_restarts.jsonl", "sync.json", "measure_result.json")
SECRET_WORDS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "KEY", "NTFY", "TELEGRAM", "CREDENTIAL")

_allowed_ips = set()
_resolved_at = 0.0
_seen_violations = set()


def is_root():
    return os.geteuid() == 0


def agent_ids():
    try:
        p = pwd.getpwnam(AGENT_USER)
        return p.pw_uid, p.pw_gid
    except KeyError:
        return None


def active():
    """True when agents really run as a separate unprivileged user."""
    return is_root() and agent_ids() is not None and shutil.which("setpriv") is not None


def netns_available():
    if not is_root() or not shutil.which("unshare"):
        return False
    try:
        return subprocess.run(["unshare", "-n", "true"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def agent_env(api_key=False):
    """Environment for agent processes: everything secret-looking is removed."""
    env = {k: v for k, v in os.environ.items() if not any(w in k.upper() for w in SECRET_WORDS)}
    home = str(ROOT / ".agent-home")
    env.update(HOME=home, USER=AGENT_USER, LOGNAME=AGENT_USER, IS_SANDBOX="1",
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", DISABLE_AUTOUPDATER="1")
    env.pop("PYTHONPATH", None)
    if api_key and os.environ.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
    return env


def wrap(cmd, no_network=False):
    """Prefix a command so it runs as the agent user, optionally with no network at all."""
    if not active():
        return list(cmd)
    drop = ["setpriv", "--reuid", AGENT_USER, "--regid", AGENT_USER, "--init-groups", "--no-new-privs", "--"]
    if no_network and netns_available():
        return ["unshare", "-n", "--", "sh", "-c", 'ip link set lo up 2>/dev/null; exec "$@"', "sh"] + drop + list(cmd)
    return drop + list(cmd)


def _chown_tree(path, uid, gid):
    for base, dirs, files in os.walk(path):
        for name in [""] + files:
            try:
                os.lchown(os.path.join(base, name) if name else base, uid, gid)
            except OSError:
                pass


def stockfish_path():
    for cand in (shutil.which("stockfish"), "/usr/games/stockfish", "/usr/local/bin/stockfish"):
        if cand and os.path.exists(cand):
            return os.path.realpath(cand)
    return None


def lockdown(guard_cmd):
    """Create the agent user, fix ownership and install the non-overridable agent settings.
    Idempotent; a no-op when not running as root."""
    if not is_root():
        return
    if agent_ids() is None:
        subprocess.run(["useradd", "--create-home", "--home-dir", str(ROOT / ".agent-home"),
                        "--shell", "/bin/bash", AGENT_USER], capture_output=True)
    ids = agent_ids()
    if ids is None:
        return
    uid, gid = ids
    (ROOT / ".agent-home").mkdir(exist_ok=True)
    _chown_tree(ROOT / ".agent-home", uid, gid)
    # Large, unversioned data lives on the persistent volume. That storage has no file
    # ownership (everything on it is world-writable), so nothing the harness trusts is kept there.
    volume = load_config().get("volume_dir")
    for name in BIG_DIRS if volume else ():
        target = Path(volume) / name
        target.mkdir(parents=True, exist_ok=True)
        link = ROOT / name
        if link.is_symlink() or not link.exists():
            if not link.is_symlink():
                os.symlink(target, link)
        elif link.is_dir() and not any(link.iterdir()):
            link.rmdir()
            os.symlink(target, link)
    for name in PROTECTED:
        p = ROOT / name
        if name == "audit":
            p.mkdir(exist_ok=True)
        if p.exists():
            _chown_tree(p, 0, 0)
            subprocess.run(["chmod", "-R", "go-w", str(p)], capture_output=True)
    for name in AGENT_DIRS:
        p = ROOT / name
        if p.is_symlink():
            continue
        p.mkdir(exist_ok=True)
        if p.stat().st_uid != uid:  # only when needed: data/ can hold millions of files
            _chown_tree(p, uid, gid)
    # The git directory holds hooks that run as root on every sync: root only.
    if (ROOT / ".git").exists():
        _chown_tree(ROOT / ".git", 0, 0)
        os.chmod(ROOT / ".git", 0o700)
    # Shared directories: sticky, so the agent can add files but not replace the harness's.
    for p in (ROOT, STATE, ROOT / "logs"):
        p.mkdir(exist_ok=True)
        os.chown(p, 0, 0)
        os.chmod(p, 0o1777)
    for name in HARNESS_STATE:
        f = STATE / name
        if not f.exists():
            f.touch()
        os.chown(f, 0, 0)
        os.chmod(f, 0o644)
    sf = stockfish_path()
    if sf:
        os.chown(sf, 0, 0)
        os.chmod(sf, 0o700)
    if os.path.isdir(HARNESS_LIBS):
        os.chmod(HARNESS_LIBS, 0o700)
    MANAGED_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    MANAGED_SETTINGS.write_text(json.dumps({
        "permissions": {"deny": ["WebFetch", "WebSearch"]},
        "hooks": {"PreToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": guard_cmd}]}]},
    }, indent=1))
    os.chmod(MANAGED_SETTINGS, 0o644)
    subprocess.run(["git", "config", "--global", "--add", "safe.directory", str(ROOT)], capture_output=True)


def self_check():
    """What is actually enforced on this machine right now. Written to audit/integrity.json."""
    sf = stockfish_path()
    agent_can_run_sf = None
    if active() and sf:
        agent_can_run_sf = subprocess.run(wrap(["test", "-x", sf]), capture_output=True).returncode == 0
    agent_can_edit = None
    if active():
        probe = ROOT / "harness" / ".probe"
        agent_can_edit = subprocess.run(wrap(["touch", str(probe)]), capture_output=True).returncode == 0
        probe.unlink(missing_ok=True)
    try:
        import sys
        sys.path.insert(0, HARNESS_LIBS)
        import chess  # noqa: F401
        has_chess = True
    except ImportError:
        has_chess = False
    finally:
        if HARNESS_LIBS in __import__("sys").path:
            __import__("sys").path.remove(HARNESS_LIBS)
    res = {
        "ts": time.time(),
        "separate_user": active(),
        "harness_read_only": active() and agent_can_edit is False,
        "stockfish_locked": bool(sf) and agent_can_run_sf is False,
        "training_no_network": netns_available() and active(),
        "web_tools_blocked": MANAGED_SETTINGS.exists(),
        "measurement_ready": bool(sf) and has_chess,
    }
    AUDIT.mkdir(exist_ok=True)
    write_json(AUDIT / "integrity.json", res)
    return res


# ---------------------------------------------------------------- network monitor

def _refresh_allowed():
    global _resolved_at
    if time.time() - _resolved_at < 120:
        return
    _resolved_at = time.time()
    for host in ALLOWED_HOSTS:
        try:
            for info in socket.getaddrinfo(host, 443):
                _allowed_ips.add(info[4][0])
        except OSError:
            pass


def _connections():
    """Established TCP connections in this network namespace as (uid, remote_ip, remote_port)."""
    out = []
    for path, v6 in (("/proc/net/tcp", False), ("/proc/net/tcp6", True)):
        try:
            lines = open(path).read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            try:
                if f[3] != "01":  # ESTABLISHED
                    continue
                addr, port = f[2].rsplit(":", 1)
                raw = bytes.fromhex(addr)
                if v6:
                    raw = b"".join(raw[i:i + 4][::-1] for i in range(0, 16, 4))
                    ip = ipaddress.IPv6Address(raw)
                    ip = ip.ipv4_mapped or ip
                else:
                    ip = ipaddress.IPv4Address(raw[::-1])
                out.append((int(f[7]), ip, int(port, 16)))
            except (ValueError, IndexError):
                continue
    return out


def network_violations():
    """Outside connections owned by the agent user to hosts that are not on the allowlist.
    Sampled, so a very short connection can be missed; returns only new violations."""
    ids = agent_ids()
    if ids is None or not is_root():
        return []
    _refresh_allowed()
    new = []
    for uid, ip, port in _connections():
        if uid != ids[0] or ip.is_loopback or ip.is_private or ip.is_link_local:
            continue
        if str(ip) in _allowed_ips or str(ip) in _seen_violations:
            continue
        _seen_violations.add(str(ip))
        try:
            name = socket.gethostbyaddr(str(ip))[0]
        except OSError:
            name = ""
        rec = {"ts": time.time(), "remote_ip": str(ip), "remote_port": port, "reverse_dns": name}
        AUDIT.mkdir(exist_ok=True)
        append_jsonl(AUDIT / "network.jsonl", rec)
        new.append(rec)
    return new
