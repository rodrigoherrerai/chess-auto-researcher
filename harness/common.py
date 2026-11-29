"""Shared paths, state files and budget maths. Standard library only."""
import json
import os
import shutil
import subprocess
import time
import datetime as dt
from pathlib import Path

ROOT = Path(os.environ.get("CZ_ROOT", Path(__file__).resolve().parent.parent))
STATE = Path(os.environ.get("CZ_STATE", ROOT / "state"))
CONFIG = Path(os.environ.get("CZ_CONFIG", ROOT / "config.json"))


# Settings that depend on the machine or the account can be set as environment variables
# on the pod (the launcher does this), so config.json in the repo stays generic.
ENV_OVERRIDES = {
    "CZ_GPU_USD_PER_HOUR": "gpu_usd_per_hour",
    "CZ_INITIAL_GPU_CREDITS_USD": "initial_gpu_credits_usd",
    "CZ_INITIAL_CREDITS_USD": "initial_credits_usd",
    "CZ_DISK_QUOTA_GB": "disk_quota_gb",
    "CZ_RUN_DAYS": "run_days",
    "CZ_TOKEN_CAP_USD": "token_cap_usd",
    "CZ_DAILY_TOKEN_CAP_USD": "daily_token_cap_usd",
}


def load_config():
    cfg = json.loads(CONFIG.read_text())
    for env, key in ENV_OVERRIDES.items():
        raw = os.environ.get(env)
        if raw:
            try:
                value = float(raw)
                cfg[key] = int(value) if value.is_integer() else value
            except ValueError:
                pass
    if os.environ.get("CZ_LEAD_MODEL"):
        cfg["lead_model"] = os.environ["CZ_LEAD_MODEL"]
    return cfg


def cpu_limit():
    """CPU cores this container may actually use. os.cpu_count() reports the host's."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            return round(int(quota) / int(period), 1)
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def read_jsonl(path):
    rows = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a half-written line must never break the harness
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        pass
    return rows


def utc_day(ts):
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d")


def budget(cfg, now=None):
    """Token and GPU spend. Token balance is an estimate: it only counts this run's calls."""
    now = now or time.time()
    run = read_json(STATE / "run.json", {}) or {}
    wakes = read_jsonl(STATE / "spend.jsonl")
    topups = read_jsonl(STATE / "topups.jsonl")
    spent = sum(float(w.get("cost_usd") or 0) for w in wakes)
    today = sum(float(w.get("cost_usd") or 0) for w in wakes if utc_day(w.get("ts", 0)) == utc_day(now))
    loaded = sum(float(t.get("usd") or 0) for t in topups if t.get("kind", "tokens") == "tokens")
    gpu_loaded = sum(float(t.get("usd") or 0) for t in topups if t.get("kind") == "gpu")
    daily = {}
    for w in wakes:
        d = utc_day(w.get("ts", 0))
        daily[d] = daily.get(d, 0.0) + float(w.get("cost_usd") or 0)
    started = run.get("started")
    end = min(now, run.get("gpu_stopped") or now)
    gpu_hours = max(0.0, (end - started) / 3600) if started else 0.0
    gpu_spent = gpu_hours * cfg["gpu_usd_per_hour"]
    days_run = max((now - started) / 86400, 1 / 24) if started else 0
    burn = spent / days_run if days_run else 0.0
    balance = loaded - spent
    return {
        "tokens_spent": round(spent, 2),
        "today": round(today, 2),
        "credits_loaded": round(loaded, 2),
        "credits_balance": round(balance, 2),
        "burn_per_day": round(burn, 2),
        "credit_runway_days": round(balance / burn, 1) if burn > 0 else None,
        "token_cap": cfg["token_cap_usd"],
        "daily_cap": cfg["daily_token_cap_usd"],
        "gpu_hours": round(gpu_hours, 1),
        "gpu_spent": round(gpu_spent, 2),
        "gpu_credits_loaded": round(gpu_loaded, 2),
        "gpu_credits_balance": round(gpu_loaded - gpu_spent, 2),
        "gpu_runway_days": round(max(gpu_loaded - gpu_spent, 0) / (cfg["gpu_usd_per_hour"] * 24), 1)
        if cfg["gpu_usd_per_hour"] > 0 else None,
        "total_spent": round(spent + gpu_spent, 2),
        "total_cap": cfg["total_cap_usd"],
        "daily": [{"day": d, "usd": round(v, 2)} for d, v in sorted(daily.items())],
    }


# ---------------------------------------------------------------- machine resources

_du_cache = {"ts": 0.0, "bytes": None}


def _gpus():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        try:
            gpus.append({"name": p[0], "util": float(p[1]), "mem_used": float(p[2]),
                         "mem_total": float(p[3]), "temp": float(p[4])})
        except (ValueError, IndexError):
            pass
    return gpus


def _memory():
    """Container memory if a cgroup limit exists, else the host's. Returns (used, total) in bytes."""
    try:
        limit = open("/sys/fs/cgroup/memory.max").read().strip()
        if limit != "max":
            cur = int(open("/sys/fs/cgroup/memory.current").read())
            for line in open("/sys/fs/cgroup/memory.stat"):
                if line.startswith("inactive_file "):
                    cur -= int(line.split()[1])  # reclaimable page cache is not pressure
                    break
            return max(cur, 0), int(limit)
    except (OSError, ValueError):
        pass
    info = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0]) * 1024
        return info["MemTotal"] - info["MemAvailable"], info["MemTotal"]
    except (OSError, KeyError, ValueError):
        return None, None


def _disk(cfg):
    """Used and total bytes for the run's storage. With disk_quota_gb set (network volumes
    report the whole storage cluster, not the quota) usage is measured with du."""
    quota = cfg.get("disk_quota_gb")
    if quota:
        now = time.time()
        if now - _du_cache["ts"] > 600:
            try:
                target = cfg.get("volume_dir") or str(ROOT)
                out = subprocess.run(["du", "-sb", target], capture_output=True, text=True, timeout=300).stdout
                _du_cache["bytes"] = int(out.split()[0])
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass
            _du_cache["ts"] = now
        return _du_cache["bytes"], int(quota * 1e9)
    try:
        u = shutil.disk_usage(ROOT)
        return u.used, u.total
    except OSError:
        return None, None


def resources(cfg):
    mem_used, mem_total = _memory()
    disk_used, disk_total = _disk(cfg)
    try:
        load = os.getloadavg()[0]
    except OSError:
        load = None
    return {"ts": time.time(), "disk_used": disk_used, "disk_total": disk_total,
            "mem_used": mem_used, "mem_total": mem_total,
            "load1": load, "cpus": cpu_limit(), "gpus": _gpus()}
