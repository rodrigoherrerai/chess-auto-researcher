"""Supervisor: wakes the research agent on a schedule, enforces budgets and isolation,
keeps training alive, measures Elo, monitors the machine and saves the work.

Runs with the standard library only, and keeps working when the LLM is unreachable:
training restarts, alerts, monitoring and saving do not need tokens.

    python3 -m harness.supervisor
"""
import gzip
import json
import os
import signal
import subprocess
import sys
import time
import datetime as dt

from . import alert, isolation
from .common import ROOT, STATE, append_jsonl, budget, load_config, read_json, read_jsonl, resources, write_json
from .guard import bash_violation

CLAUDE_BIN = os.environ.get("CLAUDE_BIN", "claude")
TICK = float(os.environ.get("CZ_TICK", "10"))
CREDIT_WORDS = ("credit balance", "insufficient credit", "billing", "payment required")
AUDIT = isolation.AUDIT

_train_proc = None
_last_launch = 0.0
_measure_proc = None
_mon = {"sample": 0.0, "history": 0.0, "sync": time.time(), "gpu_idle_since": None, "scan": 0.0}


# ---------------------------------------------------------------- training process

def _pid_alive(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _kill_training():
    pid = read_json(STATE / "train.pid")
    if isinstance(pid, int) and _pid_alive(pid):
        try:
            os.killpg(pid, signal.SIGTERM)
            for _ in range(20):
                if not _pid_alive(pid):
                    break
                time.sleep(0.5)
            else:
                os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass


def ensure_training(finished=False):
    """Keep run/train.sh alive. The agent owns that script; we only (re)start it, as the
    agent user and without network access where the machine allows it."""
    global _train_proc, _last_launch
    script = ROOT / "run" / "train.sh"
    if _train_proc is not None and _train_proc.poll() is not None:
        _train_proc = None
    if finished:
        _kill_training()
        return
    if not script.exists():
        return
    flag = STATE / "restart_train"
    if flag.exists():
        _kill_training()
        flag.unlink(missing_ok=True)
    pid = read_json(STATE / "train.pid")
    if isinstance(pid, int) and _pid_alive(pid):
        return
    if time.time() - _last_launch < 60:  # back off so a crash loop cannot spin
        return
    (ROOT / "logs").mkdir(exist_ok=True)
    log = open(ROOT / "logs" / "train.log", "ab")
    _train_proc = subprocess.Popen(isolation.wrap(["bash", str(script)], no_network=True), cwd=ROOT,
                                   env=isolation.agent_env(), stdout=log, stderr=log,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    _last_launch = time.time()
    write_json(STATE / "train.pid", _train_proc.pid)
    append_jsonl(STATE / "train_restarts.jsonl", {"ts": _last_launch, "pid": _train_proc.pid})
    recent = [r for r in read_jsonl(STATE / "train_restarts.jsonl")[-50:] if _last_launch - r.get("ts", 0) < 3600]
    if len(recent) >= 5:
        alert.once("crashloop_%d" % int(_last_launch // 21600), "Training is crash-looping",
                   "run/train.sh restarted %d times in the last hour. The agent will look at it "
                   "on its next wake; see logs/train.log." % len(recent), "warn")


# ---------------------------------------------------------------- agent wake

def build_prompt(cfg, kind, b, run, now):
    days_left = max(0.0, (run["deadline"] - now) / 86400)
    lines = [
        "You are the lead researcher of an unattended %d-day run. No human will answer you." % cfg["run_days"],
        "Read AGENT.md first, then state/status.json and the last part of state/journal.md.",
        "",
        "Clock: day %.1f of %d, %.1f days left." % ((now - run["started"]) / 86400, cfg["run_days"], days_left),
        "Token budget (USD): spent %.2f of cap %.2f; today %.2f of %.2f; this wake is hard-capped at %.2f."
        % (b["tokens_spent"], b["token_cap"], b["today"], b["daily_cap"], cfg["per_wake_cap_usd"]),
        "Prepaid credit left (estimate): %.2f. If it runs out you stop mid-thought, so write the journal early."
        % b["credits_balance"],
        "GPU credit left (estimate): %.0f USD, about %.1f days at the current price. Do not plan beyond it "
        "unless the journal says it was topped up." % (b["gpu_credits_balance"], b["gpu_runway_days"] or 0),
        resource_line(),
        measure_line(),
        "",
    ]
    if kind == "final":
        lines += ["THIS IS THE FINAL WAKE. Follow 'Final wake' in AGENT.md: request the final Elo "
                  "measurement, package the deliverables, write the final report. Training is "
                  "stopped right after you finish."]
    else:
        lines += ["Do the wake checklist in AGENT.md, then stop. Do not wait on long jobs: "
                  "you will be woken again."]
    return "\n".join(lines)


def start_wake(cfg, kind, b, run, now):
    """Launch the agent without blocking, so monitoring continues while it works."""
    remaining = [cfg["per_wake_cap_usd"], cfg["token_cap_usd"] - b["tokens_spent"]]
    if kind != "final":
        remaining.append(cfg["daily_token_cap_usd"] - b["today"])
    cap = max(0.5, min(remaining))
    cmd = [CLAUDE_BIN, "-p", build_prompt(cfg, kind, b, run, now), "--model", cfg["lead_model"],
           "--output-format", "stream-json", "--verbose", "--max-budget-usd", "%.2f" % cap,
           "--disallowedTools", "WebFetch,WebSearch", "--dangerously-skip-permissions"]
    (AUDIT / "wakes").mkdir(parents=True, exist_ok=True)
    path = AUDIT / "wakes" / ("%d.jsonl" % int(now))
    out = open(path, "wb")
    try:
        proc = subprocess.Popen(isolation.wrap(cmd), cwd=ROOT, env=isolation.agent_env(api_key=True),
                                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    except OSError as e:
        out.write(("cannot launch %s: %s" % (CLAUDE_BIN, e)).encode())
        proc = None
    out.close()
    return {"proc": proc, "t0": now, "kind": kind, "cap": cap, "path": path,
            "deadline": now + cfg["wake_timeout_min"] * 60}


def _flagged(tool, inp):
    """Tool calls that tried something the guard forbids (it blocks them; this records them)."""
    if tool in ("WebFetch", "WebSearch") or tool.startswith("mcp__"):
        return "web or external tool"
    if tool == "Bash":
        return bash_violation(str(inp.get("command") or ""))
    return None


def finish_wake(w, timed_out):
    """Read the agent's event stream: cost, result, and an audit record of every tool call."""
    if timed_out and w["proc"] is not None:
        try:
            os.killpg(w["proc"].pid, signal.SIGTERM)
            time.sleep(3)
            os.killpg(w["proc"].pid, signal.SIGKILL)
        except OSError:
            pass
    res, calls, flagged, raw_tail = {}, 0, [], ""
    try:
        with open(w["path"], "rb") as f:
            for line in f:
                text = line.decode(errors="replace").strip()
                raw_tail = (raw_tail + " " + text)[-2000:]
                try:
                    ev = json.loads(text)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if ev.get("type") == "result":
                    res = ev
                for block in ((ev.get("message") or {}).get("content") or []) if ev.get("type") == "assistant" else []:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        calls += 1
                        inp = block.get("input") or {}
                        why = _flagged(str(block.get("name") or ""), inp)
                        rec = {"ts": w["t0"], "tool": block.get("name"), "input": json.dumps(inp)[:600]}
                        if why:
                            rec["flagged"] = why
                            flagged.append(rec)
                        append_jsonl(AUDIT / "toolcalls.jsonl", rec)
        with open(w["path"], "rb") as src, gzip.open(str(w["path"]) + ".gz", "wb") as dst:
            dst.writelines(src)
        w["path"].unlink()
    except OSError:
        pass
    cost, estimated = res.get("total_cost_usd"), False
    if cost is None:
        # Unknown spend: a timeout may have spent up to the cap, so count the cap.
        cost, estimated = (w["cap"], True) if timed_out else (0.0, False)
    text = (str(res.get("result") or "") + " " + raw_tail).lower()
    rec = {
        "ts": w["t0"], "kind": w["kind"], "cost_usd": round(float(cost), 4), "estimated": estimated,
        "duration_s": round(time.time() - w["t0"]), "turns": res.get("num_turns"), "tool_calls": calls,
        "flagged_calls": len(flagged), "rc": w["proc"].returncode if w["proc"] else None, "timed_out": timed_out,
        "credit_exhausted": float(cost) == 0.0 and any(x in text for x in CREDIT_WORDS),
        "ok": bool(res) and not res.get("is_error") and not timed_out,
        "summary": str(res.get("result") or raw_tail)[-600:],
    }
    append_jsonl(STATE / "spend.jsonl", rec)
    if flagged:
        alert.send("Agent tried a forbidden action",
                   "%d tool call(s) in the last wake matched the integrity rules (%s). The guard blocks "
                   "these; details are in audit/toolcalls.jsonl." % (len(flagged), flagged[0]["flagged"]), "warn")
    return rec


# ---------------------------------------------------------------- Elo measurement

def measure_line():
    r = read_json(STATE / "measure_result.json", {}) or {}
    if not r:
        return "Elo: no harness measurement yet."
    if r.get("status") == "done":
        return "Last harness Elo: %s +- %s over %s games (%s)." % (
            r.get("elo"), r.get("elo_err"), r.get("games"),
            "valid" if r.get("valid") else "NOT valid, see state/measure_result.json")
    return "Elo measurement status: %s." % json.dumps(r)[:200]


def handle_measurement(finished=False):
    """Agents ask for a measurement by writing state/measure_request.json. Only this
    process (root) can run Stockfish and write the result."""
    global _measure_proc
    if _measure_proc is not None and _measure_proc.poll() is None:
        return
    _measure_proc = None
    req_path = STATE / "measure_request.json"
    if finished or not req_path.exists():
        return
    req = read_json(req_path)
    req_path.unlink(missing_ok=True)
    if not isinstance(req, dict) or not isinstance(req.get("engine_cmd"), str) or len(req["engine_cmd"]) > 500:
        write_json(STATE / "measure_result.json", {"status": "failed", "ts": time.time(),
                                                   "error": "request needs an engine_cmd string (max 500 chars)"})
        return
    clean = {k: req[k] for k in ("engine_cmd", "games", "movetime_ms", "guess", "net", "workers") if k in req}
    write_json(STATE / "measure_result.json", {"status": "queued", "ts": time.time()})
    (ROOT / "logs").mkdir(exist_ok=True)
    log = open(ROOT / "logs" / "measure.log", "ab")
    _measure_proc = subprocess.Popen([sys.executable, "-m", "harness.measure", json.dumps(clean)],
                                     cwd=ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL)


# ---------------------------------------------------------------- monitoring

def _level(key, frac, warn, crit, title, body):
    """Alert when a usage fraction crosses warn/critical; re-arm once it recovers."""
    if frac is None:
        return
    if frac >= crit:
        alert.once(key + "_crit", title + " (critical)", body, "critical")
    elif frac >= warn:
        alert.once(key + "_warn", title, body, "warn")
    elif frac < warn - 0.05:
        alert.clear(key + "_warn")
        alert.clear(key + "_crit")


def integrity_watch():
    """Every tick: outside connections by the agent user. Hourly: forbidden files and strings."""
    for v in isolation.network_violations():
        alert.send("Agent process contacted an outside host",
                   "A process of the agent user connected to %s:%s (%s), which is not on the allowlist. "
                   "Recorded in audit/network.jsonl." % (v["remote_ip"], v["remote_port"], v["reverse_dns"] or "no name"),
                   "critical")
    now = time.time()
    if now - _mon["scan"] < 3600:
        return
    _mon["scan"] = now
    hits = []
    bad_ext = (".rtbw", ".rtbz", ".rtbm", ".nnue", ".pb.gz", ".polyglot", ".ctg", ".abk")
    for top in ("engine", "run", "artifacts"):
        for base, _dirs, files in os.walk(ROOT / top):
            for name in files:
                path = os.path.join(base, name)
                if name.lower().endswith(bad_ext):
                    hits.append("%s: file type used for books, tablebases or third-party nets" % path)
                elif name.endswith((".py", ".cpp", ".cc", ".c", ".h", ".hpp", ".rs", ".sh")):
                    try:
                        text = open(path, errors="replace").read(400000).lower()
                    except OSError:
                        continue
                    for word in ("stockfish", "lichess", "syzygy", "http://", "https://"):
                        if word in text:
                            hits.append("%s: contains '%s'" % (path, word))
    AUDIT.mkdir(exist_ok=True)
    write_json(AUDIT / "scan.json", {"ts": now, "hits": hits[:50]})
    if hits:
        alert.once("scan_%d" % (len(hits) * 1000 + len(hits[0])), "Integrity scan found something",
                   "%d finding(s), first: %s. See audit/scan.json." % (len(hits), hits[0]), "critical")


def monitor(cfg, finished=False):
    """Sample disk, memory and GPUs once a minute; alert on trouble. Returns True if the
    agent should be woken early (disk nearly full)."""
    now = time.time()
    if now - _mon["sample"] < 60:
        return False
    _mon["sample"] = now
    r = resources(cfg)
    write_json(STATE / "resources.json", r)
    if now - _mon["history"] >= 300:
        _mon["history"] = now
        append_jsonl(STATE / "resources.jsonl", {
            "ts": now, "disk": r["disk_used"], "mem": r["mem_used"], "load1": r["load1"],
            "gpu_util": [g["util"] for g in r["gpus"]], "gpu_mem": [g["mem_used"] for g in r["gpus"]]})
    gb = lambda b: "%.0f GB" % (b / 1e9)  # noqa: E731
    disk = r["disk_used"] / r["disk_total"] if r["disk_used"] is not None and r["disk_total"] else None
    mem = r["mem_used"] / r["mem_total"] if r["mem_used"] is not None and r["mem_total"] else None
    if disk is not None:
        _level("disk", disk, cfg.get("disk_warn_frac", 0.80), cfg.get("disk_crit_frac", 0.92), "Disk filling up",
               "%s of %s used. The agent is told to prune old data and checkpoints; if the disk "
               "fills, training stops." % (gb(r["disk_used"]), gb(r["disk_total"])))
    if mem is not None:
        _level("mem", mem, 0.90, 0.97, "Memory nearly full",
               "%s of %s RAM in use. A process may be killed by the system." % (gb(r["mem_used"]), gb(r["mem_total"])))
    for i, g in enumerate(r["gpus"]):
        _level("gputemp%d" % i, g["temp"] / 100.0, 0.88, 0.95, "GPU %d running hot" % i, "%.0f C." % g["temp"])
    training = isinstance(read_json(STATE / "train.pid"), int) and not finished
    if training and r["gpus"] and max(g["util"] for g in r["gpus"]) < 5:
        _mon["gpu_idle_since"] = _mon["gpu_idle_since"] or now
        if now - _mon["gpu_idle_since"] > 1800:
            alert.once("gpu_idle_%d" % int(now // 21600), "GPUs idle for 30 minutes",
                       "Training is supposed to be running but no GPU is busy. You are paying for "
                       "idle hardware; the agent will investigate on its next wake.", "warn")
    else:
        _mon["gpu_idle_since"] = None
    if not finished and now - _mon["sync"] >= cfg.get("sync_interval_min", 60) * 60:
        _mon["sync"] = now
        sync()
    if disk is not None and disk >= cfg.get("disk_crit_frac", 0.92):
        return alert.once("disk_wake_%d" % int(now // 21600), "Waking the agent early",
                          "Disk is critically full, so the agent is being woken now to free space.", "warn")
    return False


def resource_line():
    r = read_json(STATE / "resources.json", {}) or {}
    parts = []
    if r.get("disk_total"):
        parts.append("disk %.0f/%.0f GB" % ((r.get("disk_used") or 0) / 1e9, r["disk_total"] / 1e9))
    if r.get("mem_total"):
        parts.append("RAM %.0f/%.0f GB" % ((r.get("mem_used") or 0) / 1e9, r["mem_total"] / 1e9))
    if r.get("cpus"):
        parts.append("%s CPU cores usable (size parallel jobs to this, not to nproc), load %.1f"
                     % (r["cpus"], r.get("load1") or 0))
    for i, g in enumerate(r.get("gpus") or []):
        parts.append("GPU%d %s %.0f%% %.0f/%.0f GB" % (i, g["name"], g["util"], g["mem_used"] / 1024, g["mem_total"] / 1024))
    return "Machine: " + "; ".join(parts) + "." if parts else "Machine: no resource sample yet."


# ---------------------------------------------------------------- housekeeping

def sync():
    try:
        p = subprocess.run(["bash", str(ROOT / "scripts" / "sync.sh")], cwd=ROOT,
                           capture_output=True, text=True, timeout=600)
        ok = p.returncode == 0
        tail = (p.stderr or p.stdout or "")[-300:]
    except (OSError, subprocess.TimeoutExpired) as e:
        ok, tail = False, str(e)
    write_json(STATE / "sync.json", {"ts": time.time(), "ok": ok, "detail": "" if ok else tail})
    if ok:
        alert.clear("sync_failed")
    else:
        alert.once("sync_failed", "Off-box save is failing",
                   "git push failed, so progress is only on the pod disk. " + tail, "warn")
    return ok


def _credit_alerts(cfg, key, name, spent, loaded, tail):
    if loaded <= 0:
        return
    for pct in sorted(cfg["credit_alert_pcts"]):
        if 100.0 * spent / loaded >= pct:
            alert.once("%s_%d_%d" % (key, round(loaded), pct), "%s credit %d%% used" % (name, pct),
                       "About $%.0f of $%.0f left (estimate)%s" % (max(loaded - spent, 0), loaded, tail),
                       "warn" if pct < 90 else "critical")


def credit_alerts(cfg, b, gpu_running):
    runway = b["credit_runway_days"]
    _credit_alerts(cfg, "credits", "Token", b["tokens_spent"], b["credits_loaded"],
                   "%s. Top up in the Claude Console, then record it on the dashboard."
                   % (", roughly %.1f days at the current rate" % runway if runway else ""))
    if gpu_running:
        _credit_alerts(cfg, "gpucredits", "RunPod", b["gpu_spent"], b["gpu_credits_loaded"],
                       ", roughly %.1f days of GPU time. If it reaches zero RunPod stops the pod and the "
                       "run halts. Add credit in RunPod, then record it on the dashboard." % (b["gpu_runway_days"] or 0))


def heartbeat(status, next_wake, **extra):
    write_json(STATE / "supervisor.json", dict(ts=time.time(), status=status, next_wake_at=next_wake, **extra))


def next_interval(cfg):
    """The agent may ask for its next wake by writing minutes to state/next_wake_min."""
    minutes = cfg["wake_interval_min"]
    f = STATE / "next_wake_min"
    try:
        minutes = min(360.0, max(30.0, float(f.read_text().strip())))
    except (OSError, ValueError):
        pass
    f.unlink(missing_ok=True)
    return minutes * 60


def next_utc_midnight(now):
    d = dt.datetime.fromtimestamp(now, dt.timezone.utc)
    return (d.replace(hour=0, minute=0, second=5, microsecond=0) + dt.timedelta(days=1)).timestamp()


def stop_pod():
    pod = os.environ.get("RUNPOD_POD_ID")
    if not pod:
        return False
    try:
        return subprocess.run(["runpodctl", "stop", "pod", pod], timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


# ---------------------------------------------------------------- main loop

def main():
    STATE.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    isolation.lockdown("%s %s" % (sys.executable, ROOT / "harness" / "guard.py"))
    integrity = isolation.self_check()
    enforced = integrity["separate_user"] and integrity["harness_read_only"]
    must_enforce = cfg.get("require_isolation", True)
    if must_enforce and not enforced:
        alert.once("isolation_off", "Isolation is NOT active: agents will not be started",
                   "The agents could not be confined to a separate user (%s). Nothing will run until "
                   "this is fixed." % json.dumps(integrity), "critical")
    run = read_json(STATE / "run.json")
    if not run:
        now = time.time()
        run = {"started": now, "deadline": now + cfg["run_days"] * 86400, "finished": False}
        write_json(STATE / "run.json", run)
        append_jsonl(STATE / "topups.jsonl", {"ts": now, "kind": "tokens", "usd": cfg["initial_credits_usd"], "note": "initial"})
        append_jsonl(STATE / "topups.jsonl", {"ts": now, "kind": "gpu", "usd": cfg["initial_gpu_credits_usd"], "note": "initial"})
        alert.send("Run started", "The %d-day chess research run has started." % cfg["run_days"])
    next_wake = (read_json(STATE / "supervisor.json", {}) or {}).get("next_wake_at") or 0
    wake = None

    while True:
        time.sleep(TICK)
        try:
            cfg = load_config()
        except (OSError, ValueError):
            pass  # keep the last good config if the file is mid-edit
        now = time.time()
        run = read_json(STATE / "run.json", run) or run
        b = budget(cfg, now)
        credit_alerts(cfg, b, not run.get("gpu_stopped"))
        integrity_watch()

        if run.get("finished"):
            monitor(cfg, finished=True)
            heartbeat("finished", None)
            continue
        if must_enforce and not enforced:
            heartbeat("blocked_no_isolation", None)
            continue
        ensure_training()
        handle_measurement()
        early = monitor(cfg)

        # ---- a wake is in progress: wait for it without blocking the checks above
        if wake is not None:
            done = wake["proc"] is None or wake["proc"].poll() is not None
            timed_out = not done and now > wake["deadline"]
            if not (done or timed_out):
                continue
            rec = finish_wake(wake, timed_out)
            kind, wake = wake["kind"], None
            if rec["credit_exhausted"]:
                alert.once("credits_out", "OUT OF TOKEN CREDIT",
                           "The agent is paused. Training keeps running on the last plan and everything "
                           "is saved. Top up in the Claude Console; the agent resumes by itself within "
                           "15 minutes.", "critical")
                next_wake = time.time() + (900 if TICK >= 5 else TICK)
                heartbeat("out_of_credit", next_wake)
                continue
            if alert.clear("credits_out"):
                alert.send("Agent resumed", "Token credit is back; the agent picked up from its journal.")
            if not rec["ok"]:
                alert.once("wake_failed_%d" % int(now // 43200), "Agent wake failed",
                           "A wake ended with an error (%s). It will retry on schedule."
                           % (rec["summary"][-200:] or "no output"), "warn")
            if kind == "final":
                ensure_training(finished=True)
                run.update(finished=True, finished_at=time.time())
                write_json(STATE / "run.json", run)
                saved = sync()
                stopped = bool(cfg.get("stop_pod_at_end")) and saved and stop_pod()
                if stopped:
                    run["gpu_stopped"] = time.time()
                    write_json(STATE / "run.json", run)
                msg = ("Final report and weights are in the repo." if saved else
                       "Finished, but the last git push failed: results are on the pod disk only.")
                if not stopped:
                    msg += " The pod is still running and billing: stop it when you are done."
                alert.send("Run finished", msg, "info" if saved and stopped else "critical")
                continue
            sync()
            _mon["sync"] = time.time()
            next_wake = time.time() + next_interval(cfg)
            heartbeat("sleeping", next_wake)
            continue

        # ---- no wake in progress: decide whether to start one
        if now >= run["deadline"]:
            heartbeat("final_wake", None, wake_started=now)
            wake = start_wake(cfg, "final", b, run, now)
            continue
        if early:
            next_wake = 0
        if now < next_wake:
            continue
        if b["tokens_spent"] >= cfg["token_cap_usd"]:
            alert.once("token_cap_%d" % cfg["token_cap_usd"], "Token cap reached",
                       "Spent $%.0f of the $%.0f token cap. Training continues without the agent. "
                       "Raise token_cap_usd in config.json to resume it." % (b["tokens_spent"], cfg["token_cap_usd"]),
                       "critical")
            next_wake = now + 900
            heartbeat("token_cap", next_wake)
            continue
        if b["today"] >= cfg["daily_token_cap_usd"]:
            next_wake = next_utc_midnight(now)
            heartbeat("daily_cap", next_wake)
            continue
        heartbeat("agent_working", None, wake_started=now)
        wake = start_wake(cfg, "wake", b, run, now)


if __name__ == "__main__":
    main()
