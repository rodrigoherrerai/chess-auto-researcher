"""Read-only progress dashboard. Standard library only.

    DASH_KEY=<secret> python3 -m harness.dashboard
    open http://<host>:8080/?key=<secret>
"""
import hmac
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .isolation import AUDIT
from .common import STATE, ROOT, append_jsonl, budget, load_config, read_json, read_jsonl, resources

KEY = os.environ.get("DASH_KEY", "")
PAGE = Path(__file__).with_name("dashboard.html")


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _train_alive():
    pid = read_json(STATE / "train.pid")
    if not isinstance(pid, int):
        return False
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _tail(path, max_bytes=6000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            text = f.read().decode(errors="replace")
        return text if size <= max_bytes else text.split("\n", 1)[-1]
    except OSError:
        return ""


def snapshot():
    cfg = load_config()
    now = time.time()
    run = read_json(STATE / "run.json", {}) or {}
    metrics = read_jsonl(STATE / "metrics.jsonl")
    elo = [{"t": m["ts"], "elo": m["elo"], "err": _num(m.get("elo_err")),
            "note": "%s games, %s" % (m.get("games"), str(m.get("note") or ""))[:140], "net": str(m.get("net") or "")[:40]}
           for m in read_jsonl(AUDIT / "elo.jsonl")
           if m.get("valid") and _num(m.get("ts")) and _num(m.get("elo")) is not None]
    games = [{"t": m["ts"], "games": m["games"]} for m in metrics if _num(m.get("ts")) and _num(m.get("games")) is not None]
    latest = {}
    for m in metrics:
        for k in ("games", "positions", "train_steps", "nps", "net"):
            if m.get(k) is not None:
                latest[k] = m[k]
    wakes = read_jsonl(STATE / "spend.jsonl")
    restarts = read_jsonl(STATE / "train_restarts.jsonl")
    return {
        "now": now,
        "run": {"started": run.get("started"), "deadline": run.get("deadline"),
                "finished": bool(run.get("finished")), "days": cfg["run_days"]},
        "supervisor": read_json(STATE / "supervisor.json", {}) or {},
        "budget": budget(cfg, now),
        "elo": elo, "games": games, "latest": latest,
        "status": read_json(STATE / "status.json", {}) or {},
        "journal": _tail(STATE / "journal.md"),
        "alerts": read_jsonl(STATE / "alerts.jsonl")[-12:][::-1],
        "wakes": [{k: w.get(k) for k in ("ts", "kind", "cost_usd", "duration_s", "turns", "ok", "credit_exhausted")}
                  for w in wakes[-12:]][::-1],
        "wake_count": len(wakes),
        "train": {"alive": _train_alive(), "restarts": len(restarts),
                  "has_script": (ROOT / "run" / "train.sh").exists()},
        "sync": read_json(STATE / "sync.json", {}) or {},
        "integrity": read_json(AUDIT / "integrity.json", {}) or {},
        "violations": {"network": len(read_jsonl(AUDIT / "network.jsonl")),
                       "blocked_calls": sum(1 for c in read_jsonl(AUDIT / "toolcalls.jsonl") if c.get("flagged")),
                       "tool_calls": len(read_jsonl(AUDIT / "toolcalls.jsonl")),
                       "scan_hits": len((read_json(AUDIT / "scan.json", {}) or {}).get("hits") or [])},
        "measure": read_json(STATE / "measure_result.json", {}) or {},
        "resources": read_json(STATE / "resources.json") or resources(cfg),
        "model": cfg["lead_model"],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def _authed(self, q):
        return bool(KEY) and hmac.compare_digest(q.get("key", [""])[0], KEY)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/healthz":
            return self._send(200, "ok", "text/plain")
        if not self._authed(q):
            return self._send(403, "forbidden: open the dashboard with ?key=<DASH_KEY>", "text/plain")
        if u.path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/state":
            return self._send(200, json.dumps(snapshot()))
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if not self._authed(q):
            return self._send(403, "forbidden", "text/plain")
        if u.path == "/api/topup":
            try:
                usd = float(q.get("usd", [""])[0])
            except ValueError:
                return self._send(400, '{"error":"usd must be a number"}')
            if not 0 < usd <= 10000:
                return self._send(400, '{"error":"usd must be between 0 and 10000"}')
            kind = "gpu" if q.get("kind", [""])[0] == "gpu" else "tokens"
            append_jsonl(STATE / "topups.jsonl", {"ts": time.time(), "kind": kind, "usd": usd, "note": "dashboard"})
            return self._send(200, '{"ok":true}')
        self._send(404, "not found", "text/plain")


def main():
    if not KEY:
        raise SystemExit("DASH_KEY is not set; refusing to serve an open dashboard.")
    port = int(os.environ.get("DASH_PORT") or load_config().get("dashboard_port", 8080))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
