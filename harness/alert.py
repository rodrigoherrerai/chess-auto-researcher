"""Alerts that do not depend on the LLM: ntfy push and/or Telegram, plus a local log."""
import json
import os
import time
import urllib.parse
import urllib.request

from .common import STATE, append_jsonl, read_json, write_json


def _post(url, data, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST")
    urllib.request.urlopen(req, timeout=15).read()


def send(title, body, level="info"):
    """Send an alert on every configured channel. Never raises."""
    delivered = []
    topic = os.environ.get("NTFY_TOPIC")
    if topic:
        try:
            prio = {"info": "default", "warn": "high", "critical": "urgent"}.get(level, "default")
            _post("https://ntfy.sh/" + urllib.parse.quote(topic), body.encode(),
                  {"Title": title.encode("ascii", "ignore").decode(), "Priority": prio})
            delivered.append("ntfy")
        except Exception as e:  # noqa: BLE001 - alerting must not crash the supervisor
            delivered.append("ntfy-failed:%s" % type(e).__name__)
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat:
        try:
            _post("https://api.telegram.org/bot%s/sendMessage" % tok,
                  json.dumps({"chat_id": chat, "text": "%s\n%s" % (title, body)}).encode(),
                  {"Content-Type": "application/json"})
            delivered.append("telegram")
        except Exception as e:  # noqa: BLE001
            delivered.append("telegram-failed:%s" % type(e).__name__)
    append_jsonl(STATE / "alerts.jsonl",
                 {"ts": time.time(), "level": level, "title": title, "body": body, "delivered": delivered})


def once(key, title, body, level="info"):
    """Send an alert only the first time `key` is seen."""
    flags = read_json(STATE / "alert_flags.json", {}) or {}
    if flags.get(key):
        return False
    flags[key] = time.time()
    write_json(STATE / "alert_flags.json", flags)
    send(title, body, level)
    return True


def clear(key):
    flags = read_json(STATE / "alert_flags.json", {}) or {}
    if flags.pop(key, None):
        write_json(STATE / "alert_flags.json", flags)
        return True
    return False
