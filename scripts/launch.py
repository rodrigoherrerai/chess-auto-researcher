#!/usr/bin/env python3
"""Start (or tear down) a run on RunPod with one command. Standard library only.

    export RUNPOD_API_KEY=...       # RunPod console -> Settings -> API Keys
    export ANTHROPIC_API_KEY=...    # console.anthropic.com -> API keys
    export GITHUB_TOKEN=...         # fine-grained token: Contents read/write on YOUR copy of this repo
    python3 scripts/launch.py --repo your-name/your-repo

It stores the two keys as RunPod secrets, creates a storage volume and a GPU pod, and
prints the dashboard link. The pod then clones your repo and starts the run by itself.

    python3 scripts/launch.py --terminate POD_ID --delete-volume VOLUME_ID

NOTE: this launcher follows RunPod's published REST v2 API but has not been exercised
against the live API. If a call fails, the README has the same steps for the RunPod console.
"""
import argparse
import json
import os
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get("RUNPOD_API_BASE", "https://api.runpod.io/v2").rstrip("/")
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
SECRET_ANTHROPIC = "chess_zero_anthropic_api_key"
SECRET_GITHUB = "chess_zero_github_token"


class ApiError(Exception):
    def __init__(self, status, body):
        super().__init__("HTTP %s: %s" % (status, body[:400]))
        self.status = status


def call(method, path, body=None, query=None):
    url = API + path + ("?" + urllib.parse.urlencode(query) if query else "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"],
        "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode()
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        raise ApiError(e.code, e.read().decode(errors="replace"))


def need(*names):
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        sys.exit("Set these environment variables first: " + ", ".join(missing))


def put_secret(name, value, what):
    try:
        call("POST", "/secrets", {"name": name, "value": value, "description": "chess-zero run: " + what})
        print("  stored secret", name)
    except ApiError as e:
        if e.status != 409:
            raise
        print("  secret %s already exists and was left as it is. If its key has changed, delete it in the "
              "RunPod console (Secrets) and run this again." % name)


def start_command(repo):
    clone = ("git -c credential.helper='!f() { echo username=x-access-token; echo \"password=$GITHUB_TOKEN\"; }; f' "
             "clone -q https://github.com/%s /opt/chess-zero" % repo)
    return ["bash", "-c",
            "( until [ -d /opt/chess-zero/.git ]; do %s || { rm -rf /opt/chess-zero; sleep 20; }; done; "
            "bash /opt/chess-zero/scripts/boot.sh ) >/var/log/chess-zero-start.log 2>&1 & exec /start.sh" % clone]


def launch(a):
    need("RUNPOD_API_KEY", "ANTHROPIC_API_KEY", "GITHUB_TOKEN")
    if a.repo.count("/") != 1:
        sys.exit("--repo must look like owner/name")

    print("Checking GPU price and stock for %d x %s ..." % (a.gpu_count, a.gpu))
    price, centres = a.gpu_price, ([a.datacenter] if a.datacenter else [])
    try:
        g = call("GET", "/catalog/gpus/" + urllib.parse.quote(a.gpu),
                 query={"include": "AVAILABILITY", "product": "POD", "cloud": "SECURE", "count": a.gpu_count})
        if price is None and (g.get("price") or {}).get("secure"):
            price = float(g["price"]["secure"]) * a.gpu_count
        if not centres:
            centres = [d["id"] for d in g.get("dataCenters") or []]
            if not centres:
                sys.exit("No Secure Cloud stock for that GPU and count right now. Try fewer GPUs or another --gpu.")
    except ApiError as e:
        print("  could not read the catalog (%s)" % e)
    if not centres:
        sys.exit("Pass --datacenter (for example EU-RO-1).")
    if price is None:
        sys.exit("Pass --gpu-price with the pod's total price per hour in USD.")
    hours = a.days * 24
    print("  price: $%.2f per hour, about $%.0f for %d days, plus a small storage fee" % (price, price * hours, a.days))
    if not a.yes and input("Create the pod and start billing? [y/N] ").strip().lower() != "y":
        sys.exit("Nothing was created.")

    print("Storing keys as RunPod secrets ...")
    put_secret(SECRET_ANTHROPIC, os.environ["ANTHROPIC_API_KEY"], "Anthropic API key")
    put_secret(SECRET_GITHUB, os.environ["GITHUB_TOKEN"], "GitHub token")

    dash_key = secrets.token_urlsafe(24)
    topic = "chess-run-" + secrets.token_hex(10)
    env = {
        "ANTHROPIC_API_KEY": "{{ RUNPOD_SECRET_%s }}" % SECRET_ANTHROPIC,
        "GITHUB_TOKEN": "{{ RUNPOD_SECRET_%s }}" % SECRET_GITHUB,
        "DASH_KEY": dash_key, "NTFY_TOPIC": topic,
        "CZ_GPU_USD_PER_HOUR": "%.4f" % price,
        "CZ_INITIAL_GPU_CREDITS_USD": str(a.gpu_credit), "CZ_INITIAL_CREDITS_USD": str(a.token_credit),
        "CZ_DISK_QUOTA_GB": str(a.volume_gb), "CZ_RUN_DAYS": str(a.days),
    }
    pod = volume = None
    for dc in centres:
        try:
            volume = call("POST", "/network-volumes", {"name": "chess-zero-run", "size": a.volume_gb, "dataCenter": dc})
        except ApiError as e:
            print("  %s: no storage volume possible (%s)" % (dc, e))
            continue
        try:
            pod = call("POST", "/pods", {
                "name": "chess-zero-run", "cloud": "SECURE", "image": IMAGE,
                "gpu": {"id": a.gpu, "count": a.gpu_count, "minCudaVersion": "12.8"},
                "dataCenterIds": [dc], "disk": 60, "ports": ["8080/http"],
                "mounts": {"network": [{"volumeId": volume["id"], "path": "/workspace"}]},
                "env": env, "cmd": start_command(a.repo)})
            break
        except ApiError as e:
            print("  %s: pod could not be created (%s); removing the volume again" % (dc, e))
            try:
                call("DELETE", "/network-volumes/" + volume["id"])
            except ApiError as e2:
                print("  WARNING: volume %s was not removed (%s). Delete it in the RunPod console." % (volume["id"], e2))
            volume = None
    if not pod:
        sys.exit("No pod was created, and nothing is billing. Try another --gpu, --gpu-count or --datacenter.")

    info = {"pod_id": pod["id"], "volume_id": volume["id"], "data_center": pod.get("dataCenterId"),
            "usd_per_hour": pod.get("cost", price),
            "dashboard": "https://%s-8080.proxy.runpod.net/?key=%s" % (pod["id"], dash_key), "ntfy_topic": topic}
    with open(".chess-zero-launch.json", "w") as f:
        json.dump(info, f, indent=1)
    print("\nRunning. The pod installs its tools for a few minutes, then the agents start.")
    print("  Dashboard (keep private):", info["dashboard"])
    print("  Phone alerts: subscribe to this topic in the ntfy app:", topic)
    print("  Pod %s, volume %s, $%.2f per hour" % (info["pod_id"], info["volume_id"], info["usd_per_hour"]))
    print("  To stop everything: python3 scripts/launch.py --terminate %s --delete-volume %s"
          % (info["pod_id"], info["volume_id"]))
    print("  These details are also saved in .chess-zero-launch.json (not committed).")


def teardown(a):
    need("RUNPOD_API_KEY")
    if a.terminate:
        call("DELETE", "/pods/" + a.terminate)
        print("Pod %s terminated." % a.terminate)
    if a.delete_volume:
        call("DELETE", "/network-volumes/" + a.delete_volume)
        print("Volume %s deleted, with all checkpoints and games on it." % a.delete_volume)


def main():
    p = argparse.ArgumentParser(description="Launch or tear down a chess-zero run on RunPod.")
    p.add_argument("--repo", help="your copy of this repository, as owner/name")
    p.add_argument("--gpu", default="NVIDIA GeForce RTX 4090", help="RunPod GPU type id")
    p.add_argument("--gpu-count", type=int, default=2)
    p.add_argument("--datacenter", help="RunPod data centre id; chosen from current stock when omitted")
    p.add_argument("--gpu-price", type=float, help="total pod price per hour in USD, if the catalog cannot be read")
    p.add_argument("--volume-gb", type=int, default=150)
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--token-credit", type=float, default=0, help="prepaid Anthropic credit in USD, for low-balance alerts")
    p.add_argument("--gpu-credit", type=float, default=0, help="prepaid RunPod credit in USD, for low-balance alerts")
    p.add_argument("--yes", action="store_true", help="do not ask before creating billable resources")
    p.add_argument("--terminate", metavar="POD_ID", help="terminate this pod")
    p.add_argument("--delete-volume", metavar="VOLUME_ID", help="delete this storage volume and everything on it")
    a = p.parse_args()
    if a.terminate or a.delete_volume:
        return teardown(a)
    if not a.repo:
        p.error("--repo is required")
    launch(a)


if __name__ == "__main__":
    main()
