#!/usr/bin/env python3
"""Generation loop: self-play -> train -> promote (accept mode, default) or gate -> promote (gate mode).
Restart-safe via per-stage markers.

gate_mode "accept": every gen's net becomes best immediately. Every check_every gens the new net plays
check_games vs the best from check_every gens earlier (state best_hist); score < rollback_below rolls best
(and the next --init) back to that older net. gate_mode "gate": old behaviour (gate match each gen).
--init: accept mode warm-starts from s["init"] (the .pt of the current best, best_genXXXX.pt); gate mode and
states without "init" use the newest gen*/final.pt (old behaviour).
Env overrides (for tests): PIPE_PDIR, PIPE_DATA, PIPE_CFG, PIPE_METRICS.

State: checkpoints/pipeline/state.json  {"gen": int, "best": path-or-"none", "games": int, "positions": int}
Gen g: data/gen{g:04d}/*.bin, checkpoints/pipeline/gen{g:04d}/ (train out), markers *.done.
Config overrides: run/pipeline_cfg.json (read every generation, so it can be tuned without restart).
"""
import glob, json, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PDIR = os.environ.get("PIPE_PDIR", "checkpoints/pipeline")
DATA = os.environ.get("PIPE_DATA", "data")
CFG = os.environ.get("PIPE_CFG", "run/pipeline_cfg.json")
METRICS = os.environ.get("PIPE_METRICS", "state/metrics.jsonl")
STATE = os.path.join(PDIR, "state.json")
DEFAULT = {
    "sp_procs": 100, "sp_games_per_proc": 100, "sp_temp_cp_gen0": 30, "sp_temp_cp": 0, "sp_nodes": 5000, "sp_random_plies": 8,
    "window_gens": 6, "max_positions": 30_000_000,
    "train_steps": 2000, "batch": 16384, "lr": 1e-3, "hidden": 256,
    "lambda_first": 1.0, "lambda_later": 0.75, "lambda_switch_gen": 3,
    "gate_games": 800, "gate_nodes": 5000, "gate_threads": 100, "gate_min_score": 0.53,
    "device": "cuda:0",
    "gate_mode": "accept", "check_every": 5, "check_games": 2000, "rollback_below": 0.48,
    "sanity_games": 200, "sanity_min": 0.35,  # accept mode: cheap guard vs current best before promoting
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cfg():
    c = dict(DEFAULT)
    try:
        c.update(json.load(open(CFG)))
    except FileNotFoundError:
        pass
    return c


def load_state():
    try:
        s = json.load(open(STATE))
    except FileNotFoundError:
        s = {"gen": 0, "best": "none", "games": 0, "positions": 0, "train_steps": 0}
    g = s["gen"]
    s.setdefault("train_steps", 0)
    # Counting guards (added keys). The old pipeline counted a stage before writing its done marker,
    # so for a state written by it: marker present => already counted.
    s.setdefault("sp_counted", g if os.path.exists(f"{DATA}/gen{g:04d}/done") else g - 1)
    s.setdefault("train_counted", g if os.path.exists(f"{PDIR}/gen{g:04d}/done") else g - 1)
    s.setdefault("best_hist", {})  # str(gen) -> best path at the end of that gen
    return s


def save_state(s):
    os.makedirs(PDIR, exist_ok=True)
    tmp = STATE + ".tmp"
    json.dump(s, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)


def metric(**kw):
    kw["ts"] = time.time()
    with open(METRICS, "a") as f:
        f.write(json.dumps(kw) + "\n")


def run(cmd, **kw):
    log("RUN", " ".join(cmd) if isinstance(cmd, list) else cmd)
    return subprocess.run(cmd, check=True, **kw)


def selfplay(g, s, c):
    d = f"{DATA}/gen{g:04d}"
    if os.path.exists(d + "/done"):
        count_selfplay(g, s, d)
        return
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    procs = []
    for i in range(c["sp_procs"]):
        out = f"{d}/sp_{i:03d}.bin"
        cmd = ["engine/selfplay", "--games", str(c["sp_games_per_proc"]), "--nodes", str(c["sp_nodes"]),
               "--random-plies", str(c["sp_random_plies"]), "--seed", str(g * 100003 + i), "--out", out]
        cmd += ["--net", s["best"], "--temp-cp", str(c["sp_temp_cp_gen0"] if g == 0 else c["sp_temp_cp"])]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(out + ".log", "w")))
    for p in procs:
        p.wait()
    bad = [p.returncode for p in procs if p.returncode != 0]
    if bad:
        raise RuntimeError(f"selfplay failures: {bad[:5]}")
    npos = sum(os.path.getsize(f) for f in glob.glob(d + "/*.bin")) // 72
    ngames = c["sp_procs"] * c["sp_games_per_proc"]
    dt = time.time() - t0
    open(d + "/done", "w").write(json.dumps({"positions": npos, "games": ngames, "sec": dt}))
    log(f"gen {g} selfplay: {ngames} games {npos} pos in {dt:.0f}s")
    count_selfplay(g, s, d)


def count_selfplay(g, s, d):
    """Add gen g's games/positions to state exactly once (marker first, then guarded count)."""
    if s["sp_counted"] >= g:
        return
    info = json.load(open(d + "/done"))
    s["games"] += info["games"]
    s["positions"] += info["positions"]
    s["sp_counted"] = g
    save_state(s)
    metric(games=s["games"], positions=s["positions"], net=os.path.basename(s["best"]),
           note=f"gen{g} selfplay {info['positions']} pos {info['positions']/max(info['sec'], 1e-9):.0f} pos/s")


def train(g, s, c):
    out = f"{PDIR}/gen{g:04d}"
    if not os.path.exists(out + "/done"):
        do_train(g, s, c, out)
    if s["train_counted"] < g:
        txt = open(out + "/done").read()
        s["train_steps"] += json.loads(txt)["steps"] if txt.startswith("{") else c["train_steps"]
        s["train_counted"] = g
        save_state(s)


def init_ckpt(s, c):
    if c["gate_mode"] == "accept" and s.get("init") and os.path.exists(s["init"]):
        return s["init"]
    prev = sorted(glob.glob(f"{PDIR}/gen*/final.pt"))
    return prev[-1] if prev else None


def do_train(g, s, c, out):
    os.makedirs(out, exist_ok=True)
    lam = c["lambda_first"] if g < c["lambda_switch_gen"] else c["lambda_later"]
    cmd = [sys.executable, "train/train.py", "--data", f"{DATA}/gen*/*.bin", "--out-dir", out,
           "--steps", str(c["train_steps"]), "--batch", str(c["batch"]), "--lr", str(c["lr"]),
           "--lambda", str(lam), "--hidden", str(c["hidden"]), "--device", c["device"],
           "--max-positions", str(c["max_positions"])]
    init = init_ckpt(s, c)
    if init:
        cmd += ["--init", init]
    run(cmd, stdout=open(out + "/train.out", "w"), stderr=subprocess.STDOUT)
    open(out + "/done", "w").write(json.dumps({"steps": c["train_steps"], "init": init}))


def gate(g, s, c):
    out = f"{PDIR}/gen{g:04d}"
    if os.path.exists(out + "/gate.json"):
        return json.load(open(out + "/gate.json"))
    cand = out + "/net.bin"
    r = run(["engine/match", "--net1", cand, "--net2", s["best"], "--games", str(c["gate_games"]),
             "--nodes", str(c["gate_nodes"]), "--threads", str(c["gate_threads"]),
             "--random-plies", str(c["sp_random_plies"]), "--seed", str(777 + g)],
            capture_output=True, text=True)
    res = json.loads(r.stdout.strip().splitlines()[-1])
    json.dump(res, open(out + "/gate.json", "w"))
    return res


def best_at(s, gen):
    """Best net at the end of generation `gen`: from best_hist, else newest best_gen*.bin with number <= gen."""
    p = s["best_hist"].get(str(gen))
    if p and os.path.exists(p):
        return p
    cands = []
    for f in glob.glob(f"{PDIR}/best_gen*.bin"):
        try:
            n = int(os.path.basename(f)[len("best_gen"):-len(".bin")])
        except ValueError:
            continue
        if n <= gen:
            cands.append((n, f))
    return max(cands)[1] if cands else None


def check(g, new, old, c):
    """Progress/rollback match; cached in gen dir check.json (written only after the match completes)."""
    out = f"{PDIR}/gen{g:04d}"
    f = out + "/check.json"
    if os.path.exists(f):
        return json.load(open(f))
    r = run(["engine/match", "--net1", new, "--net2", old, "--games", str(c["check_games"]),
             "--nodes", str(c["gate_nodes"]), "--threads", str(c["gate_threads"]),
             "--random-plies", str(c["sp_random_plies"]), "--seed", str(99991 + g)],
            capture_output=True, text=True)
    res = json.loads(r.stdout.strip().splitlines()[-1])
    tmp = f + ".tmp"
    json.dump(res, open(tmp, "w"))
    os.replace(tmp, f)
    return res


def step_gate(g, s, c):
    res = gate(g, s, c)
    score = res.get("score", 0)
    promoted = score >= c["gate_min_score"]
    log(f"gen {g} gate vs {s['best']}: {res} -> {'PROMOTE' if promoted else 'reject'}")
    if promoted:
        best = f"{PDIR}/best_gen{g:04d}.bin"
        shutil.copy(f"{PDIR}/gen{g:04d}/net.bin", best)
        s["best"] = best
    metric(games=s["games"], positions=s["positions"], train_steps=s["train_steps"],
           net=os.path.basename(s["best"]), note=f"gen{g} gate score {score:.3f} {'promoted' if promoted else 'rejected'}")


def copy_atomic(src, dst):
    shutil.copy(src, dst + ".tmp")
    os.replace(dst + ".tmp", dst)


def train_val_loss(g):
    """val_loss from the last JSON line of train.out (None if missing/unparsable)."""
    try:
        lines = [l for l in open(f"{PDIR}/gen{g:04d}/train.out") if l.lstrip().startswith("{")]
        return float(json.loads(lines[-1])["val_loss"])
    except Exception:
        return None


def sanity(g, s, c):
    """Guard against promoting a broken net: finite val_loss and a short match vs the current best.
    Match result cached in gen dir sanity.json (written only after completion). Returns (ok, reason)."""
    out = f"{PDIR}/gen{g:04d}"
    vl = train_val_loss(g)
    if vl is None or vl != vl or vl in (float("inf"), float("-inf")):
        return False, f"val_loss not finite ({vl})"
    n = int(c["sanity_games"])
    if n <= 0 or not os.path.exists(s["best"]):
        return True, f"val_loss {vl:.5f}, no sanity match"
    f = out + "/sanity.json"
    if os.path.exists(f):
        res = json.load(open(f))
    else:
        r = run(["engine/match", "--net1", out + "/net.bin", "--net2", s["best"], "--games", str(n),
                 "--nodes", str(c["gate_nodes"]), "--threads", str(c["gate_threads"]),
                 "--random-plies", str(c["sp_random_plies"]), "--seed", str(55511 + g)],
                capture_output=True, text=True)
        res = json.loads(r.stdout.strip().splitlines()[-1])
        json.dump(res, open(f + ".tmp", "w"))
        os.replace(f + ".tmp", f)
    sc = res.get("score", 0)
    return sc >= c["sanity_min"], f"val_loss {vl:.5f}, sanity {sc:.3f} vs {os.path.basename(s['best'])}"


def step_accept(g, s, c):
    """Promote gen g unconditionally, then (every check_every gens) check vs the best from check_every gens
    earlier and roll back if it lost. State is only mutated in memory here; main() saves it together with
    gen+1, so a crash anywhere in this function re-runs it (the check is cached only once complete)."""
    ok, why = sanity(g, s, c)
    if not ok:  # keep best and init unchanged; next gen retrains from the current best on fresh data
        bp = s["best"][:-len(".bin")] + ".pt"
        if not (s.get("init") and os.path.exists(s["init"])) and os.path.exists(bp):
            s["init"] = bp  # else init_ckpt() would fall back to this broken gen's final.pt
        log(f"gen {g} NOT promoted (sanity failed: {why}); best stays {s['best']}")
        metric(games=s["games"], positions=s["positions"], train_steps=s["train_steps"],
               net=os.path.basename(s["best"]), note=f"gen{g} sanity FAILED ({why}), not promoted")
        return
    best = f"{PDIR}/best_gen{g:04d}.bin"
    best_pt = f"{PDIR}/best_gen{g:04d}.pt"
    copy_atomic(f"{PDIR}/gen{g:04d}/net.bin", best)
    copy_atomic(f"{PDIR}/gen{g:04d}/final.pt", best_pt)
    s["best"], s["init"] = best, best_pt
    log(f"gen {g} promoted (accept mode; {why})")
    metric(games=s["games"], positions=s["positions"], train_steps=s["train_steps"],
           net=os.path.basename(best), note=f"gen{g} promoted (accept mode)")
    ce = int(c["check_every"])
    if ce <= 0 or g < ce or g % ce != 0:
        return
    old = best_at(s, g - ce)
    if not old or os.path.abspath(old) == os.path.abspath(best):
        log(f"gen {g} check skipped: no distinct best for gen {g - ce} ({old})")
        return
    res = check(g, best, old, c)
    score, elo = res.get("score", 0), res.get("elo", 0)
    tag = f"gen{g} check vs {os.path.basename(old)} (gen{g - ce}) score {score:.3f} elo {elo:+.0f}"
    if score < c["rollback_below"]:
        old_pt = old[:-len(".bin")] + ".pt"
        s["best"] = old
        if os.path.exists(old_pt):
            s["init"] = old_pt
        else:  # e.g. a best from gate-mode days with no saved .pt: keep data from the old net, warn
            log(f"WARNING rollback: {old_pt} missing; next training warm-starts from {s['init']}")
        log(f"{tag} < {c['rollback_below']} -> ROLLBACK best={old} init={s['init']}  {res}")
        metric(games=s["games"], positions=s["positions"], train_steps=s["train_steps"],
               net=os.path.basename(old), note=f"{tag} ROLLBACK to {os.path.basename(old)}")
    else:
        log(f"{tag} {res}")
        metric(games=s["games"], positions=s["positions"], train_steps=s["train_steps"],
               net=os.path.basename(best), note=tag)


def main():
    os.makedirs(PDIR, exist_ok=True)
    while True:
        if os.path.exists("run/STOP"):
            log("run/STOP present; idling")
            time.sleep(300)
            continue
        c = cfg()
        s = load_state()
        g = s["gen"]
        if s["best"] == "none":  # gen-0 opponent: a randomly initialised net (decisive, diverse games)
            rb = f"{PDIR}/best_random.bin"
            run([sys.executable, "-c", "import sys,torch; sys.path.insert(0,'train'); import nnue_model as m, export as e; "
                 f"torch.manual_seed(12345); e.export_model(m.NNUE768({c['hidden']}), '{rb}')"])
            s["best"] = rb
            save_state(s)
        selfplay(g, s, c)
        train(g, s, c)
        if c["gate_mode"] == "gate":
            step_gate(g, s, c)
        else:
            step_accept(g, s, c)
        s["best_hist"][str(g)] = s["best"]
        for k in sorted(s["best_hist"], key=int)[:-60]:
            del s["best_hist"][k]
        s["gen"] = g + 1
        save_state(s)
        # prune data beyond window (+1 spare)
        gdirs = sorted(glob.glob(f"{DATA}/gen*"))
        for d in gdirs[:-(c["window_gens"] + 1)]:
            shutil.rmtree(d, ignore_errors=True)
        # prune old train dirs (keep last 4 + best files)
        tdirs = sorted(glob.glob(f"{PDIR}/gen*"))
        for d in tdirs[:-4]:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
