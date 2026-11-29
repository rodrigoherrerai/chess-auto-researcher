"""Elo measurement against limited-strength Stockfish, run by the harness (root), not by agents.

The agents cannot run Stockfish and cannot write the result file, so the Elo curve on the
dashboard is produced only by this code. The engine under test runs as the agent user with
no network. Rules and game results are judged here with the python-chess library, which is
installed where only root can read it.

    python3 -m harness.measure '{"engine_cmd": "./engine/uci", "games": 200, "movetime_ms": 100}'
"""
import json
import math
import random
import shlex
import sys
import threading
import time

from . import isolation
from .common import ROOT, STATE, append_jsonl, write_json

sys.path.insert(0, isolation.HARNESS_LIBS)

SF_MIN, SF_MAX = 1320, 3190  # Stockfish's UCI_Elo range
BATCH = 16


def expected(r, anchor):
    return 1.0 / (1.0 + 10 ** ((anchor - r) / 400.0))


def estimate(games):
    """Maximum-likelihood rating from [(anchor_elo, score)], with a 95% half-width.
    Returns (elo, err, bound) where bound is 'below'/'above' when every game went one way."""
    if not games:
        return None, None, None
    total = sum(s for _, s in games)
    if total <= 0:
        return min(a for a, _ in games) - 400, None, "below"
    if total >= len(games):
        return max(a for a, _ in games) + 400, None, "above"
    lo, hi = 0.0, 5000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(expected(mid, a) for a, _ in games) < total:
            lo = mid
        else:
            hi = mid
    r = (lo + hi) / 2
    info = sum(expected(r, a) * (1 - expected(r, a)) for a, _ in games) * (math.log(10) / 400) ** 2
    return r, (1.96 / math.sqrt(info) if info > 0 else None), None


def play_game(chess, engine, sf, opening, engine_white, movetime):
    """One game. Returns (score for the engine under test, reason)."""
    import chess.engine as ce
    board = chess.Board()
    for mv in opening:
        board.push(mv)
    limit = ce.Limit(time=movetime)
    while not board.is_game_over(claim_draw=True) and board.ply() < 400:
        ours = (board.turn == chess.WHITE) == engine_white
        try:
            res = (engine if ours else sf).play(board, limit)
            if res.move is None or res.move not in board.legal_moves:
                raise ce.EngineError("illegal or missing move")
            board.push(res.move)
        except Exception as e:  # noqa: BLE001 - any failure of the tested engine loses the game
            if ours:
                return 0.0, "engine failure: %s" % type(e).__name__
            raise
    if board.ply() >= 400 and not board.is_game_over(claim_draw=True):
        return 0.5, "move limit"
    out = board.outcome(claim_draw=True)
    if out.winner is None:
        return 0.5, out.termination.name.lower()
    return (1.0 if out.winner == (chess.WHITE if engine_white else chess.BLACK) else 0.0), out.termination.name.lower()


def random_opening(chess, rng, plies):
    """Random legal moves, so no opening book is involved."""
    while True:
        board, moves = chess.Board(), []
        for _ in range(plies):
            mv = rng.choice(list(board.legal_moves))
            board.push(mv)
            moves.append(mv)
            if board.is_game_over():
                break
        else:
            return moves


def run(req):
    import chess
    import chess.engine as ce
    sf_path = isolation.stockfish_path()
    if not sf_path:
        raise SystemExit("Stockfish is not installed")
    games_wanted = max(32, min(1000, int(req.get("games", 200))))
    movetime = max(20, min(2000, int(req.get("movetime_ms", 100)))) / 1000.0
    workers = max(1, min(16, int(req.get("workers", 4))))
    cmd = isolation.wrap(shlex.split(str(req["engine_cmd"])), no_network=True)
    rng = random.Random(int(req.get("seed", time.time())))
    results, lock, failures = [], threading.Lock(), []
    anchor = max(SF_MIN, min(SF_MAX, int(req.get("guess", SF_MIN))))
    t0 = time.time()

    while len(results) < games_wanted:
        jobs = []
        for _ in range(BATCH // 2):
            op = random_opening(chess, rng, rng.choice((4, 6, 8)))
            jobs += [(op, True), (op, False)]  # each opening is played with both colours

        def worker(share, a=anchor):
            eng = sf = None
            try:
                eng = ce.SimpleEngine.popen_uci(cmd, cwd=str(ROOT), env=isolation.agent_env(), timeout=120)
                sf = ce.SimpleEngine.popen_uci(sf_path, timeout=30)
                sf.configure({"Threads": 1, "Hash": 32, "UCI_LimitStrength": True, "UCI_Elo": a})
                for op, white in share:
                    score, why = play_game(chess, eng, sf, op, white, movetime)
                    with lock:
                        results.append((a, score))
                        if why.startswith("engine failure"):
                            failures.append(why)
                    if why.startswith("engine failure"):
                        break  # a broken engine is restarted for the next batch
            except Exception as e:  # noqa: BLE001
                with lock:
                    failures.append("%s: %s" % (type(e).__name__, str(e)[:120]))
            finally:
                for x in (eng, sf):
                    try:
                        if x:
                            x.quit()
                    except Exception:  # noqa: BLE001
                        try:
                            x.close()
                        except Exception:  # noqa: BLE001
                            pass

        before = len(results)
        threads = [threading.Thread(target=worker, args=(jobs[i::workers],)) for i in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elo, err, bound = estimate(results)
        write_json(STATE / "measure_result.json", {
            "status": "running", "games": len(results), "elo": elo and round(elo), "failures": len(failures)})
        if len(results) == before or len(failures) > max(8, len(results) // 4):
            break  # the engine does not start or keeps failing: stop instead of looping
        if elo is not None:
            anchor = max(SF_MIN, min(SF_MAX, int(round(elo / 10.0) * 10)))

    elo, err, bound = estimate(results)
    per = {}
    for a, s in results:
        w = per.setdefault(str(a), [0, 0, 0])
        w[0 if s == 1 else 1 if s == 0.5 else 2] += 1
    rec = {
        "ts": time.time(), "source": "harness.measure", "net": str(req.get("net") or "")[:80],
        "elo": round(elo) if elo is not None else None, "elo_err": round(err) if err else None,
        "bound": bound, "games": len(results), "by_anchor_wdl": per,
        "movetime_ms": int(movetime * 1000), "engine_failures": len(failures),
        "failure_sample": failures[:3], "seconds": round(time.time() - t0),
        "note": "vs Stockfish UCI_LimitStrength, %d ms/move, random openings, both colours" % int(movetime * 1000),
        "valid": bool(results) and bound is None and len(results) >= 32 and len(failures) <= len(results) // 10,
    }
    isolation.AUDIT.mkdir(exist_ok=True)
    append_jsonl(isolation.AUDIT / "elo.jsonl", rec)
    write_json(STATE / "measure_result.json", dict(rec, status="done"))
    return rec


if __name__ == "__main__":
    try:
        print(json.dumps(run(json.loads(sys.argv[1]))))
    except Exception as e:  # noqa: BLE001
        write_json(STATE / "measure_result.json",
                   {"status": "failed", "ts": time.time(), "error": "%s: %s" % (type(e).__name__, str(e)[:300])})
        raise
