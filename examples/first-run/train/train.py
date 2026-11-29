"""Train the nnue768 net on self-play records. See README.md.

Loss: MSE(sigmoid(y), t), t = lambda*R + (1-lambda)*sigmoid(score/400), R = result/2.
Mate scores (|score| >= 30000) use t = R.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_model import NNUE768, SCALE, board_features, load_window  # noqa: E402
from export import export_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory or glob of record files")
    ap.add_argument("--max-positions", type=int, default=50_000_000)
    ap.add_argument("--init", default=None, help="checkpoint .pt to continue from")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min-frac", type=float, default=0.05, help="cosine floor as fraction of lr")
    ap.add_argument("--lambda", dest="lam", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    log = open(os.path.join(a.out_dir, "train.log"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    dev = torch.device(a.device if torch.cuda.is_available() or not a.device.startswith("cuda") else "cpu")
    t0 = time.time()
    rec = load_window(a.data, a.max_positions)
    n = len(rec)
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(n)
    nval = max(1, int(n * a.val_frac)) if n > 1 else 0
    boards = torch.from_numpy(np.ascontiguousarray(rec["board"])).to(dev)
    stm = torch.from_numpy(rec["stm"].copy()).to(dev)
    R = torch.from_numpy(rec["result"].astype(np.float32) / 2).to(dev)
    score = torch.from_numpy(rec["score"].astype(np.float32)).to(dev)
    mate = score.abs() >= 30000
    t_all = torch.where(mate, R, a.lam * R + (1 - a.lam) * torch.sigmoid(score / SCALE))
    del rec
    val_idx = torch.from_numpy(perm[:nval]).to(dev)
    tr_idx = torch.from_numpy(perm[nval:]).to(dev)
    ntr = len(tr_idx)
    say(f"loaded {n} positions ({ntr} train, {nval} val) in {time.time()-t0:.1f}s on {dev}")

    model = NNUE768(a.hidden).to(dev)
    step0 = 0
    if a.init:
        ck = torch.load(a.init, map_location=dev, weights_only=False)
        if ck["hidden"] != a.hidden:
            raise SystemExit(f"--init hidden {ck['hidden']} != --hidden {a.hidden}")
        model.load_state_dict(ck["model"])
        say(f"init from {a.init}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    def lr_at(s):
        f = a.lr_min_frac + (1 - a.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * min(s / max(a.steps, 1), 1.0)))
        return a.lr * f

    def loss_on(idx):
        bt = boards[idx]
        y = model(*board_features(bt, stm[idx]))
        return torch.mean((torch.sigmoid(y) - t_all[idx]) ** 2)

    @torch.no_grad()
    def val_loss():
        if nval == 0:
            return float("nan")
        model.eval()
        tot = 0.0
        for i in range(0, nval, 65536):
            j = val_idx[i:i + 65536]
            tot += loss_on(j).item() * len(j)
        model.train()
        return tot / nval

    def save(tag):
        p = os.path.join(a.out_dir, f"{tag}.pt")
        torch.save({"model": model.state_dict(), "hidden": a.hidden, "step": step0 + s,
                    "args": vars(a)}, p + ".tmp")
        os.replace(p + ".tmp", p)
        return p

    say(f"start: val_loss {val_loss():.6f}")
    last_ck = time.time()
    tw, pos_since, run_loss, run_n = time.time(), 0, 0.0, 0
    order = tr_idx[torch.randperm(ntr, device=dev)]
    ptr = 0
    vl = float("nan")
    s = 0
    for s in range(1, a.steps + 1):
        if ptr + a.batch > ntr:
            order = tr_idx[torch.randperm(ntr, device=dev)]
            ptr = 0
        idx = order[ptr:ptr + a.batch]
        ptr += a.batch
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        loss = loss_on(idx)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        pos_since += len(idx)
        if s % 50 == 0:
            run_loss += loss.item()
            run_n += 1
        if s % a.val_every == 0 or s == a.steps:
            vl = val_loss()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            el = time.time() - tw
            say(f"step {s} train_loss {run_loss/max(run_n,1):.6f} val_loss {vl:.6f} "
                f"pos/s {pos_since/el:.0f} lr {lr_at(s):.2e}")
            tw, pos_since, run_loss, run_n = time.time(), 0, 0.0, 0
        if time.time() - last_ck > a.ckpt_minutes * 60:
            save("last")
            last_ck = time.time()
    ck = save("last")
    save("final")
    net = os.path.join(a.out_dir, "net.bin")
    export_model(model, net)
    res = {"val_loss": vl, "steps": a.steps, "positions": n, "checkpoint": ck, "net": net,
           "seconds": round(time.time() - t0, 1)}
    say(json.dumps(res))


if __name__ == "__main__":
    main()
