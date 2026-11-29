"""Tests: (1) C++ engine/nnue.cpp matches PyTorch eval within 1 cp; (2) training end to end on
a synthetic learnable fixture (target = sign of piece-count difference; test fixture only).
Run: python3 train/test_nnue.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from nnue_model import NNUE768, RECORD_DTYPE  # noqa: E402
from export import export_model  # noqa: E402


def random_boards(rng, n):
    boards = np.zeros((n, 64), np.uint8)
    for i in range(n):
        sqs = rng.permutation(64)
        boards[i, sqs[0]] = 6
        boards[i, sqs[1]] = 12
        k = rng.integers(0, 31)
        others = rng.choice([1, 2, 3, 4, 5, 7, 8, 9, 10, 11], size=k)
        boards[i, sqs[2:2 + k]] = others
    return boards, rng.integers(0, 2, n).astype(np.uint8)


def build_driver(tmp):
    exe = os.path.join(tmp, "nnue_check")
    subprocess.run(["g++", "-O3", "-march=native", "-I", os.path.join(ROOT, "engine"),
                    os.path.join(HERE, "nnue_check.cpp"), os.path.join(ROOT, "engine", "nnue.cpp"),
                    "-o", exe], check=True)
    return exe


def test_cpp_matches_torch(tmp, exe):
    rng = np.random.default_rng(1)
    worst = 0
    for hidden in (256, 64):
        torch.manual_seed(hidden)
        m = NNUE768(hidden)
        with torch.no_grad():  # larger random weights so outputs span many cp values
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.3)
            m.ft.weight[768].zero_()
        m.eval()
        boards, stm = random_boards(rng, 2000)
        with torch.no_grad():
            y = m.eval_boards(torch.from_numpy(boards), torch.from_numpy(stm)).double().numpy()
        ref = np.clip(np.round(y * 400), -20000, 20000).astype(int)
        net = os.path.join(tmp, f"net{hidden}.bin")
        export_model(m, net)
        pos = os.path.join(tmp, "pos.bin")
        np.concatenate([boards, stm[:, None]], 1).astype(np.uint8).tofile(pos)
        out = subprocess.run([exe, net, pos, "200000"], check=True, capture_output=True, text=True).stdout.split("\n")
        cpp = np.array([int(x) for x in out[:len(ref)]])
        diff = np.abs(cpp - ref).max()
        worst = max(worst, diff)
        print(f"H={hidden}: {len(ref)} positions, eval range [{ref.min()},{ref.max()}], "
              f"std {ref.std():.0f}, max |cpp-torch| = {diff} cp; {out[len(ref)]}")
        assert diff <= 1, diff
    # stm symmetry sanity: colour-flipped board with flipped stm must give the same eval
    b2 = boards.reshape(-1, 8, 8)[:, ::-1, :].reshape(-1, 64).copy()
    b2 = np.where(b2 == 0, 0, np.where(b2 <= 6, b2 + 6, b2 - 6)).astype(np.uint8)
    with torch.no_grad():
        y2 = m.eval_boards(torch.from_numpy(b2), torch.from_numpy(1 - stm)).numpy()
    assert np.abs(y2 - y).max() < 1e-4, "colour-flip symmetry broken"
    print("colour-flip symmetry OK")
    return worst


def test_training(tmp):
    rng = np.random.default_rng(2)
    n = 400_000
    boards, stm = random_boards(rng, n)
    rec = np.zeros(n, RECORD_DTYPE)
    rec["board"] = boards
    rec["stm"] = stm
    white = ((boards >= 1) & (boards <= 6)).sum(1)
    black = (boards >= 7).sum(1)
    d = np.where(stm == 0, white - black, black - white)
    rec["result"] = np.sign(d) + 1
    rec["score"] = np.clip(d * 100, -32000, 32000)
    rec["score"][:1000] = 31000  # some mate scores exercise the result-only path
    data = os.path.join(tmp, "data")
    os.makedirs(data)
    rec[: n // 2].tofile(os.path.join(data, "a.bin"))
    rec[n // 2:].tofile(os.path.join(data, "b.bin"))
    out = os.path.join(tmp, "out")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    r = subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "--data", data, "--out-dir", out,
                        "--steps", "600", "--batch", "4096", "--lambda", "0.5", "--val-every", "200",
                        "--hidden", "128", "--device", dev], check=True, capture_output=True, text=True)
    lines = r.stdout.strip().split("\n")
    print("\n".join("  " + x for x in lines))
    start = float(lines[1].split()[-1])
    res = json.loads(lines[-1])
    assert res["val_loss"] < 0.5 * start, (start, res["val_loss"])
    assert os.path.getsize(res["net"]) == 16 + 4 * (768 * 128 + 128 + 32 * 256 + 32 + 32 * 32 + 32 + 32 + 1)
    # resume from checkpoint works
    subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "--data", data, "--out-dir", out + "2",
                    "--steps", "10", "--batch", "4096", "--hidden", "128", "--device", dev,
                    "--init", res["checkpoint"]], check=True, capture_output=True)
    print(f"training OK: val loss {start:.4f} -> {res['val_loss']:.4f}; resume OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = build_driver(tmp)
        test_cpp_matches_torch(tmp, exe)
        test_training(tmp)
    print("ALL TESTS PASSED")
