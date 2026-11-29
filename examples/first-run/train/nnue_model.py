"""nnue768 model, data loading and feature construction (shared by train.py, export.py, tests).

Record format (72 bytes, little-endian): uint8 board[64] (a1=0..h8=63; 0 empty, 1-6 white
P N B R Q K, 7-12 black), uint8 stm, uint8 result_stm (0 loss,1 draw,2 win), int16 score_stm,
uint16 ply, uint8 pad[2].

Feature index for perspective P (0 white, 1 black) of piece p on square sq:
  t = (p-1) % 6, c = (p-1) // 6, rel = 0 if c == P else 1, s = sq if P == 0 else sq ^ 56
  idx = (t*2 + rel)*64 + s          in [0, 768)
"""
import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RECORD_DTYPE = np.dtype([
    ("board", np.uint8, (64,)), ("stm", np.uint8), ("result", np.uint8),
    ("score", "<i2"), ("ply", "<u2"), ("pad", np.uint8, (2,)),
])
assert RECORD_DTYPE.itemsize == 72
NFEAT = 768
PAD = NFEAT  # padding index (zero row, never exported)
SCALE = 400.0


def _feature_luts(device):
    """lut[persp][piece] -> base offset (or -1 for empty); sq transform handled separately."""
    lut = torch.full((2, 13), -1, dtype=torch.long)
    for persp in range(2):
        for p in range(1, 13):
            t, c = (p - 1) % 6, (p - 1) // 6
            rel = 0 if c == persp else 1
            lut[persp, p] = (t * 2 + rel) * 64
    return lut.to(device)


_LUT_CACHE = {}


def board_features(boards, stm):
    """boards: (B,64) uint8 tensor, stm: (B,) tensor. Returns (idx_stm, idx_nstm) as (B,K) long
    tensors padded with PAD, K = max piece count in the batch."""
    dev = boards.device
    if dev not in _LUT_CACHE:
        _LUT_CACHE[dev] = (_feature_luts(dev), torch.arange(64, device=dev))
    lut, sq = _LUT_CACHE[dev]
    b = boards.long()
    occ = b != 0
    k = max(int(occ.sum(1).max().item()), 1)
    # move occupied squares to the front (stable), keep first k columns
    order = torch.argsort((~occ).to(torch.uint8), dim=1, stable=True)[:, :k]
    pcs = torch.gather(b, 1, order)
    valid = pcs != 0
    w = lut[0][pcs] + order
    bl = lut[1][pcs] + (order ^ 56)
    w = torch.where(valid, w, torch.full_like(w, PAD))
    bl = torch.where(valid, bl, torch.full_like(bl, PAD))
    s = stm.long().view(-1, 1).bool()
    return torch.where(s, bl, w), torch.where(s, w, bl)


class NNUE768(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.hidden = hidden
        self.ft = nn.EmbeddingBag(NFEAT + 1, hidden, mode="sum", padding_idx=PAD)
        nn.init.normal_(self.ft.weight, 0.0, 0.05)
        with torch.no_grad():
            self.ft.weight[PAD].zero_()
        self.ft_bias = nn.Parameter(torch.zeros(hidden))
        self.l1 = nn.Linear(2 * hidden, 32)
        self.l2 = nn.Linear(32, 32)
        self.l3 = nn.Linear(32, 1)

    def forward(self, idx_stm, idx_nstm):
        a = self.ft(idx_stm) + self.ft_bias
        b = self.ft(idx_nstm) + self.ft_bias
        x = torch.cat([a, b], 1).clamp(0.0, 1.0)
        x = self.l1(x).clamp(0.0, 1.0)
        x = self.l2(x).clamp(0.0, 1.0)
        return self.l3(x).squeeze(1)

    def eval_boards(self, boards, stm):
        return self(*board_features(boards, stm))


def list_data_files(spec):
    if os.path.isdir(spec):
        files = [os.path.join(spec, f) for f in os.listdir(spec)]
    else:
        files = glob.glob(spec)
    files = [f for f in files if os.path.isfile(f) and os.path.getsize(f) >= 72]
    return sorted(files, key=os.path.getmtime, reverse=True)  # newest first


def load_window(spec, max_positions):
    """Load the newest records up to max_positions. Returns a structured numpy array."""
    chunks, n = [], 0
    for f in list_data_files(spec):
        cnt = os.path.getsize(f) // 72
        if cnt == 0:
            continue
        mm = np.memmap(f, dtype=RECORD_DTYPE, mode="r", shape=(cnt,))
        take = min(cnt, max_positions - n)
        chunks.append(np.array(mm[cnt - take:]))  # newest records of the file
        n += take
        if n >= max_positions:
            break
    if not chunks:
        raise SystemExit(f"no data found for {spec}")
    return np.concatenate(chunks)
