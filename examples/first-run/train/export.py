"""Export an nnue768 checkpoint to the binary net file read by engine/nnue.cpp.

Binary layout (little-endian):
  char[8]  magic "NNUE768\\0"
  uint32   version = 1
  uint32   H (feature-transformer width)
  float32  ft_weight[768][H]   feature-major: row f is the H-vector added for feature f
  float32  ft_bias[H]
  float32  l1_weight[32][2H]   row-major (out, in); input = [acc_stm, acc_nstm]
  float32  l1_bias[32]
  float32  l2_weight[32][32]
  float32  l2_bias[32]
  float32  l3_weight[32]
  float32  l3_bias[1]
Feature index: see nnue_model.py docstring. eval_cp = round(400 * y), stm view.

Usage: python3 train/export.py checkpoint.pt out.bin
"""
import struct
import sys

import numpy as np
import torch

MAGIC = b"NNUE768\0"


def export_model(model, path):
    H = model.hidden
    sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    parts = [
        sd["ft.weight"][:768], sd["ft_bias"], sd["l1.weight"], sd["l1.bias"],
        sd["l2.weight"], sd["l2.bias"], sd["l3.weight"].reshape(32), sd["l3.bias"].reshape(1),
    ]
    with open(path + ".tmp", "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", 1, H))
        for p in parts:
            f.write(np.ascontiguousarray(p, dtype="<f4").tobytes())
    import os
    os.replace(path + ".tmp", path)


def load_checkpoint_model(ckpt_path):
    from nnue_model import NNUE768
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = NNUE768(ck["hidden"])
    m.load_state_dict(ck["model"])
    return m


if __name__ == "__main__":
    sys.path.insert(0, __import__("os").path.dirname(__file__))
    export_model(load_checkpoint_model(sys.argv[1]), sys.argv[2])
    print("exported", sys.argv[2])
