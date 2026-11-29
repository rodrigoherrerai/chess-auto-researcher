# Bigger hidden layer at equal time (exp/big, cuda:1)

Question: does H=512 (or 1024) beat H=256 at equal *time per move*, given the slower eval?

## Setup
- Data: frozen list of the current window, data/gen0055..gen0067 (1300 files, 19,079,559 positions), read in place
  (exp/big/filelist.txt; exp/big/train_fixed.py = stock train/train.py with the file list pinned, because the live
  pipeline prunes gens while we train). Nothing copied.
- Training (exp/big/train_all.sh): all from scratch (no --init), seed 0, batch 16384, lr 1e-3 cosine to 5%,
  lambda 0.1, cuda:1. Runs: H256 / H512 at 10k and 30k steps, H1024 at 30k steps (5 runs concurrently on one GPU).
- Inference check: engine/nnue.cpp is generic in H (NNUE_MAX_H=1024, AVX2 paths loop over H in 8/64-wide blocks,
  nothing hardcoded to 256). engine/uci loads 256/512/1024 nets fine. engine/match already has --movetime.

## NPS (exp/big/nps.py: 12 positions x 200k nodes, wall-timed, 1 pinned core, machine shared with live pipeline)
Random-init nets (load check): live best_gen0067 (H256) 214k, rand256 189k, rand512 120k, rand1024 71k nps.
