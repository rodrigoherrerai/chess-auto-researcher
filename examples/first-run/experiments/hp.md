# HP sweep on cuda:1 (exp/hp)

Setup: all nets warm-started from checkpoints/pipeline/best_gen0047.pt, data = snapshot copy of data/gen0037..gen0048
(12 gens, 1200 files, mtimes preserved) in exp/hp/data. Stock train/train.py (already has cosine LR decay to 5% floor,
`--lr-min-frac 0.05`, applied in all runs incl. the pipeline). seed 0 => identical val split for all runs.
lambda: target t = lam*R + (1-lam)*sigmoid(score/400), R = game result in {0,0.5,1}; lam=1.0 = pure game result,
lam=0 = pure search score. val_loss is against each run's own target, so it is NOT comparable across lambda values.
Matches: engine/match net vs base, 1000 games, --nodes 10000, --threads 12, --random-plies 8, --seed 4242.
Elo CI = 95% from engine/match.

## Results (appended as each finishes)
- 2026-11-29 10:01:49 **A** (steps 6000, lr 1e-3, lam 0.75, cosine): val_loss/sec 0.04743 106.8 (base 0.047815 50.5); vs base: {"net1": "exp/hp/runs/A/net.bin", "net2": "exp/hp/runs/base/net.bin", "games": 1000, "w": 344, "d": 117, "l": 539, "score": 0.4025, "elo": -68.6, "elo_lo": -89.5, "elo_hi": -48.3, "nodes": 10000}
- 2026-11-29 10:12:50 **C** (steps 2000, lr 1e-3, lam 0.5): val_loss/sec 0.024331 50.9 (base 0.047815 50.5); vs base: {"net1": "exp/hp/runs/C/net.bin", "net2": "exp/hp/runs/base/net.bin", "games": 1000, "w": 577, "d": 110, "l": 313, "score": 0.6320, "elo": 93.9, "elo_lo": 73.3, "elo_hi": 115.3, "nodes": 10000}
- 2026-11-29 10:16:44 **D** (steps 2000, lr 1e-3, lam 1.0): val_loss/sec 0.081215 55.1 (base 0.047815 50.5); vs base: {"net1": "exp/hp/runs/D/net.bin", "net2": "exp/hp/runs/base/net.bin", "games": 1000, "w": 288, "d": 136, "l": 576, "score": 0.3560, "elo": -103.0, "elo_lo": -124.1, "elo_hi": -82.5, "nodes": 10000}
- 2026-11-29 10:27:26 **E** (steps 6000, lr 3e-4, lam 0.75, cosine): val_loss/sec 0.047829 117.7 (base 0.047815 50.5); vs base: {"net1": "exp/hp/runs/E/net.bin", "net2": "exp/hp/runs/base/net.bin", "games": 1000, "w": 432, "d": 127, "l": 441, "score": 0.4955, "elo": -3.1, "elo_lo": -23.3, "elo_hi": 17.0, "nodes": 10000}
- 2026-11-29 10:32:58 **B** (steps 12000, lr 1e-3, lam 0.75, cosine): val_loss/sec 0.047118 70.4 (base 0.047815 50.5); vs base: {"net1": "exp/hp/runs/B/net.bin", "net2": "exp/hp/runs/base/net.bin", "games": 1000, "w": 340, "d": 99, "l": 561, "score": 0.3895, "elo": -78.1, "elo_lo": -99.3, "elo_hi": -57.4, "nodes": 10000}
- 2026-11-29 10:44:36 **F** (steps 2000, lr 1e-3, lam 0.25) **vs C (not base)**: val_loss/sec 0.010682 52.1 (C 0.024331 50.9, own target); vs C: {"net1": "exp/hp/runs/F/net.bin", "net2": "exp/hp/runs/C/net.bin", "games": 1000, "w": 574, "d": 123, "l": 303, "score": 0.6355, "elo": 96.6, "elo_lo": 76.0, "elo_hi": 117.8, "nodes": 10000}
- 2026-11-29 10:48:13 **G** (steps 2000, lr 1e-3, lam 0.0) **vs C (not base)**: val_loss/sec 0.006873 25.6 (C 0.024331 50.9, own target); vs C: {"net1": "exp/hp/runs/G/net.bin", "net2": "exp/hp/runs/C/net.bin", "games": 1000, "w": 623, "d": 124, "l": 253, "score": 0.6850, "elo": 135.0, "elo_lo": 114.0, "elo_hi": 156.9, "nodes": 10000}

## Summary (2026-11-29 10:50)
Elo vs base (lam 0.75, 2000 steps): A 6000 steps -69 [-90,-48]; B 12000 steps -78 [-99,-57]; E lr3e-4 6000 steps -3 [-23,+17];
C lam 0.5 +94 [+73,+115]; D lam 1.0 -103 [-124,-83]. Vs C: F lam 0.25 +97 [+76,+118]; G lam 0.0 +135 [+114,+157].
Chaining F and G through C (not a direct match) gives about +190 to +230 vs base for lam 0.25 to 0.
- More steps hurts, even though val_loss falls (A 0.04743, B 0.04712 vs 0.04782). The val split is per position,
  so it shares games with train. Its loss tracks memorisation of the 15M-position window, not playing strength. Do not use it to choose steps.
- Lower lambda (more weight on search score, less on game result) is strongly monotone better: 1.0 < 0.75 < 0.5 < 0.25 < 0.0.
- Cosine LR decay is already in train/train.py (--lr-min-frac 0.05) and is used by the pipeline. No train.py diff is needed for any of this.
Recommendation: steps 2000, lr 1e-3, cosine (unchanged), lambda_later 0.0 (or 0.25 as a hedge), set in run/pipeline_cfg.json only.
Caveats: all nets are warm-started from the same gen-47 init and judged on a single data window. lam 0 has no game-result anchor
over many generations (pure self-distillation of search scores), so watch the pipeline's check/rollback matches. F was not played against G directly.
