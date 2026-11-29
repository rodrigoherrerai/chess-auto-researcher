# int8/int16 quantized NNUE inference (exp/int8)

Net: exp/int8/ref.bin (H=256). Engine copy: exp/int8/engine. Tools: exp/int8/tools (mkfen.py, bench.py, ...).
Baseline binary saved as exp/int8/uci_old (built from the unmodified copy).

## 1. Profile (baseline, float L1+, int32 accumulator)
Method: temporary copy of search.cpp in /tmp with rdtsc timers around Searcher::evaluate
(accumulator update/refresh vs nnue_forward), `go nodes 1000000` on 3 positions of tools/bench12.fen,
1 thread, machine shared with self-play load.

| pos | evals | acc update % | forward % | cycles/acc | cycles/forward |
|---|---|---|---|---|---|
| 2 | 784k | 21.3 | 44.5 | 3465 | 7248 |
| 7 | 917k | 18.7 | 45.4 | 2736 | 6625 |
| 11 | 800k | 22.8 | 46.7 | 3888 | 7964 |

=> eval is ~65% of search time (forward ~45%, accumulator ~20%). Cycle counts are rdtsc (wall) on a loaded box.
Baseline speed (tools/bench.py, 12 pos x 200k nodes, child CPU time): ~188k nps.

## 2. Implementation (exp/int8/engine)
Net file format and trainer unchanged; quantization happens in nnue_load().
- Activation in the float model: clipped ReLU clamp(x,0,1) after FT, L1 and L2 (matched exactly: L1 input
  is clamp(acc_q, 0, QA), QA <-> 1.0). Perspective order [stm, nstm] unchanged.
- Feature transformer: int16 weights/bias at scale QA; accumulator `NNUEAccumulator::v` is now int16.
  Incremental update (nnue_update_from) is a fused AVX2 int16 add/sub pass (8 ymm regs = 128 lanes/block).
  QA is the largest value <= 1024 such that |bias| + 32 largest |rows| per neuron fits int16
  (guaranteed no overflow; ref.bin -> QA = 854).
- Layer 1: **int16 weights** (default), int32 sums with AVX2 `_mm256_madd_epi16` over 2-input chunks, skipping
  all-zero chunks (CReLU sparsity). QB = largest scale with 2H*QA*|w_q| < 2^31 (exact sums; ref.bin QB=3154).
- int8 L1 (the requested `maddubs` path) is implemented behind `-DNNUE_L1_INT8` (QA=255, u8 inputs, int8
  weights with a real-valued QB chosen so no maddubs int16 pair can saturate), but it is NOT the default:
  see accuracy table — this net was not trained quantization-aware and int8 L1 + QA=255 costs 11.5 cp mean.
- Layers 2-3: float (32x32, negligible).
- Scalar (non-AVX2) fallback paths produce bit-identical integer results (checked: same eval checksum over
  20k positions + 318k walk positions, AVX2 vs -O2 no-AVX2 build, both with -ffp-contract=off).

## 3. Accuracy (engine/nnue_qtest, 20,000 positions from data/gen0082 self-play, vs dense float reference)
The float reference (nnue_evaluate_float_raw) was checked to equal the original engine's eval exactly on 3000
positions (mean/max diff 0).

| variant | QA | mean abs cp | rms | max abs cp | >5cp | >10cp |
|---|---|---|---|---|---|---|
| int16 FT (QA 255) + int8 L1 (maddubs) | 255 | 11.46 | 17.15 | 138 | 12080 | 7695 |
| int16 FT (QA 255) + int16 L1 | 255 | 5.05 | 7.32 | 81 | 6861 | 2682 |
| **int16 FT (adaptive QA) + int16 L1 (default)** | 854 | **1.45** | 2.12 | **16** | 450 | 22 |

Error is dominated by rounding of FT weights (scales ~1/QA) and int8 L1 weights; the net's output gain (400 cp
per unit) amplifies it. Default meets target (mean <= 2, max ~15).
Incremental exactness: 318,307 random-walk positions, update_from and add/sub_piece chains == full refresh
bit-for-bit (0 mismatches); NNUE_VERIFY=1 in search: 187,588 evals, 0 mismatches.
test.sh: ALL TESTS PASSED (new step: nnue_qtest on a random net, incremental == refresh).

## 4. Speed (tools/bench.py: 12 middlegame positions (tools/bench12.fen) x 200k nodes, 1 thread, 2 rounds,
binaries interleaved per position, order alternating; time = search CPU time read from /proc/PID/stat)

| binary | nps | vs old |
|---|---|---|
| uci_old (float L1, int32 acc) | 520,607 | 1.00 |
| **uci_new (int16 acc + int16 L1, default)** | 612,245 | **1.18** |
| uci_int8 (-DNNUE_L1_INT8, QA 255) | 726,172 | 1.39 (but 11.5 cp mean error) |

Repeat after the matches (3 rounds, lighter machine load, so absolute nps higher): old 797,342; new 939,948
(**1.18x**); int8 1,100,917 (1.38x). Ratios are stable across runs; absolute nps depends on machine load.

Notes:
- Each `uci` process spends ~0.68 s CPU in init_tables() at start-up (callgrind: 2.7 G instructions of a
  3.3 G-instruction 100k-node run). bench.py excludes it; a naive wall/CPU-per-process measurement makes every
  eval change look ~4x smaller (old naive bench: +4.6%). This start-up cost also hits every match game / measurement that spawns `uci`.
- callgrind (100k nodes, pos 7): Searcher::evaluate = 439 M instr old vs 408 M new, out of ~630 M for the
  search itself, i.e. eval is ~65-70% of search work. Instruction counts barely drop because CReLU sparsity is
  already exploited: 168/512 inputs non-zero per position, but 140/256 input *pairs* (madd granularity) and
  101/128 quads (maddubs granularity) are non-zero, so the integer paths do nearly as many SIMD steps as the
  float path. The gain comes from smaller weights (L1: 64 KB float -> 32 KB int16 -> 16 KB int8, FT rows
  1 KB -> 0.5 KB) i.e. cache traffic. Re-ordering FT neurons to cluster zeros would only cut pairs 134 -> 126
  (measured offline), not implemented.

## 5. Strength: uci_new vs uci_old, same net ref.bin (/opt/chess-zero/engine/match, 12 threads, random-plies 8)

| condition | games | W-D-L (new) | score | Elo (new - old) | 95% CI |
|---|---|---|---|---|---|
| --movetime 50, seed 4242 | 400 | 177-83-140 | 0.546 | **+32.2** | [+2.0, +63.0] |
| --nodes 10000, seed 4343 | 400 | 153-86-161 | 0.490 | -6.9 | [-37.3, +23.2] |

Fixed-time: new is stronger (speed gain converts to Elo; CI excludes 0 but only just). Fixed-nodes:
no measurable accuracy loss (consistent with 0; CI +-30). Logs: exp/int8/logs/match_*.log.

## 6. Files changed (all in exp/int8/engine; live engine untouched)
- nnue.cpp: quantization at load (adaptive QA int16 FT, int16 L1 default, int8 L1 under -DNNUE_L1_INT8),
  int16 AVX2 incremental update, integer L1 forward, float reference nnue_evaluate_float_raw(),
  nnue_quant_info(); load now rejects H % 4 != 0 and non-finite FT/L1 weights.
- nnue_internal.h: NNUEAccumulator::v is int16_t (was int32_t); declarations of the two new functions.
- nnue_qtest.cpp (new): accuracy vs float + incremental==refresh + checksum; --make-random-net for tests.
- build.sh: also builds nnue_qtest. test.sh: new step "nnue incremental == refresh" (random net).
- search.cpp/search.h unchanged (NNUE_VERIFY still works: 0 mismatches).
Helpers outside engine: tools/mkfen.py, tools/bench.py, tools/pos20k.fen, tools/bench12.fen;
originals saved as exp/int8/nnue.cpp.orig, nnue_internal.h.orig; binaries uci_old, uci_new, uci_int8.

## Recommendation
Adopt the int16 version (drop-in: same net format, same trainer, ~+18% nps, +32 Elo at 50 ms, equal at fixed
nodes). Int8 L1 needs quantization-aware training (clamp L1 weights to |w| <= ~0.8 / fake-quant in the trainer)
before its +39% nps is usable. Separately worth a look: ~0.7 s init_tables() at every `uci` start.
