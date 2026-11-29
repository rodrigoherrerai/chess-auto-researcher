# Lab journal

## Day 0.0 — wake 1 (2026-11-28)

State: empty repo. No engine, no train.sh. Tools: g++13, clang, Python, torch 2.8 cu128, numpy. 112 CPUs, 2x RTX 4090.
data/ and checkpoints/ are symlinks to /workspace (network volume, survives pod restart); local disk is wiped on restart.

### Decision: approach = alpha-beta + small NNUE, trained from zero by self-play
Why: 112 CPU cores are the big resource; the measurement is 100 ms/move, where a fast CPU alpha-beta
search with a small efficiently updatable net gets far more Elo per compute than MCTS+big net
(GPU would mostly sit in inference). GPUs are used for training only. Bootstrapping NNUE from
zero: gen-0 net is random/zero -> shallow search games -> train on game results (WDL) -> iterate,
blending in search scores (lambda) once evals become meaningful. Revisit MCTS only if the
NNUE bootstrap stalls (record evidence first).

### Interfaces fixed this wake (so engineers can work in parallel)
- Training record (binary, little-endian, 72 bytes): uint8 board[64] (a1=0..h8=63; 0 empty,
  1-6 white PNBRQK, 7-12 black PNBRQK), uint8 stm (0 white,1 black), uint8 result_stm
  (0 loss,1 draw,2 win from side-to-move view), int16 score_stm (search score cp, stm view),
  uint16 ply, uint8 pad[2].
- Net v1 ("nnue768"): input 768 = 12 piece types x 64 squares per perspective (black perspective
  mirrored vertically and colours swapped), feature transformer 768->H (H=256), both
  perspectives [stm, nstm] concatenated -> clipped ReLU -> 32 -> CReLU -> 32 -> CReLU -> 1.
  Output*400 = cp. Float32 weights file with magic header. Trainer target:
  sigmoid(out) vs lambda*result + (1-lambda)*sigmoid(score/400).
- C++ engine: engine/build.sh -> engine/uci (UCI) and engine/selfplay (data generator).

### Started
- engineer A: chess core (movegen, perft gate, rules tests), alpha-beta search, UCI, selfplay tool, match tool.
- engineer B: PyTorch trainer + net export + C++ NNUE inference module (engine/nnue.*) with cross-check test.
Next wake: integrate, run perft gate, write run/train.sh (gen loop), start gen-0.
- Lead wrote run/pipeline.py (selfplay 100 procs -> train (warm start, window 6 gens) -> gate 400 games vs best, promote at >=0.52) and run/train.sh.pending (to be renamed run/train.sh once engine+trainer pass tests). Needs train.py to accept --data @filelist.
- Engineer A done: engine/test.sh ALL PASS (perft startpos d6, kiwipete d5, CPW pos3 d6, pos4 (+mirror) d5, pos5 d5, pos6 d5; 100 rules checks; UCI/selfplay/match tests). Search ~8.5M nps with no net.
- Engineer B done: train/test_nnue.py ALL PASS (C++ vs torch eval 0 cp diff on 4000 boards), trainer 3.5M pos/s on a 4090, C++ full-refresh eval ~220k/s/core.
- Finding: with no net (eval 0) self-play is 90% repetition draws -> useless labels. With a random-init net games are ~95% decisive. Decision: gen-0 plays with a random-init net (seed 12345) + temp-cp 30; pipeline auto-creates it.
- Throughput with net is the bottleneck: ~20-40 recorded pos/s/core at 5000 nodes (full refresh per node). Profiler started on incremental accumulator + SIMD in engine_dev/ (copy; running binaries untouched).
- Pipeline cfg: 100 procs x 100 games/gen (~1M pos), train 2000 steps x 16384 warm-started, window = newest 30M positions, gate 400 games @5000 nodes, promote >= 0.52.
- Reviewer started on the pipeline; launch after its findings are addressed.
- Reviewer verdict: accept. Fixed: gate now 800 games, promote >= 0.53 (~2.2 SE); uci exits 2 if --net fails to load (prevents fake promotion vs eval-0); removed MVV-LVA piece-rank/promo-bonus ordering from search.cpp (ruled typed-in piece-value knowledge; interim = generation order; learned capture history requested from profiler in engine_dev). Accepted as intended: warm-start from newest candidate even if rejected (continuous training). Low items (val split by position, seed constant, double-count on kill) noted, not fixed.
- 23:37 run/train.sh LIVE. Gen-0 selfplay: ~1.4k pos/s total on 100 procs (~2M pos/gen expected, ~25 min).

## Day 0.1 — wake 2 (2026-11-29 02:53 UTC)

Health: pipeline alive, gen 16 in selfplay. 15 gens done, every gen promoted. Gate scores vs previous best:
g8 .79, g9 .67, g10 .63, g11 .67, g12 .61, g13 .61, g14 .61, g15 .57 (+52 Elo, CI 29-76). Gains shrinking but still
solid. ~12.5 min/gen (selfplay ~700 s, 10k games ~800k pos, 1150 pos/s total; train 30 s; gate 60 s). GPU idle >95% of the time.
11.5M positions total. Disk fine (checkpoints 36 MB).
- Copied best_gen0015.bin -> artifacts/best/net.bin; first harness measurement requested (200 games, 100 ms, guess 1400).
  Caveat: measured under full self-play load (engine nps ~40k at load 88), so it underestimates the engine.
- engine_dev/ (profiler work from wake 1) was cut off at 23:50, state unknown. Profiler re-launched to finish:
  incremental accumulator + SIMD, learned capture history + quiet history; must pass test.sh + eval cross-check
  and report before/after nps. Plan: swap into engine/ after reviewer, between gens (pipeline rebuilds only if engine/uci missing,
  so a swap = copy binaries + restart_train).
Prediction: incremental eval gives >=3x self-play pos/s -> either more nodes/move (better labels) or more games per gen.

## Day 0.3 — wake 3 (2026-11-29 06:05 UTC)

Health: pipeline alive, gen 30 in selfplay, 23M positions, 300k games. Disk fine. GPU idle as expected.
- First harness Elo: best_gen0015 = **1208 +- 50** (208 games, 100 ms, vs SF 1320/1400 anchors; measured under self-play load).
- Gates since: g16 .58, g17 .55, g18 .55, g19 .56, g20 rej, g21 .55, g22 .54, g23 .55, g24 .53, g25 rej, g26 .53, g27 .57, g28 .514 rej, g29 .509 rej.
  Gains flattening at fixed 5000 nodes / 800k pos per gen. Best = best_gen0027.
- engine_dev/ (profiler, wake 2) has incremental accumulator + capture history, but its test.sh FAILS:
  "mate in 1 got g1f1", "mate in 2 bestmove e1d1" -> search regression, cannot swap. Profiler re-tasked to fix + benchmark.
Plan: once engine_dev passes tests + reviewer, swap and spend the speedup on more nodes/move (5000 -> ~15000) and
more games/gen; that is the obvious lever for the plateau.
- Profiler result: test failures were not search bugs — stop flag moved out of go() made `quit` right after `go depth N`
  abort the search; fixed in uci.cpp (quit only stops infinite/unbounded go). Also accumulator made int32 fixed-point
  (2^24) => exact incremental == refresh (NNUE_VERIFY 0/4.9M mismatches). selfplay 5000 nodes: 11.9 -> 42.4 pos/s/proc (3.5x).
  engine_dev vs engine at equal 5000 nodes, same net: 120-26-54 = +119 Elo (74..169) (capture/quiet history).
  Open: qsearch blowup (Kiwipete d1 = 78k nodes) in both engines -> next profiler task.
- Reviewer running on engine_dev. Plan after accept: copy sources into engine/, build, pipeline_cfg sp_nodes/gate_nodes 5000->10000,
  sp_games_per_proc 100->150, restart.
- Reviewer: reject-as-is, 2 defects: (1) setoption EvalFile kept stale accumulators -> now searcher.clear() after load;
  (2) quit could hang on long limited search -> quit always stops again; test.sh now uses a coproc helper `uciq` that waits
  for bestmove before quit. Rebuilt: ALL TESTS PASSED, `go depth 40`+quit exits in 1.5 s. Low: NNUE_VERIFY counters not thread-safe (debug only).
- 06:20 SWAPPED engine_dev -> engine (old sources in checkpoints/engine_old_wake3/). run/pipeline_cfg.json:
  sp_nodes 10000, gate_nodes 10000, sp_games_per_proc 150, window_gens 12. Restarted; gen 32 selfplay running with new engine.
  best = best_gen0030 (g30 promoted, g31 .51 rejected).
- Harness Elo requested: best_gen0030 + new engine (checkpoints/measure_gen0030.bin; artifacts/best not touched again today). Under load.
- Scout ranking (est.): 1 qsearch blowup fix (recapture-only beyond qply 4) +60-150; 2 aspiration ±25, RFP d<=6 90*d, LMP d<=4 4+d^2,
  TT in qsearch +60-120; 3 replace gate with accept-always + rollback check every 5 gens (800-game 0.53 gate rejects real +10 nets) +20-40;
  4 bigger window / ~2 passes / cosine LR, lambda sweep on idle GPUs; 5 int8/int16 quantized AVX2 inference +40-60; 6 bigger net: defer until 60M+ pos.
- Alerts noted: "GPUs idle 30 min" (by design; GPU only trains 30 s/gen — use idle GPU for lambda/size candidates later);
  "forbidden action (network tools)" from a previous wake — no network tools, ever.
- 06:25 launched engineer S (engine_dev: match --engine1/--engine2/--movetime for binary-vs-binary, qsearch fix, aspiration/RFP/LMP
  one at a time, judged vs frozen engine at equal nodes AND fixed movetime) and engineer G (run/pipeline_next.py: gate_mode accept +
  rollback check every 5 gens 2000 games, <0.48 rolls back). Neither touches live files. If this wake dies, next wake: check
  engine_dev/ and run/pipeline_next.py, review, swap.
- Engineer G done: run/pipeline_next.py (accept mode, check every 5 gens/2000 games, rollback <0.48, best_genXXXX.pt saved,
  --init = current best .pt in accept mode). Tested 7 tiny gens incl. kill mid-check + forced rollback; counts exact.
  Copied gen0030/final.pt -> best_gen0030.pt (needed for rollback at gen 35). Reviewer running on it. NOT yet live.
- Harness measurement best_gen0030+new engine in progress: provisional 1532 after 80 games (vs 1208 at gen15/old engine).
- Reviewer: accept pipeline_next after adding a sanity guard (finite val_loss + 200-game match vs best must score >=0.35,
  else no promotion). New cfg keys sanity_games 200, sanity_min 0.35. Note: best_gen*.bin/.pt never pruned (~1.7 MB/gen, fine for now);
  watch for repeated ROLLBACK lines (could bounce to same old net every 5 gens).
- 06:35 run/pipeline.py replaced by pipeline_next.py (old copy: checkpoints/pipeline_old_wake3.py). restart_train is touched
  automatically once gen 32 selfplay finishes (so its data is kept); gen 32 then trains+promotes in accept mode.
- 06:36 new pipeline live: gen 32 (first full gen with new engine at 10k nodes: 15000 games, 1.26M pos, 725 s = 1730 pos/s,
  i.e. 2x nodes AND 1.5x pos/s vs old) promoted in accept mode (val_loss 0.0459, sanity 0.482). First rollback check at gen 35.

## Day 0.4 — wake 4 (2026-11-29 09:48 UTC)

Health: pipeline alive (accept mode), gen 48 training. ~11 min/gen. Disk 5%. GPU idle except 40 s train/gen (alert again; by design, plan below uses GPU1).
- Harness: best_gen0030 + new engine = **1522 +- 47** (208 games, under self-play load). Prediction (big jump from engine swap) held: +314 vs gen15/old engine.
- Accept-mode rollback checks: gen40 vs gen35 **+125 (110..141)**, gen45 vs gen40 **+89 (74..104)**, 2000 games each @10k nodes.
  Sanity scores 0.45..0.58, no rollbacks. Gains per 5 gens still large -> keep the loop running unchanged.
- Engineer S (wake 3) was cut off: engine_dev/ has match --engine1/--engine2/--movetime + qsearch fix
  (recapture-only beyond qply 4, TT in qsearch) written but NOT judged/tested. RFP/LMP/aspiration not started.
- Requested harness Elo for best_gen0047 (checkpoints/measure_gen0047.bin, current engine).
- Plan this wake: engineer S2 finishes engine_dev search work (tests + equal-node and movetime matches vs frozen engine);
  engineer T runs training-hyperparameter experiments on idle GPU1 (steps, lambda, lr) judged by matches. Nothing goes live without reviewer.
- 09:55 launched engineer S2 (engine_dev, report engine_dev/REPORT_S2.md) and engineer T (exp/hp, cuda:1, report exp/hp/REPORT.md). If cut off, next wake reads those reports.
- 10:15 interim: HP run A (6000 steps vs 2000, same init/data) = **-69 Elo (-90..-48)** at 10k nodes despite lower val_loss.
  Val split is per-position (same games as train) -> val_loss rewards memorisation; don't trust val_loss for HP choice.
  Longer training per gen looks harmful (overfit to ~15M correlated positions). S2: qsearch fix cuts Kiwipete d1 nodes 202k->3.8k, d8 7.6M->1.2M, same PV; match pending.
- C (lambda 0.5 vs 0.75, 2000 steps) = **+94 Elo (+73..+115)** at 10k nodes, 1000 games. Strong candidate for pipeline change.
- 10:13 run/pipeline_cfg.json lambda_later 0.75 -> 0.5 (cfg is re-read each gen, no restart). Pure training-target weight change; rollback check every 5 gens guards it. Expect next check (gen50/55) >= the previous +89..+125 pace.
- HP extras F (lambda 0.25) and G (lambda 0.0) queued by exp/hp/extra_FG.sh (detached), judged vs C net; results in exp/hp/REPORT.md. Next wake: if F/G beat C, lower lambda_later further.
- D (lambda 1.0) = **-103 Elo (-124..-83)** vs base 0.75. Monotone so far: more search-score weight is better.
- Harness: best_gen0047 + current engine = **1952 +- 49** (208 games, 100 ms, anchors 1650..1970, 0 failures, under self-play load).
  +430 over gen30 (1522) in 17 gens; consistent in direction with internal checks (+125, +89 per 5 gens) but larger than
  the sum suggests -> treat as provisional until reviewer looks at it / a repeat measurement.
- S2 step 1 (qsearch limit + qsearch TT): **+82 Elo [62,103] @10k nodes, +63 [32,96] @50 ms** vs live engine. KEEP.
  Step 2a aspiration: neutral (-6 / +2), left out. RFP/LMP pending.
- E (lr 3e-4, 6000 steps) = -3 [-23,+17] vs base: neutral, keep lr 1e-3/2000 steps.
- B (12000 steps) = -78 [-99,-57]. Confirms: more steps per gen overfits; keep 2000.
- Pipeline: gen50 check vs gen45 +48 [34,63] (slowing, lambda 0.75). Gen 51 = first gen with lambda 0.5: sanity **0.675** vs gen50 (val_loss 0.024, not comparable). Prediction held.
- S2 2b RFP (d<=6, 90*d): **+44 [24,64] @10k nodes, +26 [-6,+59] @50 ms** on top of (b). KEEP. LMP pending.
- Ship plan (next step): reviewer on engine_dev stack (b)+RFP(+LMP if it wins) and the 1952 Elo claim, then copy engine_dev -> engine,
  rebuild, restart_train. If this wake is cut off, next wake does exactly that.
- 10:44 F (lambda 0.25) = **+97 [76,118] vs C (0.5)**. lambda_later 0.5 -> 0.25 in cfg. Caution: pure-score targets can drift without result grounding; not going to 0 unless G wins clearly AND a later rollback check holds.
- HP sweep done (exp/hp/REPORT.md): G (lambda 0.0) = +135 [114,157] vs C. Monotone 1.0 < 0.75 < 0.5 < 0.25 < 0.0. Steps>2000 hurt, lr 3e-4 neutral.
  Keeping live at 0.25 for now (drift risk at 0). Launched G vs F direct match -> exp/hp/G_vs_F.log (detached, 12 threads).
  Next wake: if G>F clearly and gen55 check (first 0.25 gens) is healthy, consider 0.1 rather than 0 (keep some result grounding).
- S2 done (engine_dev/REPORT_S2.md): stack = qsearch limit+TT (+82/+63), RFP (+44/+26), LMP (+88 @10k nodes / +35 @50ms); aspiration neutral, left off (#ifdef FEAT_ASP).
  Whole stack vs live binary: +127 [94,162] @50 ms (400 g). Kiwipete d8 nodes 7.6M -> 96k.
- Reviewer: ACCEPT (no TT/mate/check/false-stalemate defects; root labels still full-window; margins are search rules). Own match +149 [103,202] @50 ms.
  On 1952: valid, 0 failures, but at top of anchor range (extrapolation) and +430 exceeds internal sum (~+214/10 gens) -> PROVISIONAL; remeasure later.
- 10:56 SWAPPED engine_dev -> engine (old in checkpoints/engine_old_wake4/), engine/test.sh ALL TESTS PASSED. No pipeline restart needed:
  binaries are invoked per gen; gen 53 selfplay (started 10:47) used old engine, gen 54+ uses new. sp_nodes still 10000 (now searches much deeper per move).
- lambda in live cfg = 0.25 (gens 51-52 trained at 0.5, sanity 0.675, 0.570).
Predictions for next wake: gen55 check vs gen50 >= +100 (lambda+engine); G vs F result in exp/hp/G_vs_F.log.
Next: (1) read G vs F, gen55/60 checks; maybe lambda 0.1. (2) harness Elo on newest best with new engine (expect >2000; ask higher guess).
(3) ideas queue: bigger net now that GPU idle & data ~40M pos (needs nnue.cpp size param + int16 SIMD); sp_nodes tuning; drop exp/hp/data copy (1.1 GB) when done.
- 10:58 harness Elo requested: best_gen0052 + eng3 (new search), guess 2150 (higher anchors to resolve the top-of-range issue).

## Wake 5 (day 0.6, 13:58)
- Health OK: pipeline at gen 67, ~12.5 min/gen (selfplay 650 s CPU-bound, GPU idle), disk 6%.
- Harness: best_gen0052 + eng3 (new search) = **2304 +- 48** (208 g, 100 ms, anchors 2150..2310, 0 failures). Resolves top-of-range issue from 1952; +350 is consistent with search +127..149 plus gens 47->52.
- Rollback checks: gen55 vs 50 +233 (new engine + lambda 0.5), gen60 vs 55 +68, gen65 vs 60 +36 [22,50]. Slowing -> 256-hidden net likely capacity-limited.
- G (lambda 0) vs F (0.25) = +55 [35,76]. 14:00 lambda_later 0.25 -> 0.1 in cfg (keep a little result grounding). Gen 68+ uses it. Watch gen70 check.
- Next: bigger-net experiment (engine already reads H from net file). Engineer on GPU1 -> exp/big/REPORT.md.
- 14:02 launched engineer (exp/big, cuda:1, <=12 threads): fresh H=256 vs H=512 (maybe 1024) on current window, judged at equal movetime. Report exp/big/REPORT.md. Next wake: read it; if big wins, plan migration (fresh big net on window, then continue gens with --hidden 512).
- Predictions: gen70 check vs gen65 >= +30 (lambda 0.1). If < 0 -> revert lambda to 0.25.

## Wake 6 (day 0.7, 17:10)
- Health OK: pipeline gen 83, GPU idle between short train steps, disk ~2%.
- Checks: gen70 vs 65 +45 (lambda 0.1 prediction >= +30 held), gen75 vs 70 +26, gen80 vs 75 +16 [2,29]. Plateauing at H=256 -> capacity.
- exp/big: engineer finished training (all from scratch, 19.1M pos window gen55-67, lambda 0.1) but died before matches. val_loss:
  H256 10k 0.00591 / 30k 0.00546; H512 10k 0.00550 / 30k 0.00511; H1024 30k 0.00469. NPS 1 core: H256 189k, H512 120k, H1024 71k.
- 17:10 launched exp/big/matches.sh (detached, 12 thr, 50 ms, 400 g each) -> exp/big/match.log: 512v256, 1024v256 (30k), each vs live best_gen0082, 512v256 (10k).
- RESULT equal time 50 ms: H512 vs H256 (both 30k steps scratch) **-70 [-102,-40]**; H1024 vs H256 **-192 [-227,-160]**.
  Better val_loss does not pay for the slower eval. Prediction (big wins) FAILED. Decision: stay H=256; no migration.
  Capacity, if wanted, must come without per-node cost (king-bucketed inputs) or from faster eval. Scout asked to rank levers.
- 256s30k (fresh, 30k steps) vs live best_gen0082 @50 ms: -33 [-65,-2]. Incremental pipeline net is better than a from-scratch retrain on the window; no reset.
- Scout ranking: (1) integer eval (int16 acc, int8 L1) ~1.6-2.2x nps, +40-70; (2) king buckets (HalfKA, 4-8 mirrored) after (1); (3) search package (cont-hist, hist-LMR, IIR, SE). Free: lambda 0.05.
- 17:25 lambda_later 0.1 -> 0.05 (cfg, gen 84+). Prediction: gen85/90 check >= +15; if < 0 revert to 0.1.
- 17:26 Engineers launched in parallel (background, <=12 threads each):
  exp/int8/engine (quantize-on-load, no net format change) -> exp/int8/REPORT.md;
  exp/s3/engine (search.cpp only, one change at a time) -> exp/s3/REPORT.md. engine_dev removed (was already shipped).
  If cut off: next wake reads both REPORTs; integrate int8 first (nnue.cpp), then s3 (search.cpp), reviewer before swap into engine/.
- 17:27 harness requested: best_gen0082 + live engine, guess 2400.
- Harness: best_gen0082 + live engine = **2434 +- 47** (208 g, 100 ms, anchors 2330..2450, 0 failures). +130 over gen52 (2304) in 30 gens; consistent with sum of 5-gen checks (+68+36+45+26+16=+191, minus self-play inflation).
- int8 engineer step 1 profile: eval ~65% of search time (forward 45%, accumulator 20%); baseline 188k nps. Work continues.
- 17:36 artifacts/best/net.bin <- best_gen0082 (harness-measured 2434). Next update not before day 1.6.
- 17:48 gen85 check vs gen80 +19 (first gens at lambda 0.05/0.1). Prediction >= +15 held. Keep 0.05.
- int8 interim: int16 acc + int16 L1 (adaptive QA, 1.45 cp mean / 16 max err, incremental exact) = **1.18x nps**; int8 L1 1.39x but 11.5 cp mean err (net not quantization-aware) -> not default. Gain is cache traffic; CReLU sparsity already exploited so SIMD step count barely drops. Strength match pending.
  Side finding: each `uci` spends ~0.68 s CPU in init_tables() at startup (harmless for selfplay; note for tools).
- s3 interim (400 g @50 ms each, vs prev keeper): (a) hist-LMR kept?; (b) -9.6 [-40,21]; (c) IIR +9.6 then +36.6 [6,68] on reseed; (d) SE -3.5; (e) counter-move -20. So only IIR looks real. Awaiting final REPORT.
- If cut off: next wake integrates exp/int8 (int16 default) + s3 keepers after a stack match vs engine/uci and reviewer; then consider quantization-aware training to enable int8 L1 (1.39x), then king buckets.
- FINAL int8 (exp/int8/REPORT.md): int16 acc + int16 L1 default: 1.18x nps; vs old same net **+32 [2,63] @50 ms**, -7 [-37,23] @10k nodes (no accuracy loss). int8 L1 (off) 1.39x needs quantization-aware training.
- FINAL s3 (exp/s3/REPORT.md): kept hist-LMR (+39 [9,70]) and IIR (+23 [1,45]); dropped cont-hist, SE, counter-move. Stack vs live only +11 [-10,33] / 800 g.
- 18:2x exp/combo/engine = int8 engine + s3 search.cpp/h; builds, test.sh ALL PASSED. Detached stack match exp/combo/run.sh -> exp/combo/results.log
  (2x400 @50 ms + 400 @10k nodes vs live engine/uci, same net). Reviewer launched on the combo diff.
  Ship rule: swap exp/combo/engine -> engine/ (old to checkpoints/engine_old_wake6/) iff reviewer ACCEPT and 800 g @50 ms lower bound > 0.
  Prediction: combo vs live @50 ms ~ +35..+50.
- Combo vs live @50 ms: +28.7 [-2,60] (seed 301), +49.8 [19,81] (seed 302) -> pooled ~+39 over 800 g, LB > 0. Prediction (+35..50) held. 10k-node run still going (exp/combo/results.log).
- Reviewer: ACCEPT (int16 bound worst-case safe; tested H 36/520/1024 + scalar path; LMR clamped; IIR fine). Notes: nets need H%4==0; ifdef-off conthist (2.36 MB) still lives in Searcher (stack) -> move to heap later. Reviewer's claim that s3 matches ran at 5000 nodes is a misreading: match prints "nodes":5000 default even in --movetime mode.
- 18:20 SWAPPED exp/combo/engine -> engine/ (old in checkpoints/engine_old_wake6/). test.sh ALL PASSED; uci startpos 500 ms -> e2e4 d11 244k nps (old d9 217k). Odd: one 200 ms run gave b1a3 - check short-movetime behaviour next wake (startup init_tables 0.7 s?).
  Pipeline picks it up next gen (binaries invoked per gen; no restart).
Next wake: (1) gen90/95 checks (expect search+eval to raise selfplay quality); (2) harness on newest best with new engine (guess ~2480); (3) next lever: quantization-aware training so int8 L1 (1.39x vs 1.18x) works, or king buckets (needs trainer+export+engine). Engineer for one of them; scout ranked king buckets after int eval.
- 18:22 harness requested: best_gen0082 + eng4 (new engine), guess 2470. Isolates engine gain vs 2434 (eng3). Prediction 2450-2500.
