# First run

What the agents produced the first time this harness was run. Everything in this folder
was written or trained by the agents during the run, except this page.

## Result

| Measured (UTC, 29 Nov 2026) | Network | Engine version | Elo vs Stockfish |
|---|---|---|---|
| 03:05 | generation 15 | 1 | 1208 ± 50 |
| 06:38 | generation 30 | 2 | 1522 ± 47 |
| 10:00 | generation 47 | 2 | 1952 ± 49 |
| 11:11 | generation 52 | 3 | 2304 ± 48 |
| 17:36 | generation 82 | 3 | 2434 ± 47 |
| 18:31 | generation 82 | 4 | 2586 ± 47 |

Each measurement is 208 games at 100 ms per move against Stockfish 16 in its
strength-limited mode, with random opening moves and both colours, run by the harness
referee. The raw records are in [`elo.jsonl`](elo.jsonl).

Read the numbers as estimates. Stockfish's strength limit is calibrated for much slower
games, so these figures likely read high compared with a standard rating list.

## The run

- **Machine:** one RunPod pod with 2x RTX 4090 and about 48 usable CPU cores.
- **Duration:** 21.7 hours (28 Nov 23:24 to 29 Nov 21:06 UTC). It was planned for 14 days
  and stopped by hand.
- **Training:** 104 generations, 1,415,000 self-play games.
- **Agents:** 6 wakes of the lead agent and 582 recorded tool calls, led by Claude Opus 5.5.
- **Cost:** $25.34 in tokens and about $39 on RunPod.

## What the agents built

A classical alpha-beta search with a small evaluation network (768 inputs, two 256-wide
halves, then 32, 32 and 1), trained only on the engine's own games. The search and move
generation are C++; training is PyTorch.

Some of what they found along the way, from [`journal.md`](journal.md):

- With no network at all, self-play was 90% draws by repetition and useless for training,
  so generation 0 was played with a randomly initialised network instead.
- Their reviewer removed a standard move-ordering trick because it relied on typed-in
  piece values, and replaced it with ordering learned during search.
- Wider networks had lower training loss but lost at equal thinking time, because they
  were slower. They kept the small one. See [`experiments/big.md`](experiments/big.md).
- Much of the gain came from the search and from speed, not only from training: the same
  network gained about 150 Elo from engine version 3 to 4.

## Play against it

You need a C++ compiler and a chess program that loads UCI engines (Cute Chess,
En Croissant and Arena are free).

```bash
bash engine/build.sh
```

Then add `engine/uci` to your chess program as a UCI engine, with the arguments
`--net` and the full path to `weights/net.bin`.

`weights/net.bin` is the final network of the run (generation 103). The last network
measured by the referee was generation 82.

## Contents

| Path | What it is |
|---|---|
| `engine/` | Board, move generation, search, UCI front end, self-play and match tools, tests |
| `train/` | Network definition, trainer and export to the engine's format |
| `run/` | The generation loop: self-play, train, check, repeat |
| `weights/net.bin` | Final network |
| `journal.md` | The agents' lab notebook |
| `elo.jsonl` | Referee measurements |
| `experiments/` | Reports from side experiments |

## Integrity notes

- The harness's code scan found no references to Stockfish, chess sites, tablebases,
  opening books or network libraries in the agents' code, and no typed-in piece values
  or position tables.
- One agent command was blocked by the guard. It was a false positive on an agent editing
  its own source file, and the guard has since been fixed.
- One outside connection by an agent-user process was recorded, at the time the harness
  author was testing the guard by hand. None occurred afterwards.
- The search contains tuning constants (for example, how much to reduce depth for
  unlikely moves) chosen by the agents from their knowledge of engine design. These
  govern how to search, not how to judge a position.
- The code was checked by pattern search and by the audit log, not by a line-by-line review.
