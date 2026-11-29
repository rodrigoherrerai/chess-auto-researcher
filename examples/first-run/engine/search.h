#pragma once
#include "board.h"
#include "nnue_internal.h"
#include <atomic>
#include <chrono>
#include <vector>

const int MAX_PLY = 128;
const int INF = 32001, MATE = 32000, MATE_BOUND = MATE - 2 * MAX_PLY;

struct Limits {
  int depth = 0;          // 0 = unlimited
  uint64_t nodes = 0;     // 0 = unlimited
  int64_t movetime = 0;   // ms
  int64_t wtime = -1, btime = -1, winc = 0, binc = 0;
  int movestogo = 0;
  bool infinite = false;
};
struct SearchResult { Move best = 0; int score = 0; int depth = 0; uint64_t nodes = 0; };

struct TTEntry { U64 key; int16_t score, eval; Move move; uint8_t depth, flag; };

class Searcher {
 public:
  explicit Searcher(size_t mb = 16);
  void resize(size_t mb);
  void clear();  // TT + history + killers
  // verbose: print UCI info lines. temp_cp>0 with rng: pick uniformly among root moves within temp_cp of best.
  SearchResult go(Board& b, const Limits& lim, bool verbose, int temp_cp = 0, uint64_t* rng = nullptr);
  std::atomic<bool> stop{false};
  uint64_t nodes = 0;

 private:
  std::vector<TTEntry> tt;
  size_t ttmask = 0;
  Board* b = nullptr;
  Move killers[MAX_PLY + 2][2];
  int hist[2][64][64];      // butterfly quiet history [stm][from][to]
  int capthist[12][64][7];  // capture history [moving piece][to][captured type, 6 = none]
  int& capthist_ref(Move m);
  // search stack: piece*64+to of the move made at each ply (-1 = none/null), for continuation
  // history and counter-moves; excluded move for singular-extension verification searches.
  int ssIdx[MAX_PLY + 4];
  Move excluded[MAX_PLY + 4];
  int rootDepth = 0;
  int conthist[768][768];   // [prev piece*64+to][cur piece*64+to]
  Move counter[768];        // counter-move by previous piece*64+to
  int quiet_score(Move m, int ply);
  Move pv[MAX_PLY + 2][MAX_PLY + 2];
  int pvlen[MAX_PLY + 2];
  uint64_t node_limit = 0;
  int64_t hard_ms = 0;
  std::chrono::steady_clock::time_point t0;
  bool check_time = false;

  int search(int alpha, int beta, int depth, int ply, bool null_ok);
  int qsearch(int alpha, int beta, int ply, int qply, int lastTo);
  int evaluate(int ply);
  // Lazy incremental NNUE: one accumulator per ply plus the board it was built for. A new
  // accumulator is derived from the closest stored one by board diff (any move kind), with a
  // full refresh when the diff is large or after many chained updates (bounds float drift).
  struct AccEntry { NNUEAccumulator acc; uint8_t sq[64]; int age; bool valid; };
  std::vector<AccEntry> accs;
  void reset_accs();
  bool out_of_time();
  void order(Move* list, int* scores, int n, Move ttm, int ply);
  int64_t elapsed() const;
};
