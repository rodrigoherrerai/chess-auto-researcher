// Self-play data generator. Writes 72-byte records (see README in header of this file / task spec):
// uint8 board[64], uint8 stm, uint8 result_stm (0 loss,1 draw,2 win), int16 score_stm, uint16 ply, uint8 pad[2]
#include "board.h"
#include "nnue.h"
#include "search.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#pragma pack(push, 1)
struct Rec { uint8_t board[64]; uint8_t stm; uint8_t result; int16_t score; uint16_t ply; uint8_t pad[2]; };
#pragma pack(pop)
static_assert(sizeof(Rec) == 72, "record size");

static uint64_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

struct Opts {
  int games = 1, depth = 0, random_plies = 8, temp_cp = 0, threads = 1, max_plies = 400, hash = 16;
  uint64_t nodes = 0, seed = 1;
  bool filter = true, adjudicate = false;
  std::string out = "selfplay.bin";
};

struct GameOut { std::vector<Rec> recs; int winner; int plies; };  // winner: 0 white, 1 black, 2 draw

// Plays a random opening of k plies; returns false if the game ended in the opening.
static bool random_opening(Board& b, int k, uint64_t& rng) {
  b.set_fen(START_FEN);
  for (int i = 0; i < k; i++) {
    Move l[MAX_MOVES]; int n = gen_moves(b, l);
    if (n == 0) return false;
    b.make(l[splitmix(rng) % n]);
  }
  return game_state(b) == 0;
}

static GameOut play_game(Searcher& S, const Opts& o, uint64_t game_idx) {
  uint64_t rng = o.seed * 0x2545F4914F6CDD1DULL + game_idx * 0x9E3779B97F4A7C15ULL + 12345;
  splitmix(rng);
  Board b;
  while (!random_opening(b, o.random_plies, rng)) {}
  S.clear();
  GameOut g; g.winner = 2;
  Limits lim; lim.nodes = o.nodes; lim.depth = o.depth;
  if (!lim.nodes && !lim.depth) lim.depth = 6;
  int ply = o.random_plies, adj = 0, adjSign = 0;
  while (true) {
    int st = game_state(b);
    if (st == 1) { g.winner = b.stm ^ 1; break; }
    if (st) break;
    if (ply >= o.max_plies) break;
    S.stop = false;
    SearchResult r = S.go(b, lim, false, o.temp_cp, &rng);
    if (!r.best) break;  // cannot happen (game_state checked)
    int score = std::max(-32000, std::min(32000, r.score));
    bool inCheck = b.in_check();
    if (!inCheck && !(o.filter && b.tactical(r.best))) {
      Rec rec; memcpy(rec.board, b.sq, 64); rec.stm = (uint8_t)b.stm; rec.result = 1;
      rec.score = (int16_t)score; rec.ply = (uint16_t)ply; rec.pad[0] = rec.pad[1] = 0;
      g.recs.push_back(rec);
    }
    if (o.adjudicate) {
      int ws = b.stm == WHITE ? score : -score;
      int sign = ws > 1500 ? 1 : ws < -1500 ? -1 : 0;
      if (sign && sign == adjSign) adj++; else { adj = sign ? 1 : 0; adjSign = sign; }
      if (adj >= 6) { g.winner = sign > 0 ? WHITE : BLACK; break; }
    }
    b.make(r.best);
    ply++;
  }
  g.plies = ply;
  for (auto& rec : g.recs) rec.result = g.winner == 2 ? 1 : (rec.stm == g.winner ? 2 : 0);
  return g;
}

int main(int argc, char** argv) {
  init_tables();
  Opts o;
  std::string net;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return argv[++i]; };
    if (a == "--net") net = nx();
    else if (a == "--games") o.games = std::stoi(nx());
    else if (a == "--nodes") o.nodes = std::stoull(nx());
    else if (a == "--depth") o.depth = std::stoi(nx());
    else if (a == "--random-plies") o.random_plies = std::stoi(nx());
    else if (a == "--seed") o.seed = std::stoull(nx());
    else if (a == "--out") o.out = nx();
    else if (a == "--temp-cp") o.temp_cp = std::stoi(nx());
    else if (a == "--threads") o.threads = std::max(1, std::stoi(nx()));
    else if (a == "--hash") o.hash = std::stoi(nx());
    else if (a == "--max-plies") o.max_plies = std::stoi(nx());
    else if (a == "--filter-tactical") o.filter = true;
    else if (a == "--no-filter-tactical") o.filter = false;
    else if (a == "--adjudicate") o.adjudicate = true;
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  if (!net.empty() && net != "none" && !nnue_load(net.c_str())) { fprintf(stderr, "failed to load net %s\n", net.c_str()); return 1; }
  FILE* f = fopen(o.out.c_str(), "wb");
  if (!f) { perror("open out"); return 1; }
  auto t0 = std::chrono::steady_clock::now();
  std::mutex mu;
  std::map<int, GameOut> pending;
  int next_write = 0;
  long long positions = 0, plies = 0; int w = 0, d = 0, l = 0;
  std::atomic<int> next_game{0};
  auto worker = [&] {
    Searcher S(o.hash);
    while (true) {
      int gi = next_game++;
      if (gi >= o.games) break;
      GameOut g = play_game(S, o, (uint64_t)gi);
      std::lock_guard<std::mutex> lk(mu);
      pending[gi] = std::move(g);
      while (pending.count(next_write)) {  // write in game order => deterministic file
        GameOut& x = pending[next_write];
        if (!x.recs.empty()) fwrite(x.recs.data(), sizeof(Rec), x.recs.size(), f);
        positions += x.recs.size(); plies += x.plies;
        (x.winner == 0 ? w : x.winner == 1 ? l : d)++;
        pending.erase(next_write++);
      }
    }
  };
  std::vector<std::thread> ts;
  for (int t = 0; t < o.threads; t++) ts.emplace_back(worker);
  for (auto& t : ts) t.join();
  fclose(f);
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "selfplay games %d positions %lld W/D/L(white) %d/%d/%d avg_plies %.1f positions/s %.1f time %.1fs threads %d\n",
          o.games, positions, w, d, l, o.games ? (double)plies / o.games : 0.0, positions / std::max(s, 1e-9), s, o.threads);
  return 0;
}
