// Correctness tests: perft suite + rules. Exit code 0 on success.
#include "board.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int fails = 0, passes = 0;
#define CHECK(cond, msg) do { if (cond) passes++; else { fails++; printf("FAIL: %s\n", msg); } } while (0)

static void play(Board& b, const char* moves) {
  char buf[1024]; strncpy(buf, moves, sizeof buf - 1); buf[sizeof buf - 1] = 0;
  for (char* t = strtok(buf, " "); t; t = strtok(nullptr, " ")) {
    Move m = parse_move(b, t);
    if (!m) { printf("illegal test move %s\n", t); fails++; return; }
    b.make(m);
  }
}
static bool has_move(Board& b, const char* s) { return parse_move(b, s) != 0; }

// verifies incremental hash/board equals recomputation and unmake restores the position
static uint64_t perft_check(Board& b, int depth, bool& ok) {
  if (b.key != b.compute_key()) ok = false;
  if (depth == 0) return 1;
  Move list[MAX_MOVES]; int n = gen_moves(b, list);
  uint64_t t = 0;
  std::string f = b.fen();
  for (int i = 0; i < n; i++) { b.make(list[i]); t += perft_check(b, depth - 1, ok); b.unmake(list[i]); }
  if (b.fen() != f || b.key != b.compute_key()) ok = false;
  return t;
}

int main(int argc, char** argv) {
  init_tables();
  bool quick = argc > 1 && !strcmp(argv[1], "--quick");
  struct P { const char* name; const char* fen; std::vector<uint64_t> counts; };
  std::vector<P> suite = {
    {"startpos", START_FEN, {20, 400, 8902, 197281, 4865609, 119060324}},
    {"kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {48, 2039, 97862, 4085603, 193690690}},
    {"pos3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", {14, 191, 2812, 43238, 674624, 11030083}},
    {"pos4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", {6, 264, 9467, 422333, 15833292}},
    {"pos4m", "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", {6, 264, 9467, 422333, 15833292}},
    {"pos5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", {44, 1486, 62379, 2103487, 89941194}},
    {"pos6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", {46, 2079, 89890, 3894594, 164075551}},
  };
  uint64_t total = 0; double secs = 0;
  for (auto& p : suite) {
    Board b; CHECK(b.set_fen(p.fen), p.name);
    int maxd = quick ? 4 : (int)p.counts.size();
    for (int d = 1; d <= maxd; d++) {
      auto t0 = std::chrono::steady_clock::now();
      uint64_t n = perft(b, d);
      secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      total += n;
      char msg[256]; snprintf(msg, sizeof msg, "perft %s d%d got %llu want %llu", p.name, d, (unsigned long long)n, (unsigned long long)p.counts[d - 1]);
      CHECK(n == p.counts[d - 1], msg);
    }
    bool ok = true;
    perft_check(b, 3, ok);
    CHECK(ok, (std::string("hash/unmake consistency ") + p.name).c_str());
    printf("perft %-9s ok to depth %d\n", p.name, maxd);
  }
  printf("perft total %llu nodes in %.2fs = %.1f Mnps (legal-gen, bulk count at leaves)\n",
         (unsigned long long)total, secs, total / secs / 1e6);

  // ---- rules ----
  { Board b; play(b, "g1f3 g8f6 f3g1 f6g8");
    CHECK(game_state(b) == 0, "twofold is not a draw");
    play(b, "g1f3 g8f6 f3g1");
    CHECK(game_state(b) == 0, "no threefold yet");
    play(b, "f6g8");
    CHECK(game_state(b) == 3, "threefold repetition detected"); }
  { Board b; play(b, "e2e4 e7e5 g1f3 g8f6 f3g1 f6g8");
    CHECK(game_state(b) == 0, "second occurrence is not a draw");
    play(b, "g1f3 g8f6 f3g1 f6g8");
    CHECK(game_state(b) == 3, "threefold after pawn moves"); }
  { Board b; b.set_fen("8/8/8/8/8/2k5/8/K6R w - - 99 80");
    CHECK(game_state(b) == 0, "99 halfmoves not draw");
    play(b, "h1h2"); CHECK(game_state(b) == 4, "50-move rule at 100 halfmoves");
    Board c; c.set_fen("8/8/8/8/8/2k5/8/K6R w - - 99 80"); play(c, "a1b1");  // still 100
    CHECK(c.halfmove == 100, "halfmove counter increments");
    Board d; d.set_fen("8/8/8/8/8/2k5/P7/K6R w - - 99 80"); play(d, "a2a3");
    CHECK(d.halfmove == 0 && game_state(d) == 0, "pawn move resets halfmove"); }
  { Board b;
    b.set_fen("7k/8/8/8/8/8/8/K7 w - - 0 1"); CHECK(b.insufficient(), "KvK insufficient");
    b.set_fen("7k/8/8/8/8/8/8/KN6 w - - 0 1"); CHECK(b.insufficient(), "KNvK insufficient");
    b.set_fen("7k/8/8/8/8/8/8/KB6 w - - 0 1"); CHECK(b.insufficient(), "KBvK insufficient");
    b.set_fen("7k/6b1/8/8/8/8/8/KB6 w - - 0 1"); CHECK(!b.insufficient(), "KB v KB opposite colour (b1,g7) not insufficient");
    b.set_fen("7k/5b2/8/8/8/8/8/KB6 w - - 0 1"); CHECK(b.insufficient(), "KB v KB same colour (b1,f7) insufficient");
    b.set_fen("7k/8/8/8/8/8/8/KR6 w - - 0 1"); CHECK(!b.insufficient(), "KR v K sufficient");
    b.set_fen("7k/8/8/8/8/8/P7/K7 w - - 0 1"); CHECK(!b.insufficient(), "KP v K sufficient");
    b.set_fen("7k/8/8/8/8/8/8/KNN5 w - - 0 1"); CHECK(!b.insufficient(), "KNN v K not dead");
    b.set_fen("7k/8/8/8/8/8/8/KN6 w - - 0 1"); CHECK(game_state(b) == 5, "game_state insufficient"); }
  { Board b; b.set_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    CHECK(game_state(b) == 2, "stalemate");
    b.set_fen(START_FEN); play(b, "f2f3 e7e5 g2g4 d8h4");
    CHECK(game_state(b) == 1, "fool's mate checkmate");
    b.set_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"); play(b, "a1a8");
    CHECK(game_state(b) == 1, "back rank mate");
    b.set_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 1"); play(b, "a1a8");
    CHECK(game_state(b) == 1, "checkmate takes precedence over 50-move"); }
  { Board b; b.set_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    play(b, "a1a8"); CHECK(b.castle == (1 | 4), "rook captures rook: both queenside rights lost");
    b.set_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"); play(b, "e1e2");
    CHECK(b.castle == (4 | 8), "king move clears both white rights");
    b.set_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"); play(b, "h1h2");
    CHECK(b.castle == (2 | 4 | 8), "h1 rook move clears K");
    play(b, "a8a7"); CHECK(b.castle == (2 | 4), "a8 rook move clears q");
    play(b, "h2h1"); CHECK(b.castle == (2 | 4), "rook returning does not restore rights");
    b.set_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    CHECK(has_move(b, "e1g1") && has_move(b, "e1c1"), "castling available");
    play(b, "e1g1"); CHECK(b.sq[5] == 4 && b.sq[6] == 6 && b.sq[7] == 0, "castling moves rook");
    b.set_fen("r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1");
    CHECK(!has_move(b, "e1g1") && has_move(b, "e1c1"), "cannot castle through attacked f1? (f2 rook attacks f1)");
    b.set_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"); b.set_fen("r3k2r/8/8/8/8/8/8/R3K1r1 w Qkq - 0 1");
    CHECK(!has_move(b, "e1c1"), "cannot castle out of check");
    b.set_fen("r3k2r/8/8/8/8/8/8/RN2K2R w KQkq - 0 1");
    CHECK(!has_move(b, "e1c1"), "cannot castle with piece between");
    b.set_fen("r3k2r/8/8/8/8/8/8/1R2K2R b Kkq - 0 1");
    CHECK(has_move(b, "e8c8"), "b-file attacked does not stop queenside castling"); }
  { Board b;
    b.set_fen("7k/8/8/KPp4r/8/8/8/8 w - c6 0 1");
    CHECK(!has_move(b, "b5c6"), "ep illegal when it exposes king on rank (pinned ep)");
    b.set_fen("7k/8/8/1Pp5/8/8/8/K7 w - c6 0 1");
    CHECK(has_move(b, "b5c6"), "ep legal");
    play(b, "b5c6"); CHECK(b.sq[34] == 0 && b.sq[42] == 1, "ep removes captured pawn");
    b.set_fen("7k/8/8/1Pp5/8/8/8/K7 w - - 0 1");
    CHECK(!has_move(b, "b5c6"), "no ep without ep square");
    b.set_fen("8/8/3k4/1Pp5/8/8/8/K7 w - c6 0 1");
    CHECK(has_move(b, "b5c6"), "ep capturing a checking pawn? (k not in check) legal");
    b.set_fen("8/8/8/2k5/3Pp3/8/8/K7 b - d3 0 1");
    CHECK(has_move(b, "e4d3"), "ep captures the pawn giving check");
    b.set_fen("7k/8/8/8/1b6/8/3Pp3/4K3 w - - 0 1");
    // d2 pawn pinned by b4 bishop: double push illegal
    CHECK(!has_move(b, "d2d4"), "pinned pawn cannot push");
    b.set_fen("4k3/8/8/8/3pP3/8/8/4K2B b - e3 0 1");  // not pinned: bishop on h1 diag a8-h1, d4 pawn ok
    CHECK(has_move(b, "d4e3"), "ep legal 2");
    b.set_fen("8/8/8/8/k2pP2Q/8/8/4K3 b - e3 0 1");
    CHECK(!has_move(b, "d4e3"), "ep illegal: both pawns leave rank, queen pins");
    b.set_fen("8/8/8/1b6/3pP3/8/8/5K2 b - e3 0 1");
    Board c; c.set_fen(START_FEN); play(c, "e2e4");
    CHECK(c.ep == -1, "ep square not set when no pawn can capture");
    c.set_fen(START_FEN); play(c, "e2e4 a7a6 e4e5 d7d5");
    CHECK(c.ep == 43 && has_move(c, "e5d6"), "ep square set when capturable");
    play(c, "a2a3"); CHECK(!has_move(c, "e5d6") && c.ep == -1, "ep expires"); }
  { Board b; b.set_fen("8/P6k/8/8/8/8/8/K7 w - - 0 1");
    Move l[MAX_MOVES]; int n = gen_moves(b, l, true);
    CHECK(n == 4, "4 promotions in tactical gen");
    play(b, "a7a8n"); CHECK(b.sq[56] == 2, "underpromotion to knight"); }
  { Board b; b.set_fen(START_FEN); CHECK(b.fen() == START_FEN, "fen roundtrip");
    const char* f = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    b.set_fen(f); CHECK(b.fen() == f, "fen roundtrip kiwipete"); }
  printf("rules+perft checks: %d passed, %d failed\n", passes, fails);
  return fails ? 1 : 0;
}
