// perft DEPTH [FEN]  -- prints node count and speed (make/unmake at every node except bulk-counted leaves)
#include "board.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
int main(int argc, char** argv) {
  init_tables();
  int d = argc > 1 ? atoi(argv[1]) : 5;
  Board b;
  if (argc > 2) { std::string f; for (int i = 2; i < argc; i++) f += std::string(argv[i]) + " "; if (!b.set_fen(f)) { fprintf(stderr, "bad fen\n"); return 1; } }
  auto t0 = std::chrono::steady_clock::now();
  uint64_t n = perft(b, d);
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("perft %d nodes %llu time %.3fs nps %.0f\n", d, (unsigned long long)n, s, n / std::max(s, 1e-9));
  return 0;
}
