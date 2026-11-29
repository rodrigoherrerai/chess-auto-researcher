// UCI front end. Usage: uci [--net PATH] [--hash MB]
#include "board.h"
#include "nnue.h"
#include "search.h"
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

static Searcher* S;
static std::thread worker;
static bool searching = false;
static bool search_infinite = false;  // current search has no own limit (go infinite / bare go)

static void wait_search() {
  if (worker.joinable()) worker.join();
  searching = false;
}
static void stop_search() {
  if (S) S->stop = true;
  wait_search();
}

static void set_position(Board& b, std::istringstream& is) {
  std::string tok, fen;
  is >> tok;
  if (tok == "startpos") { b.set_fen(START_FEN); is >> tok; }
  else if (tok == "fen") {
    while (is >> tok && tok != "moves") fen += tok + " ";
    if (!b.set_fen(fen)) { printf("info string bad fen\n"); b.set_fen(START_FEN); }
  }
  if (tok == "moves") {
    while (is >> tok) {
      Move m = parse_move(b, tok);
      if (!m) { printf("info string illegal move %s\n", tok.c_str()); break; }
      b.make(m);
    }
  }
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  init_tables();
  size_t hash = 64;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--net") && i + 1 < argc) {
      const char* p = argv[++i];
      if (!nnue_load(p)) { fprintf(stderr, "error: could not load net %s\n", p); return 2; }
    } else if (!strcmp(argv[i], "--hash") && i + 1 < argc) hash = std::stoul(argv[++i]);
  }
  Searcher searcher(hash);
  S = &searcher;
  Board board;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream is(line);
    std::string cmd;
    is >> cmd;
    if (cmd == "uci") {
      printf("id name chess-zero\nid author chess-zero team\n");
      printf("option name Hash type spin default 64 min 1 max 65536\n");
      printf("option name EvalFile type string default <empty>\n");
      printf("uciok\n");
    } else if (cmd == "isready") {
      printf("readyok\n");
    } else if (cmd == "ucinewgame") {
      stop_search(); searcher.clear();
    } else if (cmd == "setoption") {
      stop_search();
      std::string tok, name, value; bool inval = false;
      while (is >> tok) {
        if (tok == "name") { inval = false; continue; }
        if (tok == "value") { inval = true; continue; }
        if (inval) value += (value.empty() ? "" : " ") + tok; else name += (name.empty() ? "" : " ") + tok;
      }
      if (name == "Hash") searcher.resize(std::max(1, std::stoi(value)));
      else if (name == "EvalFile") {
        if (value != "<empty>" && !value.empty() && !nnue_load(value.c_str()))
          printf("info string failed to load %s\n", value.c_str());
        else searcher.clear();  // drop accumulators/TT built with the previous net
      }
    } else if (cmd == "position") {
      stop_search();
      set_position(board, is);
    } else if (cmd == "go") {
      stop_search();
      Limits lim; std::string tok;
      bool any = false;
      while (is >> tok) {
        long long v = 0;
        if (tok == "infinite") { lim.infinite = true; any = true; continue; }
        if (tok == "ponder") continue;
        if (!(is >> v)) break;
        any = true;
        if (tok == "depth") lim.depth = (int)v;
        else if (tok == "nodes") lim.nodes = (uint64_t)v;
        else if (tok == "movetime") lim.movetime = v;
        else if (tok == "wtime") lim.wtime = v;
        else if (tok == "btime") lim.btime = v;
        else if (tok == "winc") lim.winc = v;
        else if (tok == "binc") lim.binc = v;
        else if (tok == "movestogo") lim.movestogo = (int)v;
      }
      if (!any) lim.infinite = true;
      searching = true;
      search_infinite = lim.infinite;
      searcher.stop = false;
      worker = std::thread([lim, &searcher, &board] {
        Board copy = board;
        SearchResult r = searcher.go(copy, lim, true);
        printf("bestmove %s\n", move_str(r.best).c_str());
        fflush(stdout);
      });
    } else if (cmd == "stop") {
      stop_search();
    } else if (cmd == "quit") {
      stop_search();
      break;
    } else if (cmd == "perft") {
      stop_search();
      int d = 1; is >> d;
      auto t0 = std::chrono::steady_clock::now();
      uint64_t n = perft(board, d);
      double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      printf("nodes %llu time %.3f nps %.0f\n", (unsigned long long)n, s, n / std::max(s, 1e-9));
    } else if (cmd == "d") {
      printf("%s\nkey %016llx\n", board.fen().c_str(), (unsigned long long)board.key);
    }
  }
  wait_search();
  return 0;
}
