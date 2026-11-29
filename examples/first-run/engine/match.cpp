// Match two nets by running two engine/uci child processes per game thread.
// match --net1 A --net2 B [--games N] [--nodes N] [--random-plies K] [--seed S] [--threads T] [--max-plies P]
//       [--engine PATH (both sides)] [--engine1 PATH] [--engine2 PATH] [--movetime MS (overrides --nodes)]
#include "board.h"
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static std::string uci_path, uci_path1, uci_path2;
static int64_t movetime_ms = 0;

static uint64_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

struct Engine {
  pid_t pid = -1; int in = -1, out = -1; std::string buf; std::string net, path; bool dead = false;
  bool start(const std::string& n, const std::string& p) {
    net = n; path = p; dead = false; buf.clear();
    int a[2], b[2];
    if (pipe(a) || pipe(b)) return false;
    pid = fork();
    if (pid == 0) {
      dup2(a[0], 0); dup2(b[1], 1);
      close(a[0]); close(a[1]); close(b[0]); close(b[1]);
      std::vector<const char*> args = {path.c_str(), "--hash", "16"};
      if (net != "none" && !net.empty()) { args.push_back("--net"); args.push_back(net.c_str()); }
      args.push_back(nullptr);
      execv(path.c_str(), (char* const*)args.data());
      _exit(127);
    }
    close(a[0]); close(b[1]);
    in = a[1]; out = b[0];
    send("uci");
    std::string l;
    while (readline(l, 120000)) if (l == "uciok") return true;
    dead = true; return false;
  }
  void send(const std::string& s) {
    std::string x = s + "\n";
    if (write(in, x.data(), x.size()) != (ssize_t)x.size()) dead = true;
  }
  bool readline(std::string& l, int timeout_ms) {
    while (true) {
      size_t p = buf.find('\n');
      if (p != std::string::npos) { l = buf.substr(0, p); buf.erase(0, p + 1); return true; }
      pollfd pf{out, POLLIN, 0};
      if (poll(&pf, 1, timeout_ms) <= 0) { dead = true; return false; }
      char tmp[4096];
      ssize_t r = read(out, tmp, sizeof tmp);
      if (r <= 0) { dead = true; return false; }
      buf.append(tmp, r);
    }
  }
  void stop() {
    if (pid > 0) {
      send("quit"); close(in); close(out);
      int st; for (int i = 0; i < 50 && waitpid(pid, &st, WNOHANG) == 0; i++) usleep(10000);
      kill(pid, SIGKILL); waitpid(pid, &st, 0);
      pid = -1;
    }
  }
  void restart() { stop(); start(net, path); }
};

// returns 1 if white wins, 0 draw, -1 black wins
static int play(Engine* white, Engine* black, const std::vector<Move>& opening, uint64_t nodes, int max_plies) {
  Board b;
  std::string moves;
  for (Move m : opening) { moves += " " + move_str(m); b.make(m); }
  Engine* e[2] = {white, black};
  for (Engine* x : e) {
    if (x->dead) x->restart();
    x->send("ucinewgame"); x->send("isready");
    std::string l; while (x->readline(l, 60000)) if (l == "readyok") break;
  }
  int ply = (int)opening.size();
  while (true) {
    int st = game_state(b);
    if (st == 1) return b.stm == WHITE ? -1 : 1;
    if (st) return 0;
    if (ply >= max_plies) return 0;
    Engine* x = e[b.stm];
    x->send("position startpos" + (moves.empty() ? std::string() : " moves" + moves));
    x->send(movetime_ms > 0 ? "go movetime " + std::to_string(movetime_ms) : "go nodes " + std::to_string(nodes));
    std::string l, bm;
    while (x->readline(l, 300000)) if (l.compare(0, 9, "bestmove ") == 0) { bm = l.substr(9); break; }
    bm = bm.substr(0, bm.find(' '));
    Move m = x->dead ? 0 : parse_move(b, bm);
    if (!m) { fprintf(stderr, "engine %s failed/illegal move '%s' in %s\n", x->net.c_str(), bm.c_str(), b.fen().c_str());
              x->dead = true; return b.stm == WHITE ? -1 : 1; }
    b.make(m); moves += " " + bm; ply++;
  }
}

static double elo(double p) { p = std::min(std::max(p, 1e-4), 1 - 1e-4); return -400.0 * std::log10(1.0 / p - 1.0); }

int main(int argc, char** argv) {
  init_tables();
  std::string net1 = "none", net2 = "none";
  int games = 2, rplies = 8, threads = 1, max_plies = 400; uint64_t nodes = 5000, seed = 1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value %s\n", a.c_str()); exit(2); } return argv[++i]; };
    if (a == "--net1") net1 = nx(); else if (a == "--net2") net2 = nx();
    else if (a == "--games") games = std::stoi(nx()); else if (a == "--nodes") nodes = std::stoull(nx());
    else if (a == "--random-plies") rplies = std::stoi(nx()); else if (a == "--seed") seed = std::stoull(nx());
    else if (a == "--threads") threads = std::max(1, std::stoi(nx()));
    else if (a == "--max-plies") max_plies = std::stoi(nx());
    else if (a == "--engine") uci_path = nx();
    else if (a == "--engine1") uci_path1 = nx(); else if (a == "--engine2") uci_path2 = nx();
    else if (a == "--movetime") movetime_ms = std::stoll(nx());
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  if (uci_path.empty()) {
    char p[PATH_MAX]; ssize_t n = readlink("/proc/self/exe", p, sizeof p - 1);
    p[n > 0 ? n : 0] = 0; std::string s(p);
    uci_path = s.substr(0, s.rfind('/') + 1) + "uci";
  }
  if (uci_path1.empty()) uci_path1 = uci_path;
  if (uci_path2.empty()) uci_path2 = uci_path;
  signal(SIGPIPE, SIG_IGN);
  int pairs = (games + 1) / 2;
  std::atomic<int> next{0};
  std::mutex mu;
  int w = 0, d = 0, l = 0;
  auto worker = [&] {
    Engine A, B;
    bool okA = A.start(net1, uci_path1), okB = B.start(net2, uci_path2);  // start both even if one fails
    if (!okA || !okB) { fprintf(stderr, "failed to start engines (%s, %s)\n", uci_path1.c_str(), uci_path2.c_str()); }
    while (true) {
      int pi = next++;
      if (pi >= pairs) break;
      uint64_t rng = seed * 0x2545F4914F6CDD1DULL + pi * 0x9E3779B97F4A7C15ULL + 777;
      std::vector<Move> op;
      while (true) {
        Board b; op.clear(); bool ok = true;
        for (int k = 0; k < rplies && ok; k++) {
          Move list[MAX_MOVES]; int n = gen_moves(b, list);
          if (!n) { ok = false; break; }
          Move m = list[splitmix(rng) % n]; op.push_back(m); b.make(m);
        }
        if (ok && game_state(b) == 0) break;
      }
      for (int g = 0; g < 2 && pi * 2 + g < games; g++) {
        int r = g == 0 ? play(&A, &B, op, nodes, max_plies) : -play(&B, &A, op, nodes, max_plies);
        std::lock_guard<std::mutex> lk(mu);
        (r > 0 ? w : r < 0 ? l : d)++;
      }
    }
    A.stop(); B.stop();
  };
  std::vector<std::thread> ts;
  for (int t = 0; t < threads; t++) ts.emplace_back(worker);
  for (auto& t : ts) t.join();
  int n = w + d + l;
  double s = n ? (w + 0.5 * d) / n : 0.5;
  double var = n ? (w * (1 - s) * (1 - s) + d * (0.5 - s) * (0.5 - s) + l * s * s) / n : 0;
  double se = n ? std::sqrt(var / n) : 0;
  printf("{\"net1\": \"%s\", \"net2\": \"%s\", \"games\": %d, \"w\": %d, \"d\": %d, \"l\": %d, \"score\": %.4f, "
         "\"elo\": %.1f, \"elo_lo\": %.1f, \"elo_hi\": %.1f, \"nodes\": %llu}\n",
         net1.c_str(), net2.c_str(), n, w, d, l, s, elo(s), elo(s - 1.96 * se), elo(s + 1.96 * se), (unsigned long long)nodes);
  return 0;
}
