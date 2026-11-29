#include "search.h"
#include "nnue.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

enum { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };
static int LMR[64][64];

Searcher::Searcher(size_t mb) {
  init_tables();
  for (int d = 1; d < 64; d++)
    for (int m = 1; m < 64; m++) LMR[d][m] = int(0.75 + std::log(d) * std::log(m) / 2.25);
  accs.resize(MAX_PLY + 2);
  resize(mb);
}

void Searcher::reset_accs() {
  for (auto& a : accs) a.valid = false;
}

namespace {
struct VerifyStats {
  bool on = false; uint64_t n = 0, mism = 0; int maxd = 0;
  VerifyStats() { const char* e = std::getenv("NNUE_VERIFY"); on = e && *e && *e != '0'; }
  ~VerifyStats() {
    if (on) fprintf(stderr, "NNUE_VERIFY evals %llu mismatches %llu maxdiff_cp %d\n", (unsigned long long)n,
                    (unsigned long long)mism, maxd);
  }
};
VerifyStats g_verify;
}  // namespace

void Searcher::resize(size_t mb) {
  size_t n = 1;
  while (n * 2 * sizeof(TTEntry) <= mb * 1024 * 1024) n *= 2;
  tt.assign(n, TTEntry{});
  ttmask = n - 1;
  clear();
}

void Searcher::clear() {
  std::fill(tt.begin(), tt.end(), TTEntry{});
  memset(killers, 0, sizeof killers);
  memset(hist, 0, sizeof hist);
  memset(capthist, 0, sizeof capthist);
  memset(conthist, 0, sizeof conthist);
  memset(counter, 0, sizeof counter);
  memset(excluded, 0, sizeof excluded);
  for (int& x : ssIdx) x = -1;
  reset_accs();
}

int64_t Searcher::elapsed() const {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
}

bool Searcher::out_of_time() {
  if (stop.load(std::memory_order_relaxed)) return true;
  if (node_limit && nodes >= node_limit) { stop = true; return true; }
  if (check_time && (nodes & 1023) == 0 && elapsed() >= hard_ms) { stop = true; return true; }
  return false;
}

int Searcher::evaluate(int ply) {
  if (!nnue_loaded()) return 0;
  const int MAX_AGE = 48, MAX_DIFF = 6;
  AccEntry& cur = accs[ply];
  // candidate bases: parent, previous entry at this ply (sibling), grandparent
  int cand[3] = {ply - 1, ply, ply - 2};
  int best = -1, bestd = 1 << 30;
  for (int c : cand) {
    if (c < 0 || !accs[c].valid || accs[c].age >= MAX_AGE) continue;
    int d = nnue_board_diff(accs[c].sq, b->sq);
    if (d < bestd) { bestd = d; best = c; }
    if (d <= 3) break;
  }
  if (best >= 0 && bestd <= MAX_DIFF) {
    if (bestd > 0 || best != ply) {
      AccEntry& base = accs[best];
      nnue_update_from(base.acc, base.sq, b->sq, cur.acc);
      cur.age = base.age + (bestd > 0);
    }
  } else {
    nnue_refresh_accumulator(b->sq, cur.acc);
    cur.age = 0;
  }
  memcpy(cur.sq, b->sq, 64);
  cur.valid = true;
  int v = nnue_forward(cur.acc, b->stm);
  if (g_verify.on) {
    int ref = nnue_evaluate(b->sq, b->stm);
    g_verify.n++;
    if (ref != v) { g_verify.mism++; g_verify.maxd = std::max(g_verify.maxd, std::abs(ref - v)); }
  }
  return std::max(-MATE_BOUND + 1, std::min(MATE_BOUND - 1, v));
}

static inline int score_to_tt(int s, int ply) { return s > MATE_BOUND ? s + ply : s < -MATE_BOUND ? s - ply : s; }
static inline int score_from_tt(int s, int ply) { return s > MATE_BOUND ? s - ply : s < -MATE_BOUND ? s + ply : s; }

// Feature switches (search rules only). Off unless enabled here or via -D.
// FEAT_HLMR: history-adjusted LMR. FEAT_CONTHIST: 1+2 ply continuation history.
// FEAT_IIR: internal iterative reduction. FEAT_SE: singular extensions. FEAT_CM: counter-move.
// Kept after exp/s3 matches (400-800 games @50ms): HLMR, IIR. Dropped: CONTHIST, SE, CM.
#ifndef NO_KEPT_FEATS
#ifndef FEAT_HLMR
#define FEAT_HLMR
#endif
#ifndef FEAT_IIR
#define FEAT_IIR
#endif
#endif
static inline int ss_prev(const int* ss, int ply, int k) { return ply - k >= 0 ? ss[ply - k] : -1; }

int Searcher::quiet_score(Move m, int ply) {
  int v = hist[b->stm][m_from(m)][m_to(m)];
#ifdef FEAT_CONTHIST
  int cur = (b->sq[m_from(m)] - 1) * 64 + m_to(m);
  int p1 = ss_prev(ssIdx, ply, 1), p2 = ss_prev(ssIdx, ply, 2);
  if (p1 >= 0) v += conthist[p1][cur];
  if (p2 >= 0) v += conthist[p2][cur];
#else
  (void)ply;
#endif
  return v;
}

void Searcher::order(Move* list, int* sc, int n, Move ttm, int ply) {
#ifdef FEAT_CM
  int p1 = ss_prev(ssIdx, ply, 1);
  Move cm = p1 >= 0 ? counter[p1] : 0;
#endif
  for (int i = 0; i < n; i++) {
    Move m = list[i];
    if (m == ttm) sc[i] = 1 << 30;
    else if (b->tactical(m)) {
      // learned capture history only (no typed-in piece values): all tacticals above killers,
      // ordered among themselves by what has produced cutoffs so far.
      sc[i] = (1 << 28) + capthist_ref(m);
    } else if (m == killers[ply][0]) sc[i] = (1 << 27);
    else if (m == killers[ply][1]) sc[i] = (1 << 27) - 1;
#ifdef FEAT_CM
    else if (m == cm) sc[i] = (1 << 27) - 2;
#endif
    else sc[i] = quiet_score(m, ply);
  }
}

int& Searcher::capthist_ref(Move m) {
  int to = m_to(m);
  int victim = m_kind(m) == MK_EP ? PAWN : (b->sq[to] ? (b->sq[to] - 1) % 6 : 6);  // 6 = none (quiet promo)
  return capthist[b->sq[m_from(m)] - 1][to][victim];
}

static inline void pick(Move* list, int* sc, int n, int i) {
  int best = i;
  for (int j = i + 1; j < n; j++) if (sc[j] > sc[best]) best = j;
  std::swap(list[i], list[best]); std::swap(sc[i], sc[best]);
}

// qsearch: captures/promotions (all evasions when in check). Pure search rules against blowup:
// beyond QS_FULL_PLIES quiescence plies only recaptures on the last-moved square are searched;
// depth-0 TT probe/store; tacticals ordered by TT move then learned capture history.
static const int QS_FULL_PLIES = 4;
int Searcher::qsearch(int alpha, int beta, int ply, int qply, int lastTo) {
  pvlen[ply] = ply;
  nodes++;
  if (out_of_time()) return 0;
  if (b->halfmove >= 100 || b->insufficient()) return 0;
  bool inCheck = b->in_check();
  if (ply >= MAX_PLY) return inCheck ? 0 : evaluate(ply);
  bool pvNode = beta - alpha > 1;
  TTEntry& e = tt[b->key & ttmask];
  Move ttm = 0;
  if (e.key == b->key) {
    ttm = e.move;
    int ts = score_from_tt(e.score, ply);
    if (!pvNode && (e.flag == BOUND_EXACT || (e.flag == BOUND_LOWER && ts >= beta) || (e.flag == BOUND_UPPER && ts <= alpha)))
      return ts;
  }
  int best = -INF, origAlpha = alpha, staticEval = -INF;
  if (!inCheck) {
    best = staticEval = evaluate(ply);
    if (best >= beta) {
      if (e.key != b->key && e.depth == 0) {
        e.key = b->key; e.score = (int16_t)score_to_tt(best, ply); e.eval = (int16_t)staticEval;
        e.move = 0; e.depth = 0; e.flag = BOUND_LOWER;
      }
      return best;
    }
    if (best > alpha) alpha = best;
  }
  Move list[MAX_MOVES]; int sc[MAX_MOVES];
  int n = gen_moves(*b, list, !inCheck);
  if (n == 0) return inCheck ? -MATE + ply : best;
  if (!inCheck && qply >= QS_FULL_PLIES && lastTo >= 0) {
    int k = 0;
    for (int i = 0; i < n; i++) if (m_to(list[i]) == lastTo) list[k++] = list[i];
    n = k;
    if (n == 0) return best;
  }
  if (ttm && std::find(list, list + n, ttm) == list + n) ttm = 0;
  order(list, sc, n, ttm, ply);
  Move bestMove = 0;
  for (int i = 0; i < n; i++) {
    pick(list, sc, n, i);
    ssIdx[ply] = (b->sq[m_from(list[i])] - 1) * 64 + m_to(list[i]);
    b->make(list[i]);
    int s = -qsearch(-beta, -alpha, ply + 1, qply + 1, m_to(list[i]));
    b->unmake(list[i]);
    if (stop) return 0;
    if (s > best) {
      best = s;
      if (s > alpha) {
        alpha = s; bestMove = list[i];
        if (s >= beta) break;
      }
    }
  }
  if (e.depth == 0) {
    int flag = best >= beta ? BOUND_LOWER : (best > origAlpha ? BOUND_EXACT : BOUND_UPPER);
    e.key = b->key; e.score = (int16_t)score_to_tt(best, ply); e.eval = (int16_t)std::max(-32000, staticEval);
    e.move = bestMove ? bestMove : ttm; e.depth = 0; e.flag = (uint8_t)flag;
  }
  return best;
}

int Searcher::search(int alpha, int beta, int depth, int ply, bool null_ok) {
  pvlen[ply] = ply;
  bool pvNode = beta - alpha > 1;
  if (ply > 0) {
    if (b->halfmove >= 100 || b->rep_count() >= 1 || b->insufficient()) {
      // 50-move: checkmate still takes precedence
      if (!(b->halfmove >= 100 && b->in_check())) return 0;
      Move l[MAX_MOVES]; if (gen_moves(*b, l) > 0) return 0;
      return -MATE + ply;
    }
    // mate distance pruning
    alpha = std::max(alpha, -MATE + ply);
    beta = std::min(beta, MATE - ply - 1);
    if (alpha >= beta) return alpha;
  }
  bool inCheck = b->in_check();
  if (inCheck) depth++;
  if (depth <= 0) return qsearch(alpha, beta, ply, 0, -1);
  nodes++;
  if (out_of_time()) return 0;
  if (ply >= MAX_PLY) return evaluate(ply);

  TTEntry& e = tt[b->key & ttmask];
  Move ttm = 0;
  Move excl = excluded[ply];
  int ttScore = -INF, ttDepth = -1, ttFlag = BOUND_NONE;
  (void)ttScore; (void)ttDepth; (void)ttFlag;
  if (e.key == b->key && !excl) {
    ttm = e.move;
    int ts = score_from_tt(e.score, ply);
    ttScore = ts; ttDepth = e.depth; ttFlag = e.flag;
    if (!pvNode && e.depth >= depth &&
        (e.flag == BOUND_EXACT || (e.flag == BOUND_LOWER && ts >= beta) || (e.flag == BOUND_UPPER && ts <= alpha)))
      return ts;
  }
  int staticEval = inCheck ? -INF : evaluate(ply);
  // reverse futility pruning (margin in cp of the learned eval)
  if (!pvNode && !inCheck && !excl && depth <= 6 && std::abs(beta) < MATE_BOUND && staticEval - 90 * depth >= beta)
    return staticEval;

  // null-move pruning
  if (!pvNode && !inCheck && !excl && null_ok && depth >= 3 && staticEval >= beta && b->non_pawn_material(b->stm) &&
      beta > -MATE_BOUND) {
    int R = 3 + depth / 4;
    ssIdx[ply] = -1;
    b->make_null();
    int s = -search(-beta, -beta + 1, depth - 1 - R, ply + 1, false);
    b->unmake_null();
    if (stop) return 0;
    if (s >= beta) return s > MATE_BOUND ? beta : s;
  }

#ifdef FEAT_IIR
  // internal iterative reduction: no TT move -> search this node shallower
  if (!ttm && !excl && depth >= 4) depth--;
#endif
  Move list[MAX_MOVES]; int sc[MAX_MOVES];
  int n = gen_moves(*b, list);
  if (n == 0) return inCheck ? -MATE + ply : 0;
  if (ttm && std::find(list, list + n, ttm) == list + n) ttm = 0;
  order(list, sc, n, ttm, ply);

  int best = -INF, origAlpha = alpha;
  Move bestMove = 0;
  Move quiets[MAX_MOVES]; int nq = 0;
  Move caps[MAX_MOVES]; int ncap = 0;
  for (int i = 0; i < n; i++) {
    pick(list, sc, n, i);
    Move m = list[i];
    if (m == excl) continue;
    bool quiet = !b->tactical(m);
    // late-move pruning: at shallow non-PV nodes skip late quiet moves
    if (!pvNode && !inCheck && quiet && depth <= 4 && i >= 4 + depth * depth && best > -MATE_BOUND) continue;
    int ext = 0;
#ifdef FEAT_SE
    // singular extension: TT move clearly better than all alternatives -> extend it;
    // if even the alternatives beat beta, cut (multi-cut).
    if (ply > 0 && m == ttm && depth >= 8 && ttDepth >= depth - 3 && (ttFlag & BOUND_LOWER) &&
        std::abs(ttScore) < MATE_BOUND && ply < 2 * rootDepth) {
      int sBeta = ttScore - 2 * depth;
      excluded[ply] = m;
      int ss = search(sBeta - 1, sBeta, (depth - 1) / 2, ply, false);
      excluded[ply] = 0;
      if (stop) return 0;
      if (ss < sBeta) ext = 1;
      else if (sBeta >= beta) return sBeta;
    }
#endif
    int hs = quiet ? quiet_score(m, ply) : 0;
    ssIdx[ply] = (b->sq[m_from(m)] - 1) * 64 + m_to(m);
    b->make(m);
    bool givesCheck = b->in_check();
    int s;
    int nd = depth - 1 + ext;
    if (i == 0) {
      s = -search(-beta, -alpha, nd, ply + 1, true);
    } else {
      int r = 0;
      if (depth >= 3 && i >= 3 && quiet && !inCheck && !givesCheck) {
        r = LMR[std::min(depth, 63)][std::min(i, 63)];
        if (pvNode) r--;
        if (m == killers[ply][0] || m == killers[ply][1]) r--;
#ifdef FEAT_HLMR
#ifdef FEAT_CONTHIST
        r -= hs / 16384;
#else
        r -= hs / 8192;
#endif
#endif
        r = std::max(0, std::min(r, depth - 2));
      }
      s = -search(-alpha - 1, -alpha, nd - r, ply + 1, true);
      if (s > alpha && r > 0) s = -search(-alpha - 1, -alpha, nd, ply + 1, true);
      if (s > alpha && s < beta) s = -search(-beta, -alpha, nd, ply + 1, true);
    }
    (void)hs;
    b->unmake(m);
    if (stop) return 0;
    if (s > best) {
      best = s;
      if (s > alpha) {
        alpha = s; bestMove = m;
        pv[ply][ply] = m;
        for (int j = ply + 1; j < pvlen[ply + 1]; j++) pv[ply][j] = pv[ply + 1][j];
        pvlen[ply] = std::max(pvlen[ply + 1], ply + 1);
        if (s >= beta) {
          int bonus = std::min(depth * depth, 400);
          if (quiet) {
            if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
            int& h = hist[b->stm][m_from(m)][m_to(m)];
            h += bonus - h * bonus / 16384;
            for (int j = 0; j < nq; j++) {
              int& hq = hist[b->stm][m_from(quiets[j])][m_to(quiets[j])];
              hq += -bonus - hq * bonus / 16384;
            }
#if defined(FEAT_CONTHIST) || defined(FEAT_CM)
            int p1 = ss_prev(ssIdx, ply, 1);
#endif
#ifdef FEAT_CM
            if (p1 >= 0) counter[p1] = m;
#endif
#ifdef FEAT_CONTHIST
            int p2 = ss_prev(ssIdx, ply, 2);
            for (int pp : {p1, p2}) {
              if (pp < 0) continue;
              int& c = conthist[pp][(b->sq[m_from(m)] - 1) * 64 + m_to(m)];
              c += bonus - c * bonus / 16384;
              for (int j = 0; j < nq; j++) {
                int& cq = conthist[pp][(b->sq[m_from(quiets[j])] - 1) * 64 + m_to(quiets[j])];
                cq += -bonus - cq * bonus / 16384;
              }
            }
#endif
          } else {
            int& h = capthist_ref(m);
            h += bonus - h * bonus / 16384;
          }
          // tacticals searched before the cutoff move failed to cut: penalise them
          for (int j = 0; j < ncap; j++) {
            int& hc = capthist_ref(caps[j]);
            hc += -bonus - hc * bonus / 16384;
          }
          break;
        }
      }
    }
    if (quiet) quiets[nq++] = m;
    else caps[ncap++] = m;
  }
  if (excl) return best == -INF ? alpha : best;  // verification search: no TT store
  int flag = best >= beta ? BOUND_LOWER : (best > origAlpha ? BOUND_EXACT : BOUND_UPPER);
  if (e.key != b->key || depth >= e.depth || flag == BOUND_EXACT) {
    e.key = b->key; e.score = (int16_t)score_to_tt(best, ply); e.eval = (int16_t)std::max(-32000, staticEval);
    e.move = bestMove ? bestMove : ttm; e.depth = (uint8_t)depth; e.flag = (uint8_t)flag;
  }
  return best;
}

static std::string score_str(int s) {
  if (s > MATE_BOUND) return "mate " + std::to_string((MATE - s + 1) / 2);
  if (s < -MATE_BOUND) return "mate -" + std::to_string((MATE + s) / 2);
  return "cp " + std::to_string(s);
}

SearchResult Searcher::go(Board& board, const Limits& lim, bool verbose, int temp_cp, uint64_t* rng) {
  b = &board;
  t0 = std::chrono::steady_clock::now();
  nodes = 0;
  // stop is NOT reset here: callers clear it before starting a search, so a 'stop' that arrives
  // before the search thread reaches go() is not lost (UCI race seen under load).
  node_limit = lim.nodes;
  check_time = false;
  int64_t soft_ms = 0;
  if (lim.movetime > 0) {
    check_time = true;
    hard_ms = std::max<int64_t>(1, lim.movetime - 15);
    soft_ms = hard_ms;
  } else {
    int64_t t = b->stm == WHITE ? lim.wtime : lim.btime, inc = b->stm == WHITE ? lim.winc : lim.binc;
    if (t >= 0 && !lim.infinite) {
      check_time = true;
      int mtg = lim.movestogo > 0 ? std::min(lim.movestogo, 40) : 30;
      int64_t alloc = t / mtg + inc * 3 / 4;
      int64_t cap = std::max<int64_t>(1, t - 50);
      soft_ms = std::min(alloc, cap);
      hard_ms = std::min(std::max<int64_t>(1, alloc * 3), std::max<int64_t>(1, t / 3 + inc / 2));
      hard_ms = std::min(hard_ms, cap);
      soft_ms = std::min(soft_ms, hard_ms);
    }
  }
  int maxDepth = lim.depth > 0 ? std::min(lim.depth, MAX_PLY - 1) : MAX_PLY - 1;

  Move root[MAX_MOVES];
  int n = gen_moves(*b, root);
  SearchResult res;
  if (n == 0) { res.score = b->in_check() ? -MATE : 0; return res; }
  res.best = root[0];
  std::vector<int> rootScores(n, -INF), lastScores;
  std::vector<Move> lastOrder;
  {  // initial ordering: TT move, tacticals by capture history, killers, quiet history
    int sc[MAX_MOVES]; Move ttm = 0;
    TTEntry& e = tt[b->key & ttmask];
    if (e.key == b->key) ttm = e.move;
    order(root, sc, n, ttm, 0);
    for (int i = 0; i < n; i++) pick(root, sc, n, i);
    res.best = root[0];
  }
  for (int depth = 1; depth <= maxDepth; depth++) {
    int alpha = -INF, beta = INF, best = -INF;
    Move bestMove = 0;
    rootDepth = depth;
    int aAlpha = -INF, aBeta = INF, delta = 25;
#ifdef FEAT_ASP
    // aspiration window around the previous iteration's score, widened on fail
    if (depth >= 4 && temp_cp == 0 && std::abs(res.score) < MATE_BOUND) { aAlpha = res.score - delta; aBeta = res.score + delta; }
#endif
    while (true) {
    alpha = aAlpha; beta = aBeta; best = -INF; bestMove = 0;
    for (int i = 0; i < n; i++) rootScores[i] = -INF;
    for (int i = 0; i < n; i++) {
      Move m = root[i];
      ssIdx[0] = (b->sq[m_from(m)] - 1) * 64 + m_to(m);
      b->make(m);
      int s;
      if (i == 0) s = -search(-beta, -alpha, depth - 1, 1, true);
      else {
        int a = temp_cp > 0 ? std::max(-INF + 1, alpha - temp_cp) : alpha;
        s = -search(-a - 1, -a, depth - 1, 1, true);
        if (s > a && s < beta && !stop) s = -search(-beta, -a, depth - 1, 1, true);
      }
      b->unmake(m);
      if (stop) break;
      rootScores[i] = s;
      if (s > best) {
        best = s; bestMove = m;
        if (s > alpha) {
          alpha = s;
          pv[0][0] = m;
          for (int j = 1; j < pvlen[1]; j++) pv[0][j] = pv[1][j];
          pvlen[0] = std::max(pvlen[1], 1);
        }
      }
      if (s >= beta) {  // fail high (only possible with an aspiration window): move to front
        for (int j = i; j > 0; j--) std::swap(root[j], root[j - 1]);
        break;
      }
    }
    if (stop) break;
    if (best <= aAlpha && aAlpha > -INF) { delta *= 2; aAlpha = delta > 800 ? -INF : std::max(-INF, aAlpha - delta); continue; }
    if (best >= aBeta && aBeta < INF) { delta *= 2; aBeta = delta > 800 ? INF : std::min(INF, aBeta + delta); continue; }
    break;
    }
    if (stop) {
      // partial iteration: accept a move that beat the previous best on a full search
      if (bestMove && rootScores[0] != -INF && best > aAlpha) { res.best = bestMove; res.score = best; }
      break;
    }
    res.best = bestMove; res.score = best; res.depth = depth;
    lastScores = rootScores; lastOrder.assign(root, root + n);
    if (verbose) {
      int64_t ms = elapsed();
      printf("info depth %d score %s nodes %llu time %lld nps %llu pv", depth, score_str(best).c_str(),
             (unsigned long long)nodes, (long long)ms, (unsigned long long)(nodes * 1000 / std::max<int64_t>(1, ms)));
      for (int j = 0; j < pvlen[0]; j++) printf(" %s", move_str(pv[0][j]).c_str());
      printf("\n"); fflush(stdout);
    }
    // reorder root: best first, others by score
    std::vector<int> idx(n);
    for (int i = 0; i < n; i++) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return rootScores[x] > rootScores[y]; });
    Move tmp[MAX_MOVES]; std::vector<int> ts(n);
    for (int i = 0; i < n; i++) { tmp[i] = root[idx[i]]; ts[i] = rootScores[idx[i]]; }
    for (int i = 0; i < n; i++) { root[i] = tmp[i]; rootScores[i] = -INF; }
    if (n == 1 && !lim.infinite && (check_time || lim.nodes)) break;  // only move: answer quickly
    if (check_time && !lim.infinite && lim.movetime <= 0 && elapsed() > soft_ms * 6 / 10) break;
    if (best > MATE_BOUND && depth > 2 * (MATE - best) + 2 && !lim.infinite) break;
  }
  if (temp_cp > 0 && rng && !lastScores.empty() && std::abs(res.score) < MATE_BOUND) {
    std::vector<Move> cands;
    int top = *std::max_element(lastScores.begin(), lastScores.end());
    for (size_t i = 0; i < lastOrder.size(); i++)
      if (lastScores[i] >= top - temp_cp) cands.push_back(lastOrder[i]);
    if (!cands.empty()) {
      uint64_t z = (*rng += 0x9E3779B97F4A7C15ULL);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= z >> 31;
      Move pickm = cands[z % cands.size()];
      if (pickm != res.best) {
        res.best = pickm;
        res.score = lastScores[std::find(lastOrder.begin(), lastOrder.end(), pickm) - lastOrder.begin()];
      }
    }
  }
  res.nodes = nodes;
  return res;
}
