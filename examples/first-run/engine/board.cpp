#include "board.h"
#include <cstring>
#include <sstream>
#include <mutex>

const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
U64 KnightAtt[64], KingAtt[64], PawnAtt[2][64], Between[64][64], Line[64][64];
static U64 Zpiece[13][64], Zcastle[16], Zep[8], Zside;
static uint8_t CastleMask[64];

struct Magic { U64 mask, magic; int shift; std::vector<U64> table; };
static Magic RM[64], BM[64];

static U64 rng_state = 0x9E3779B97F4A7C15ULL;
static U64 rnd64() {  // splitmix64
  U64 z = (rng_state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static U64 slide(int s, U64 occ, const int dirs[4][2]) {
  U64 r = 0;
  for (int d = 0; d < 4; d++) {
    int f = s % 8, k = s / 8;
    while (true) {
      f += dirs[d][0]; k += dirs[d][1];
      if (f < 0 || f > 7 || k < 0 || k > 7) break;
      r |= bit(k * 8 + f);
      if (occ & bit(k * 8 + f)) break;
    }
  }
  return r;
}
static const int RD[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
static const int BD[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

static void init_magic(Magic& m, int s, const int dirs[4][2]) {
  // relevant mask: ray squares excluding the board edge in that direction
  U64 mask = 0;
  for (int d = 0; d < 4; d++) {
    int f = s % 8 + dirs[d][0], k = s / 8 + dirs[d][1];
    while (f + dirs[d][0] >= 0 && f + dirs[d][0] <= 7 && k + dirs[d][1] >= 0 && k + dirs[d][1] <= 7 &&
           f >= 0 && f <= 7 && k >= 0 && k <= 7) {
      mask |= bit(k * 8 + f);
      f += dirs[d][0]; k += dirs[d][1];
    }
  }
  int n = popcnt(mask);
  std::vector<U64> occs(1 << n), atts(1 << n);
  U64 sub = 0; int i = 0;
  do { occs[i] = sub; atts[i] = slide(s, sub, dirs); i++; sub = (sub - mask) & mask; } while (sub);
  m.mask = mask; m.shift = 64 - n; m.table.assign(1 << n, 0);
  std::vector<int> used(1 << n, 0);
  for (int attempt = 1;; attempt++) {
    U64 mg = rnd64() & rnd64() & rnd64();
    if (popcnt((mask * mg) & 0xFF00000000000000ULL) < 6) continue;
    bool ok = true;
    for (int j = 0; j < (1 << n) && ok; j++) {
      unsigned idx = (unsigned)((occs[j] * mg) >> m.shift);
      if (used[idx] != attempt) { used[idx] = attempt; m.table[idx] = atts[j]; }
      else if (m.table[idx] != atts[j]) ok = false;
    }
    if (ok) { m.magic = mg; return; }
  }
}

U64 bishop_att(int s, U64 o) { const Magic& m = BM[s]; return m.table[((o & m.mask) * m.magic) >> m.shift]; }
U64 rook_att(int s, U64 o) { const Magic& m = RM[s]; return m.table[((o & m.mask) * m.magic) >> m.shift]; }

void init_tables() {
  static std::once_flag once;
  std::call_once(once, [] {
    for (int s = 0; s < 64; s++) {
      int f = s % 8, k = s / 8;
      KnightAtt[s] = KingAtt[s] = PawnAtt[0][s] = PawnAtt[1][s] = 0;
      const int kn[8][2] = {{1, 2}, {2, 1}, {-1, 2}, {-2, 1}, {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
      for (auto& d : kn) { int ff = f + d[0], kk = k + d[1]; if (ff >= 0 && ff < 8 && kk >= 0 && kk < 8) KnightAtt[s] |= bit(kk * 8 + ff); }
      for (int df = -1; df <= 1; df++) for (int dk = -1; dk <= 1; dk++) {
        if (!df && !dk) continue;
        int ff = f + df, kk = k + dk; if (ff >= 0 && ff < 8 && kk >= 0 && kk < 8) KingAtt[s] |= bit(kk * 8 + ff);
      }
      for (int df = -1; df <= 1; df += 2) {
        int ff = f + df; if (ff < 0 || ff > 7) continue;
        if (k < 7) PawnAtt[WHITE][s] |= bit((k + 1) * 8 + ff);
        if (k > 0) PawnAtt[BLACK][s] |= bit((k - 1) * 8 + ff);
      }
    }
    for (int s = 0; s < 64; s++) { init_magic(RM[s], s, RD); init_magic(BM[s], s, BD); }
    for (int a = 0; a < 64; a++) for (int b = 0; b < 64; b++) {
      Between[a][b] = Line[a][b] = 0;
      if (a == b) continue;
      if (rook_att(a, 0) & bit(b)) {
        Line[a][b] = (rook_att(a, 0) & rook_att(b, 0)) | bit(a) | bit(b);
        Between[a][b] = rook_att(a, bit(b)) & rook_att(b, bit(a));
      } else if (bishop_att(a, 0) & bit(b)) {
        Line[a][b] = (bishop_att(a, 0) & bishop_att(b, 0)) | bit(a) | bit(b);
        Between[a][b] = bishop_att(a, bit(b)) & bishop_att(b, bit(a));
      }
    }
    for (int p = 0; p < 13; p++) for (int s = 0; s < 64; s++) Zpiece[p][s] = p ? rnd64() : 0;
    for (int i = 0; i < 16; i++) Zcastle[i] = i ? rnd64() : 0;
    for (int i = 0; i < 8; i++) Zep[i] = rnd64();
    Zside = rnd64();
    for (int s = 0; s < 64; s++) CastleMask[s] = 15;
    CastleMask[0] = 15 & ~2; CastleMask[7] = 15 & ~1; CastleMask[4] = 15 & ~3;
    CastleMask[56] = 15 & ~8; CastleMask[63] = 15 & ~4; CastleMask[60] = 15 & ~12;
  });
}

Board::Board() { init_tables(); set_fen(START_FEN); }

void Board::put(int s, int code) {
  int c = (code - 1) / 6, pt = (code - 1) % 6;
  bb[c][pt] |= bit(s); occ[c] |= bit(s); occ[2] |= bit(s); sq[s] = code; key ^= Zpiece[code][s];
}
void Board::remove(int s) {
  int code = sq[s], c = (code - 1) / 6, pt = (code - 1) % 6;
  bb[c][pt] &= ~bit(s); occ[c] &= ~bit(s); occ[2] &= ~bit(s); sq[s] = 0; key ^= Zpiece[code][s];
}

U64 Board::compute_key() const {
  U64 k = 0;
  for (int s = 0; s < 64; s++) k ^= Zpiece[sq[s]][s];
  k ^= Zcastle[castle];
  if (ep >= 0) k ^= Zep[ep & 7];
  if (stm) k ^= Zside;
  return k;
}

bool Board::set_fen(const std::string& fen) {
  memset(bb, 0, sizeof bb); memset(occ, 0, sizeof occ); memset(sq, 0, sizeof sq);
  key = 0; keyhist.clear(); undo.clear();
  std::istringstream is(fen);
  std::string pos, side = "w", cas = "-", eps = "-";
  int hm = 0, fm = 1;
  is >> pos >> side >> cas >> eps;
  if (!(is >> hm)) hm = 0;
  if (!(is >> fm)) fm = 1;
  int s = 56;
  const std::string pcs = "PNBRQKpnbrqk";
  for (char ch : pos) {
    if (ch == '/') s -= 16;
    else if (ch >= '1' && ch <= '8') s += ch - '0';
    else {
      size_t p = pcs.find(ch);
      if (p == std::string::npos || s < 0 || s > 63) return false;
      put(s, int(p) + 1); s++;
    }
  }
  stm = side == "b" ? BLACK : WHITE;
  castle = 0;
  for (char ch : cas) {
    if (ch == 'K') castle |= 1; if (ch == 'Q') castle |= 2;
    if (ch == 'k') castle |= 4; if (ch == 'q') castle |= 8;
  }
  ep = -1;
  if (eps.size() == 2 && eps[0] >= 'a' && eps[0] <= 'h') {
    int e = (eps[1] - '1') * 8 + (eps[0] - 'a');
    // keep ep only if an enemy pawn could capture (pseudo-legally)
    if (e >= 0 && e < 64 && (PawnAtt[stm ^ 1][e] & bb[stm][PAWN])) ep = e;
  }
  halfmove = hm; fullmove = fm;
  if (popcnt(bb[0][KING]) != 1 || popcnt(bb[1][KING]) != 1) return false;
  key = compute_key();
  return true;
}

std::string Board::fen() const {
  std::string r;
  const char* pcs = " PNBRQKpnbrqk";
  for (int k = 7; k >= 0; k--) {
    int empty = 0;
    for (int f = 0; f < 8; f++) {
      int c = sq[k * 8 + f];
      if (!c) { empty++; continue; }
      if (empty) { r += char('0' + empty); empty = 0; }
      r += pcs[c];
    }
    if (empty) r += char('0' + empty);
    if (k) r += '/';
  }
  r += stm ? " b " : " w ";
  std::string c;
  if (castle & 1) c += 'K'; if (castle & 2) c += 'Q'; if (castle & 4) c += 'k'; if (castle & 8) c += 'q';
  r += c.empty() ? "-" : c;
  r += ' ';
  if (ep >= 0) { r += char('a' + ep % 8); r += char('1' + ep / 8); } else r += '-';
  r += " " + std::to_string(halfmove) + " " + std::to_string(fullmove);
  return r;
}

U64 Board::attackers(int s, U64 o) const {
  return (PawnAtt[WHITE][s] & bb[BLACK][PAWN]) | (PawnAtt[BLACK][s] & bb[WHITE][PAWN]) |
         (KnightAtt[s] & (bb[0][KNIGHT] | bb[1][KNIGHT])) | (KingAtt[s] & (bb[0][KING] | bb[1][KING])) |
         (bishop_att(s, o) & (bb[0][BISHOP] | bb[1][BISHOP] | bb[0][QUEEN] | bb[1][QUEEN])) |
         (rook_att(s, o) & (bb[0][ROOK] | bb[1][ROOK] | bb[0][QUEEN] | bb[1][QUEEN]));
}

void Board::make(Move m) {
  Undo u{key, (int8_t)ep, (uint8_t)castle, 0, (int16_t)halfmove};
  keyhist.push_back(key);
  int f = m_from(m), t = m_to(m), k = m_kind(m), us = stm, them = us ^ 1;
  int code = sq[f], pt = (code - 1) % 6;
  if (ep >= 0) key ^= Zep[ep & 7];
  halfmove++;
  if (k == MK_EP) {
    int cs = t + (us == WHITE ? -8 : 8);
    u.captured = sq[cs]; remove(cs);
  } else if (sq[t]) {
    u.captured = sq[t]; remove(t); halfmove = 0;
  }
  remove(f); put(t, code);
  if (pt == PAWN) halfmove = 0;
  if (k >= MK_PROMO) { remove(t); put(t, us * 6 + m_promo(m) + 1); }
  else if (k == MK_CASTLE) {
    int rf = t > f ? t + 1 : t - 2, rt = t > f ? t - 1 : t + 1;
    int rc = sq[rf]; remove(rf); put(rt, rc);
  }
  key ^= Zcastle[castle]; castle &= CastleMask[f] & CastleMask[t]; key ^= Zcastle[castle];
  ep = -1;
  if (k == MK_DOUBLE) {
    int e = (f + t) / 2;
    if (PawnAtt[us][e] & bb[them][PAWN]) { ep = e; key ^= Zep[e & 7]; }
  }
  stm = them; key ^= Zside;
  if (us == BLACK) fullmove++;
  undo.push_back(u);
}

void Board::unmake(Move m) {
  Undo u = undo.back(); undo.pop_back();
  keyhist.pop_back();
  stm ^= 1;
  int us = stm, f = m_from(m), t = m_to(m), k = m_kind(m);
  if (k >= MK_PROMO) { remove(t); put(t, us * 6 + PAWN + 1); }
  else if (k == MK_CASTLE) {
    int rf = t > f ? t + 1 : t - 2, rt = t > f ? t - 1 : t + 1;
    int rc = sq[rt]; remove(rt); put(rf, rc);
  }
  int code = sq[t]; remove(t); put(f, code);
  if (u.captured) put(k == MK_EP ? t + (us == WHITE ? -8 : 8) : t, u.captured);
  if (us == BLACK) fullmove--;
  key = u.key; ep = u.ep; castle = u.castle; halfmove = u.halfmove;
}

void Board::make_null() {
  Undo u{key, (int8_t)ep, (uint8_t)castle, 0, (int16_t)halfmove};
  keyhist.push_back(key);
  if (ep >= 0) key ^= Zep[ep & 7];
  ep = -1; stm ^= 1; key ^= Zside; halfmove++;
  undo.push_back(u);
}
void Board::unmake_null() {
  Undo u = undo.back(); undo.pop_back(); keyhist.pop_back();
  stm ^= 1; key = u.key; ep = u.ep; halfmove = u.halfmove;
}

int Board::rep_count() const {
  int n = 0, sz = (int)keyhist.size();
  for (int i = sz - 2; i >= 0 && i >= sz - halfmove; i -= 2)
    if (keyhist[i] == key) n++;
  return n;
}

bool Board::insufficient() const {
  if (bb[0][PAWN] | bb[1][PAWN] | bb[0][ROOK] | bb[1][ROOK] | bb[0][QUEEN] | bb[1][QUEEN]) return false;
  int minors = popcnt(occ[2]) - 2;
  if (minors <= 1) return true;
  // only bishops, all on same square colour
  U64 bishops = bb[0][BISHOP] | bb[1][BISHOP];
  if (popcnt(bishops) == minors) {
    const U64 dark = 0xAA55AA55AA55AA55ULL;
    if (!(bishops & dark) || !(bishops & ~dark)) return true;
  }
  return false;
}

static inline void add_pawn_moves(Move*& p, int f, int t, bool promo, int kind) {
  if (promo) for (int k = MK_PROMO + 3; k >= MK_PROMO; k--) *p++ = mk_move(f, t, k);
  else *p++ = mk_move(f, t, kind);
}

int gen_moves(const Board& b, Move* list, bool tac) {
  Move* p = list;
  int us = b.stm, them = us ^ 1, ksq = b.king_sq(us);
  U64 own = b.occ[us], enemy = b.occ[them], occ = b.occ[2];
  U64 checkers = b.attackers(ksq, occ) & enemy;
  U64 tgt = tac ? enemy : ~own;
  // king
  U64 ka = KingAtt[ksq] & tgt;
  while (ka) {
    int t = pop_lsb(ka);
    if (!(b.attackers(t, occ ^ bit(ksq)) & enemy)) *p++ = mk_move(ksq, t);
  }
  if (popcnt(checkers) > 1) return int(p - list);
  if (!checkers && !tac) {
    int base = us == WHITE ? 0 : 56, kb = us == WHITE ? 1 : 4, qb = us == WHITE ? 2 : 8;
    if ((b.castle & kb) && !(occ & (bit(base + 5) | bit(base + 6))) && !b.attacked(base + 5, them) &&
        !b.attacked(base + 6, them))
      *p++ = mk_move(base + 4, base + 6, MK_CASTLE);
    if ((b.castle & qb) && !(occ & (bit(base + 1) | bit(base + 2) | bit(base + 3))) && !b.attacked(base + 3, them) &&
        !b.attacked(base + 2, them))
      *p++ = mk_move(base + 4, base + 2, MK_CASTLE);
  }
  U64 evmask = checkers ? (Between[ksq][lsb(checkers)] | checkers) : ~0ULL;
  // pinned pieces
  U64 pinned = 0;
  U64 snipers = ((rook_att(ksq, 0) & (b.bb[them][ROOK] | b.bb[them][QUEEN])) |
                 (bishop_att(ksq, 0) & (b.bb[them][BISHOP] | b.bb[them][QUEEN])));
  while (snipers) {
    int s = pop_lsb(snipers);
    U64 bt = Between[ksq][s] & occ;
    if (popcnt(bt) == 1 && (bt & own)) pinned |= bt;
  }
  U64 mask = tgt & evmask;
  U64 n = b.bb[us][KNIGHT] & ~pinned;
  while (n) { int f = pop_lsb(n); U64 a = KnightAtt[f] & mask; while (a) *p++ = mk_move(f, pop_lsb(a)); }
  U64 bq = b.bb[us][BISHOP] | b.bb[us][QUEEN];
  while (bq) {
    int f = pop_lsb(bq); U64 a = bishop_att(f, occ) & mask;
    if (pinned & bit(f)) a &= Line[ksq][f];
    while (a) *p++ = mk_move(f, pop_lsb(a));
  }
  U64 rq = b.bb[us][ROOK] | b.bb[us][QUEEN];
  while (rq) {
    int f = pop_lsb(rq); U64 a = rook_att(f, occ) & mask;
    if (pinned & bit(f)) a &= Line[ksq][f];
    while (a) *p++ = mk_move(f, pop_lsb(a));
  }
  // pawns
  int push = us == WHITE ? 8 : -8;
  U64 pw = b.bb[us][PAWN];
  while (pw) {
    int f = pop_lsb(pw);
    U64 allowed = evmask;
    if (pinned & bit(f)) allowed &= Line[ksq][f];
    int t = f + push;
    bool promo = (t >= 56 || t < 8);
    if (!(occ & bit(t))) {
      if ((allowed & bit(t)) && (!tac || promo)) add_pawn_moves(p, f, t, promo, MK_NORMAL);
      int rank = f / 8;
      if (!tac && ((us == WHITE && rank == 1) || (us == BLACK && rank == 6))) {
        int t2 = t + push;
        if (!(occ & bit(t2)) && (allowed & bit(t2))) *p++ = mk_move(f, t2, MK_DOUBLE);
      }
    }
    U64 caps = PawnAtt[us][f] & enemy & allowed;
    while (caps) { int c = pop_lsb(caps); add_pawn_moves(p, f, c, promo, MK_NORMAL); }
    if (b.ep >= 0 && (PawnAtt[us][f] & bit(b.ep))) {
      int cs = b.ep - push;
      U64 o2 = (occ ^ bit(f) ^ bit(cs)) | bit(b.ep);
      U64 att = (bishop_att(ksq, o2) & (b.bb[them][BISHOP] | b.bb[them][QUEEN])) |
                (rook_att(ksq, o2) & (b.bb[them][ROOK] | b.bb[them][QUEEN])) |
                (KnightAtt[ksq] & b.bb[them][KNIGHT]) | (PawnAtt[us][ksq] & b.bb[them][PAWN] & ~bit(cs));
      if (!att) *p++ = mk_move(f, b.ep, MK_EP);
    }
  }
  return int(p - list);
}

std::string move_str(Move m) {
  if (!m) return "0000";
  std::string s;
  s += char('a' + m_from(m) % 8); s += char('1' + m_from(m) / 8);
  s += char('a' + m_to(m) % 8); s += char('1' + m_to(m) / 8);
  if (m_promo(m) >= 0) s += "nbrq"[m_promo(m) - KNIGHT];
  return s;
}

Move parse_move(const Board& b, const std::string& s) {
  Move list[MAX_MOVES];
  int n = gen_moves(b, list);
  for (int i = 0; i < n; i++) if (move_str(list[i]) == s) return list[i];
  return 0;
}

uint64_t perft(Board& b, int depth) {
  Move list[MAX_MOVES];
  int n = gen_moves(b, list);
  if (depth <= 1) return depth == 1 ? n : 1;
  uint64_t total = 0;
  for (int i = 0; i < n; i++) { b.make(list[i]); total += perft(b, depth - 1); b.unmake(list[i]); }
  return total;
}

int game_state(Board& b) {
  Move list[MAX_MOVES];
  int n = gen_moves(b, list);
  if (n == 0) return b.in_check() ? 1 : 2;
  if (b.rep_count() >= 2) return 3;
  if (b.halfmove >= 100) return 4;
  if (b.insufficient()) return 5;
  return 0;
}
