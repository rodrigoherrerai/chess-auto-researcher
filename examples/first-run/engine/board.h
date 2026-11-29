// Board representation, move generation, hashing. Rules of chess only (no evaluation knowledge).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

typedef uint64_t U64;
typedef uint16_t Move;  // from(6) | to(6)<<6 | kind(4)<<12 ; 0 = null move
enum { WHITE = 0, BLACK = 1 };
enum { PAWN = 0, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum { MK_NORMAL = 0, MK_DOUBLE = 1, MK_CASTLE = 2, MK_EP = 3, MK_PROMO = 4 };  // 4..7 = promo N,B,R,Q

inline int m_from(Move m) { return m & 63; }
inline int m_to(Move m) { return (m >> 6) & 63; }
inline int m_kind(Move m) { return m >> 12; }
inline Move mk_move(int f, int t, int k = MK_NORMAL) { return Move(f | (t << 6) | (k << 12)); }
inline int m_promo(Move m) { return m_kind(m) >= MK_PROMO ? m_kind(m) - MK_PROMO + KNIGHT : -1; }

inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int popcnt(U64 b) { return __builtin_popcountll(b); }
inline int pop_lsb(U64& b) { int s = lsb(b); b &= b - 1; return s; }
inline U64 bit(int s) { return 1ULL << s; }

extern U64 KnightAtt[64], KingAtt[64], PawnAtt[2][64], Between[64][64], Line[64][64];
U64 bishop_att(int sq, U64 occ);
U64 rook_att(int sq, U64 occ);
void init_tables();  // call once at startup (idempotent)

struct Undo { U64 key; int8_t ep; uint8_t castle; uint8_t captured; int16_t halfmove; };

struct Board {
  U64 bb[2][6];
  U64 occ[3];      // white, black, all
  uint8_t sq[64];  // 0 empty, 1-6 white PNBRQK, 7-12 black PNBRQK (nnue.h format)
  int stm, castle, ep, halfmove, fullmove;
  U64 key;
  std::vector<U64> keyhist;  // keys of all earlier positions (before each move made)
  std::vector<Undo> undo;

  Board();
  bool set_fen(const std::string& fen);
  std::string fen() const;
  void make(Move m);
  void unmake(Move m);
  void make_null();
  void unmake_null();
  U64 attackers(int s, U64 o) const;
  bool attacked(int s, int by) const { return attackers(s, occ[2]) & occ[by]; }
  int king_sq(int c) const { return lsb(bb[c][KING]); }
  bool in_check() const { return attacked(king_sq(stm), stm ^ 1); }
  int rep_count() const;          // number of earlier occurrences of current position (within 50-move window)
  bool insufficient() const;      // dead-position cases: KvK, K+minor vs K, KB vs KB same colour bishops
  bool is_capture(Move m) const { return sq[m_to(m)] != 0 || m_kind(m) == MK_EP; }
  bool tactical(Move m) const { return is_capture(m) || m_kind(m) >= MK_PROMO; }
  U64 compute_key() const;
  bool non_pawn_material(int c) const { return bb[c][KNIGHT] | bb[c][BISHOP] | bb[c][ROOK] | bb[c][QUEEN]; }

  void put(int s, int code);
  void remove(int s);
};

const int MAX_MOVES = 256;
int gen_moves(const Board& b, Move* list, bool tactical_only = false);  // strictly legal moves
std::string move_str(Move m);
Move parse_move(const Board& b, const std::string& s);  // 0 if not legal
uint64_t perft(Board& b, int depth);
extern const char* START_FEN;

// Game-level result of the current position: 0 ongoing, 1 checkmate (stm lost), 2 stalemate,
// 3 threefold, 4 fifty-move, 5 insufficient material.
int game_state(Board& b);
