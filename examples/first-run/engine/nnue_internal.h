// NNUE internals (owned by the NNUE engineer). Exposes the accumulator so search can later
// do incremental updates: refresh once, then add/sub feature rows on make/unmake, and call
// nnue_forward() at the leaves. Net file layout: see engine/nnue.cpp.
#pragma once
#include <cstdint>

constexpr int NNUE_MAX_H = 1024;  // largest supported feature-transformer width

// Quantized accumulator: ft weights/bias are rounded at load to int16 at scale QA (255 unless the
// net's worst-case |bias + 32 largest rows| would not fit int16, then smaller), so activation 1.0
// (the clipped-ReLU ceiling) is QA. Integer adds are exact and order-independent (int16 wrap-around
// is harmless because the final value is bounded), so an incrementally updated accumulator is
// bit-identical to a full refresh. Layer 1 uses int8 weights (uint8 inputs, int32 sums); layers 2-3
// are float. The net file format is unchanged (float weights).
struct alignas(64) NNUEAccumulator {
    int16_t v[2][NNUE_MAX_H];  // [perspective 0=white,1=black][H], includes ft_bias
};

// Hidden width H of the loaded net (0 if none).
int nnue_hidden();
// Feature index for perspective persp (0 white, 1 black) of piece p (1..12) on square sq.
inline int nnue_feature(int persp, int piece, int sq) {
    int t = (piece - 1) % 6, c = (piece - 1) / 6;
    int rel = (c == persp) ? 0 : 1;
    int s = persp ? (sq ^ 56) : sq;
    return (t * 2 + rel) * 64 + s;
}
// Full refresh of both perspectives from a board.
void nnue_refresh_accumulator(const uint8_t board[64], NNUEAccumulator& acc);
// Incremental helpers: add/remove piece p on square sq in both perspectives.
void nnue_add_piece(NNUEAccumulator& acc, int piece, int sq);
void nnue_sub_piece(NNUEAccumulator& acc, int piece, int sq);
// Dense layers from an accumulator; returns raw output y (eval_cp = round(400*y)).
float nnue_forward_raw(const NNUEAccumulator& acc, int stm);
// Clamped centipawn score from stm view.
int nnue_forward(const NNUEAccumulator& acc, int stm);
// Number of squares that differ between two boards.
int nnue_board_diff(const uint8_t oldsq[64], const uint8_t newsq[64]);
// Float reference evaluation (dense, unquantized, straight from the file weights) for tests.
float nnue_evaluate_float_raw(const uint8_t board[64], int stm);
// Quantization scales chosen at load (for reports/tests).
void nnue_quant_info(float* qa, float* qb);
// dst = src updated from board oldsq (which src was built for) to board newsq. dst may alias src.
void nnue_update_from(const NNUEAccumulator& src, const uint8_t oldsq[64], const uint8_t newsq[64],
                      NNUEAccumulator& dst);
