// Placeholder used only when nnue.cpp is absent: no net, evaluation 0.
#include "nnue.h"
bool nnue_load(const char*) { return false; }
bool nnue_loaded() { return false; }
int nnue_evaluate(const uint8_t[64], int) { return 0; }
#include "nnue_internal.h"
int nnue_hidden() { return 0; }
void nnue_refresh_accumulator(const uint8_t*, NNUEAccumulator&) {}
int nnue_forward(const NNUEAccumulator&, int) { return 0; }
int nnue_board_diff(const uint8_t*, const uint8_t*) { return 0; }
void nnue_update_from(const NNUEAccumulator&, const uint8_t*, const uint8_t*, NNUEAccumulator&) {}
