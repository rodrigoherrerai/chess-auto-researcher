// Interface between search (engineer A) and NNUE inference (engineer B). Owned by lead.
#pragma once
#include <cstdint>
// board: a1=0..h8=63; 0 empty, 1-6 white P N B R Q K, 7-12 black P N B R Q K. stm: 0 white, 1 black.
// Load a net file; returns false on failure. With no net loaded, nnue_evaluate returns 0.
bool nnue_load(const char* path);
bool nnue_loaded();
// Static evaluation in centipawns from the side-to-move's point of view (full refresh).
int nnue_evaluate(const uint8_t board[64], int stm);
