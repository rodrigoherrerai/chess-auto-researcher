#!/bin/bash
# Builds engine/uci, engine/selfplay, engine/match, engine/perft, engine/tests (+ engine/nnue_qtest).
set -e
cd "$(dirname "$0")"
CXX=${CXX:-g++}
FLAGS="-O3 -march=native -flto -std=c++17 -pthread -Wall -Wno-misleading-indentation ${FEATS:-}"
if [ -f nnue.cpp ]; then NN=nnue.cpp; else NN=nnue_stub.cpp; fi
COMMON="board.cpp search.cpp $NN"
$CXX $FLAGS -o uci uci.cpp $COMMON &
$CXX $FLAGS -o selfplay selfplay.cpp $COMMON &
$CXX $FLAGS -o match match.cpp board.cpp &
$CXX $FLAGS -o perft perft.cpp board.cpp &
$CXX $FLAGS -o tests tests.cpp board.cpp &
[ $NN = nnue.cpp ] && { $CXX $FLAGS -o nnue_qtest nnue_qtest.cpp board.cpp nnue.cpp & }
fail=0; for j in $(jobs -p); do wait $j || fail=1; done
[ $fail = 0 ] && echo "build ok (eval: $NN)" || { echo "build FAILED"; exit 1; }
