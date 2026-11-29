#!/bin/bash
# Full engine test: build, perft suite (depth>=5 on 7 positions), rules tests, UCI/search smoke tests,
# selfplay file validity + determinism, match smoke test. Exit 0 only if everything passes.
set -u
cd "$(dirname "$0")"
fail=0
ok() { echo "PASS: $1"; }
bad() { echo "FAIL: $1"; fail=1; }
./build.sh || { echo "FAIL: build"; exit 1; }
./tests && ok "perft suite + rules tests" || bad "perft suite + rules tests"
# quantized NNUE: incremental accumulator == full refresh (random net, random-play positions)
if [ -f nnue.cpp ]; then
  T0=$(mktemp -d)
  out=$(./nnue_qtest --make-random-net $T0/r.bin --walk 24 2>&1); rc=$?; echo "$out" | sed -n '2p;4p'
  [ $rc = 0 ] && echo "$out" | grep -q 'update_from mismatches 0  add/sub mismatches 0' && ok "nnue incremental == refresh" || bad "nnue quantized checks"
  rm -rf $T0
fi

# UCI: startpos movetime gives a legal bestmove
# uciq CMDS TIMEOUT: send CMDS, read until bestmove, then quit (quit always stops the search).
uciq() {
  coproc U (timeout "$2" ./uci)
  printf "$1" >&"${U[1]}"
  while IFS= read -r line <&"${U[0]}"; do echo "$line"; [[ $line == bestmove* ]] && break; done
  echo quit >&"${U[1]}" 2>/dev/null; wait "$U_PID" 2>/dev/null
}

out=$(uciq 'uci\nisready\nposition startpos\ngo movetime 300\n' 10)
bm=$(echo "$out" | grep '^bestmove' | awk '{print $2}')
echo "$out" | grep -q readyok && echo "$out" | grep -q uciok || bad "uci handshake"
case "$bm" in a2a3|a2a4|b2b3|b2b4|c2c3|c2c4|d2d3|d2d4|e2e3|e2e4|f2f3|f2f4|g2g3|g2g4|h2h3|h2h4|b1a3|b1c3|g1f3|g1h3) ok "uci startpos bestmove $bm";; *) bad "uci bestmove '$bm'";; esac
# mate in 1 and a known mate in 2 (Nf6+ gxf6 Bxf7#)
bm=$(uciq 'position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1\ngo depth 4\n' 10 | grep ^bestmove | awk '{print $2}')
[ "$bm" = a1a8 ] && ok "finds mate in 1" || bad "mate in 1 got $bm"
out=$(uciq 'position fen r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1\ngo depth 8\n' 20)
echo "$out" | grep -q 'score mate 2' && echo "$out" | grep -q 'bestmove d5f6' && ok "finds mate in 2" || bad "mate in 2: $(echo "$out" | tail -2)"
# quiet-first-move mate in 2 (Kc6-b6/c7 then rook mates): guards pruning (RFP/LMP/null move) against hiding quiet mates
out=$(uciq 'position fen k7/8/2K5/8/8/8/8/7R w - - 0 1\ngo depth 8\n' 20)
echo "$out" | grep -q 'score mate 2' && ok "finds quiet mate in 2" || bad "quiet mate in 2: $(echo "$out" | tail -2)"
# single legal move, movetime
bm=$(uciq 'position fen 7k/8/8/8/8/8/1r6/K7 w - - 0 1\ngo movetime 200\n' 10 | grep ^bestmove | awk '{print $2}')
[ "$bm" = a1b2 ] && ok "only move answered" || bad "only move got $bm"
# go nodes, go wtime, position with moves, stop on infinite
bm=$(uciq 'position startpos moves e2e4 e7e5\ngo nodes 5000\n' 10 | grep -c ^bestmove)
[ "$bm" = 1 ] && ok "go nodes" || bad "go nodes"
bm=$(uciq 'position startpos\ngo wtime 2000 btime 2000 winc 10 binc 10\n' 10 | grep -c ^bestmove)
[ "$bm" = 1 ] && ok "go wtime" || bad "go wtime"
bm=$( (printf 'position startpos\ngo infinite\n'; sleep 0.5; printf 'isready\nstop\nquit\n') | timeout 10 ./uci | grep -c -e ^bestmove -e readyok)
[ "$bm" = 2 ] && ok "go infinite + isready + stop" || bad "go infinite/stop"
# checkmated side: no legal moves -> bestmove 0000
bm=$(uciq 'position startpos moves f2f3 e7e5 g2g4 d8h4\ngo depth 3\n' 10 | grep ^bestmove | awk '{print $2}')
[ "$bm" = 0000 ] && ok "mated position answers 0000" || bad "mated position got $bm"

# selfplay: size multiple of 72 and = positions*72, deterministic across thread counts
T=$(mktemp -d)
log=$(./selfplay --games 6 --nodes 2000 --seed 11 --out $T/a.bin 2>&1); echo "$log"
pos=$(echo "$log" | sed -n 's/.*positions \([0-9]*\) .*/\1/p')
sz=$(stat -c %s $T/a.bin)
[ "$sz" -gt 0 ] && [ "$sz" = $((pos * 72)) ] && ok "selfplay file $sz bytes = $pos*72" || bad "selfplay size $sz pos $pos"
./selfplay --games 6 --nodes 2000 --seed 11 --threads 3 --out $T/b.bin 2>/dev/null
cmp -s $T/a.bin $T/b.bin && ok "selfplay deterministic (1 vs 3 threads)" || bad "selfplay determinism"
python3 - "$T/a.bin" <<'PY' && ok "selfplay records well-formed" || bad "selfplay records malformed"
import sys, struct
d = open(sys.argv[1], 'rb').read()
for i in range(0, len(d), 72):
    r = d[i:i+72]
    assert all(x <= 12 for x in r[:64]) and r[:64].count(6) == 1 and r[:64].count(12) == 1
    assert r[64] in (0, 1) and r[65] in (0, 1, 2) and r[70] == 0 and r[71] == 0
    s, ply = struct.unpack('<hH', r[66:70]); assert -32000 <= s <= 32000 and 8 <= ply < 400
PY
rm -rf $T
# match smoke test
out=$(timeout 120 ./match --net1 none --net2 none --games 4 --nodes 1000 --threads 2 | tail -1); echo "$out"
echo "$out" | grep -q '"games": 4' && ok "match none vs none" || bad "match"
out=$(timeout 120 ./match --engine1 ./uci --engine2 "$PWD/uci" --net1 none --net2 none --games 2 --movetime 20 --threads 2 | tail -1); echo "$out"
echo "$out" | grep -q '"games": 2' && ok "match --engine1/--engine2 --movetime" || bad "match engine1/engine2/movetime"
out=$(timeout 60 ./match --engine1 /nonexistent/uci --net1 none --net2 none --games 2 --nodes 500 2>&1 | tail -1)
echo "$out" | grep -q '"l": 2' && ok "match with missing engine1 loses (no hang)" || bad "match missing engine1: $out"
[ $fail = 0 ] && echo "ALL TESTS PASSED" || echo "SOME TESTS FAILED"
exit $fail
