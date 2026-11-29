// Test driver: nnue_check <net.bin> <positions.bin> [bench_iters]
// positions.bin: N records of 65 bytes (board[64], stm). Prints one eval (cp) per line, then
// with bench_iters > 0 prints "evals_per_sec <x>" for full-refresh nnue_evaluate.
// Build: g++ -O3 -march=native -I engine train/nnue_check.cpp engine/nnue.cpp -o /tmp/nnue_check
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "nnue.h"

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    if (!nnue_load(argv[1])) { std::fprintf(stderr, "load failed\n"); return 1; }
    FILE* f = std::fopen(argv[2], "rb");
    if (!f) return 1;
    std::vector<uint8_t> buf;
    uint8_t rec[65];
    while (std::fread(rec, 1, 65, f) == 65) buf.insert(buf.end(), rec, rec + 65);
    std::fclose(f);
    size_t n = buf.size() / 65;
    for (size_t i = 0; i < n; ++i) std::printf("%d\n", nnue_evaluate(&buf[i * 65], buf[i * 65 + 64]));
    long iters = argc > 3 ? std::atol(argv[3]) : 0;
    if (iters > 0 && n > 0) {
        long long sink = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (long k = 0; k < iters; ++k) {
            size_t i = k % n;
            sink += nnue_evaluate(&buf[i * 65], buf[i * 65 + 64]);
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("evals_per_sec %.0f sink %lld\n", iters / s, sink);
    }
    return 0;
}
