// nnue768 inference, quantized at load (net file stays float; see layout below).
//
// Net file layout (little-endian), written by train/export.py:
//   char[8]  magic "NNUE768\0"
//   uint32   version = 1
//   uint32   H (feature-transformer width, <= NNUE_MAX_H)
//   float32  ft_weight[768][H]   feature-major: row f is added for active feature f
//   float32  ft_bias[H]
//   float32  l1_weight[32][2H]   (out, in); input = clamp01([acc_stm, acc_nstm])
//   float32  l1_bias[32]
//   float32  l2_weight[32][32]
//   float32  l2_bias[32]
//   float32  l3_weight[32]
//   float32  l3_bias[1]
// Feature index: (piece_type*2 + (piece colour == perspective ? 0 : 1))*64 + sq', with
// sq' = sq for white perspective and sq ^ 56 for black. eval_cp = round(400*y), stm view.
// Activations are clipped ReLU clamp(x, 0, 1) after the feature transformer, layer 1 and layer 2.
//
// Quantized inference:
//   feature transformer: int16 at scale QA = largest value <= 1024 (int8 build: <= 255) such that
//     |bias| + the 32 largest |rows| of every neuron fit int16 (ref.bin: QA 855), so the clipped-ReLU
//     input to layer 1 is clamp(acc, 0, QA) (QA <-> 1.0). QA=255 cost ~5 cp mean error on ref.bin.
//   layer 1 (default): int16 weights at scale QB (largest with 2H*QA*|w_q| < 2^31: exact int32 sums),
//     int16 inputs, int32 sums via AVX2 madd_epi16 over 2-input chunks, skipping all-zero chunks.
//   layer 1 with -DNNUE_L1_INT8: int8 weights at a real-valued scale QB, int32 sums (AVX2 maddubs + madd).
//     QB is the largest scale with |w| <= 127 and, for every pair of inputs that maddubs adds into one
//     int16 lane, |w_a| + |w_b| <= 128, so 255 * 128 = 32640 never saturates (AVX2 == scalar exactly).
//     Measured on ref.bin: int8 costs ~11 cp mean abs error vs float (net not trained quantization-aware),
//     int16 ~1 cp, so int16 is the default. Both paths are exact integer arithmetic up to layer 1.
//   layers 2, 3: float (tiny).
#include "nnue.h"
#include "nnue_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace {
// g_nzlut[m] = positions of the set bits of the 8-bit mask m (compress table for sparse input lists)
struct NzLut {
    alignas(16) uint16_t t[256][8];
    NzLut() {
        for (int m = 0; m < 256; ++m) {
            int k = 0;
            for (int b = 0; b < 8; ++b) t[m][b] = 0;
            for (int b = 0; b < 8; ++b) if (m >> b & 1) t[m][k++] = (uint16_t)b;
        }
    }
};
const NzLut g_nzlut_obj;
#define g_nzlut (g_nzlut_obj.t)
template <class T> struct AlignedAlloc {
    typedef T value_type;
    AlignedAlloc() = default;
    template <class U> AlignedAlloc(const AlignedAlloc<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    bool operator==(const AlignedAlloc&) const { return true; }
    bool operator!=(const AlignedAlloc&) const { return false; }
};
typedef std::vector<float, AlignedAlloc<float>> fvec;
struct Net {
    std::vector<int16_t, AlignedAlloc<int16_t>> ft_wq, ft_bq;  // [768][H], [H] at scale QA
    std::vector<int8_t, AlignedAlloc<int8_t>> l1_wq;           // int8 path: [2H/4 chunks][32 out][4 in]
    std::vector<int16_t, AlignedAlloc<int16_t>> l1_wq16;       // int16 path: [2H/2 chunks][32 out][2 in]
    int QA = 255;
    float QB = 1.f, l1_scale = 1.f;                            // l1_scale = 1/(QA*QB)
    int H = 0;
    fvec ft_w, ft_b, l1_w, l2_wT, l1_b, l2_w, l2_b, l3_w, l3_b;
};
Net g_net;
bool g_loaded = false;

bool read_floats(FILE* f, fvec& v, size_t n) {
    v.resize(n);
    return std::fread(v.data(), sizeof(float), n, f) == n;
}

// int16 add/sub in wrap-around arithmetic (exact mod 2^16; the final accumulator is bounded)
inline void add_row(int16_t* __restrict dst, const int16_t* __restrict row, int H) {
    for (int i = 0; i < H; ++i) dst[i] = (int16_t)(uint16_t)((uint16_t)dst[i] + (uint16_t)row[i]);
}
inline float clamp01(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }

#ifdef NNUE_L1_INT8
// Quantize layer-1 weights at scale qb into chunk layout; false if a weight or a maddubs pair overflows.
bool quantize_l1(const Net& n, float qb, std::vector<int8_t, AlignedAlloc<int8_t>>& out) {
    const int in = 2 * n.H, chunks = in / 4;
    out.assign((size_t)chunks * 128, 0);
    for (int c = 0; c < chunks; ++c)
        for (int o = 0; o < 32; ++o) {
            int q[4];
            for (int k = 0; k < 4; ++k) {
                q[k] = (int)std::lrint(n.l1_w[(size_t)o * in + 4 * c + k] * qb);
                if (q[k] > 127 || q[k] < -127) return false;
                out[((size_t)c * 32 + o) * 4 + k] = (int8_t)q[k];
            }
            if (std::abs(q[0]) + std::abs(q[1]) > 128 || std::abs(q[2]) + std::abs(q[3]) > 128) return false;
        }
    return true;
}
#endif
}  // namespace

bool nnue_load(const char* path) {
    g_loaded = false;
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    char magic[8];
    uint32_t hdr[2];
    Net n;
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "NNUE768\0", 8) == 0 &&
              std::fread(hdr, 4, 2, f) == 2 && hdr[0] == 1 && hdr[1] > 0 && hdr[1] <= NNUE_MAX_H &&
              hdr[1] % 4 == 0;
    if (ok) {
        n.H = (int)hdr[1];
        size_t H = n.H;
        ok = read_floats(f, n.ft_w, 768 * H) && read_floats(f, n.ft_b, H) &&
             read_floats(f, n.l1_w, 32 * 2 * H) && read_floats(f, n.l1_b, 32) &&
             read_floats(f, n.l2_w, 32 * 32) && read_floats(f, n.l2_b, 32) &&
             read_floats(f, n.l3_w, 32) && read_floats(f, n.l3_b, 1);
        char extra;
        if (ok && std::fread(&extra, 1, 1, f) != 0) ok = false;  // trailing bytes: wrong file
    }
    std::fclose(f);
    if (!ok) return false;
    for (float x : n.ft_w) if (!std::isfinite(x)) return false;
    for (float x : n.l1_w) if (!std::isfinite(x)) return false;
    n.l2_wT.resize(32 * 32);
    for (int o = 0; o < 32; ++o)
        for (int i = 0; i < 32; ++i) n.l2_wT[i * 32 + o] = n.l2_w[o * 32 + i];
    {  // feature transformer: QA = 255 unless |bias| + 32 largest |rows| per neuron (+1 rounding each) > 32767
        const int H = n.H;
        double bound = 0;
        std::vector<float> col(768);
        for (int j = 0; j < H; ++j) {
            for (int f2 = 0; f2 < 768; ++f2) col[f2] = std::fabs(n.ft_w[(size_t)f2 * H + j]);
            std::partial_sort(col.begin(), col.begin() + 32, col.end(), std::greater<float>());
            double b = std::fabs(n.ft_b[j]);
            for (int k = 0; k < 32; ++k) b += col[k];
            bound = std::max(bound, b);
        }
#ifdef NNUE_L1_INT8
        int qa = 255;  // uint8 layer-1 inputs
#else
        int qa = 1024;  // int16 layer-1 inputs: use as much of the int16 range as the net allows
#endif
        while (qa > 1 && bound * qa + 33 > 32767.0) --qa;
        if (bound * qa + 33 > 32767.0) return false;  // FT weights too large for int16 accumulators
        n.QA = qa;
        n.ft_wq.resize(n.ft_w.size());
        n.ft_bq.resize(n.ft_b.size());
        for (size_t i = 0; i < n.ft_w.size(); ++i) n.ft_wq[i] = (int16_t)std::lrint(n.ft_w[i] * qa);
        for (size_t i = 0; i < n.ft_b.size(); ++i) n.ft_bq[i] = (int16_t)std::lrint(n.ft_b[i] * qa);
    }
    {  // layer 1: largest QB without int8 / maddubs-pair overflow
        float mw = 1e-12f;
        for (float x : n.l1_w) mw = std::max(mw, std::fabs(x));
#ifdef NNUE_L1_INT8
        float qb = 127.f / mw;
        while (!quantize_l1(n, qb, n.l1_wq)) qb *= 0.995f;
#else
        // |w_q| <= 32767 and 2H inputs * QA * |w_q| < 2^31 (exact int32 sums)
        const float wmax = (float)std::min(32767.0, std::floor(2147483647.0 / (2.0 * n.H * n.QA)) - 1);
        const float qb = wmax / mw;
        const int in = 2 * n.H;
        n.l1_wq16.assign((size_t)in * 32, 0);
        for (int c = 0; c < in / 2; ++c)
            for (int o = 0; o < 32; ++o)
                for (int k = 0; k < 2; ++k)
                    n.l1_wq16[((size_t)c * 32 + o) * 2 + k] = (int16_t)std::lrint(n.l1_w[(size_t)o * in + 2 * c + k] * qb);
#endif
        n.QB = qb;
        n.l1_scale = 1.f / ((float)n.QA * qb);
    }
    g_net = std::move(n);
    g_loaded = true;
    return true;
}

bool nnue_loaded() { return g_loaded; }
int nnue_hidden() { return g_loaded ? g_net.H : 0; }
void nnue_quant_info(float* qa, float* qb) { *qa = (float)g_net.QA; *qb = g_net.QB; }

void nnue_refresh_accumulator(const uint8_t board[64], NNUEAccumulator& acc) {
    const int H = g_net.H;
    std::memcpy(acc.v[0], g_net.ft_bq.data(), H * sizeof(int16_t));
    std::memcpy(acc.v[1], g_net.ft_bq.data(), H * sizeof(int16_t));
    const int16_t* W = g_net.ft_wq.data();
    for (int sq = 0; sq < 64; ++sq) {
        int p = board[sq];
        if (!p) continue;
        add_row(acc.v[0], W + (size_t)nnue_feature(0, p, sq) * H, H);
        add_row(acc.v[1], W + (size_t)nnue_feature(1, p, sq) * H, H);
    }
}

void nnue_add_piece(NNUEAccumulator& acc, int p, int sq) {
    const int H = g_net.H;
    const int16_t* W = g_net.ft_wq.data();
    add_row(acc.v[0], W + (size_t)nnue_feature(0, p, sq) * H, H);
    add_row(acc.v[1], W + (size_t)nnue_feature(1, p, sq) * H, H);
}

void nnue_sub_piece(NNUEAccumulator& acc, int p, int sq) {
    const int H = g_net.H;
    const int16_t* W = g_net.ft_wq.data();
    for (int h = 0; h < 2; ++h) {
        const int16_t* row = W + (size_t)nnue_feature(h, p, sq) * H;
        for (int i = 0; i < H; ++i) acc.v[h][i] = (int16_t)(uint16_t)((uint16_t)acc.v[h][i] - (uint16_t)row[i]);
    }
}

#ifdef NNUE_L1_INT8
static void l1_int8(const NNUEAccumulator& acc, int stm, int32_t* s1) {
    const int H = g_net.H;
    const int QA = g_net.QA;
    const int chunks = 2 * H / 4;
    alignas(64) uint8_t in8[2 * NNUE_MAX_H];
    alignas(64) uint16_t nz[2 * NNUE_MAX_H / 4 + 8];
    const int16_t* a = acc.v[stm];
    const int16_t* b = acc.v[stm ^ 1];
    const int8_t* W1 = g_net.l1_wq.data();
    int nnz = 0;
#ifdef __AVX2__
    if ((H & 31) == 0) {
        // clipped ReLU to uint8 [0, QA], perspective order [stm, nstm]
        const __m256i qa = _mm256_set1_epi16((short)QA);
        for (int h = 0; h < 2; ++h) {
            const int16_t* src = h ? b : a;
            for (int i = 0; i < H; i += 32) {
                __m256i x = _mm256_min_epi16(_mm256_load_si256((const __m256i*)(src + i)), qa);
                __m256i y = _mm256_min_epi16(_mm256_load_si256((const __m256i*)(src + i + 16)), qa);
                __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(x, y), 0xD8);  // negatives -> 0
                _mm256_store_si256((__m256i*)(in8 + h * H + i), p);
            }
        }
        // indices of non-zero 4-byte chunks
        const int32_t* in32 = (const int32_t*)in8;
        const __m256i zero = _mm256_setzero_si256();
        for (int c = 0; c < chunks; c += 8) {
            __m256i v = _mm256_load_si256((const __m256i*)(in32 + c));
            unsigned m = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) ^ 0xFFu;
            __m128i idx = _mm_add_epi16(_mm_set1_epi16((short)c), _mm_load_si128((const __m128i*)g_nzlut[m]));
            _mm_storeu_si128((__m128i*)(nz + nnz), idx);
            nnz += __builtin_popcount(m);
        }
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i r0 = zero, r1 = zero, r2 = zero, r3 = zero;
        for (int k = 0; k < nnz; ++k) {
            const int c = nz[k];
            const __m256i x = _mm256_set1_epi32(in32[c]);
            const __m256i* w = (const __m256i*)(W1 + (size_t)c * 128);
            r0 = _mm256_add_epi32(r0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(w + 0)), ones));
            r1 = _mm256_add_epi32(r1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(w + 1)), ones));
            r2 = _mm256_add_epi32(r2, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(w + 2)), ones));
            r3 = _mm256_add_epi32(r3, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(w + 3)), ones));
        }
        _mm256_storeu_si256((__m256i*)(s1 + 0), r0);
        _mm256_storeu_si256((__m256i*)(s1 + 8), r1);
        _mm256_storeu_si256((__m256i*)(s1 + 16), r2);
        _mm256_storeu_si256((__m256i*)(s1 + 24), r3);
    } else
#endif
    {
        for (int i = 0; i < 2 * H; ++i) {
            int v = i < H ? a[i] : b[i - H];
            in8[i] = (uint8_t)(v < 0 ? 0 : (v > QA ? QA : v));
        }
        for (int o = 0; o < 32; ++o) s1[o] = 0;
        for (int c = 0; c < chunks; ++c) {
            const uint8_t* x = in8 + 4 * c;
            if (!(x[0] | x[1] | x[2] | x[3])) continue;
            const int8_t* w = W1 + (size_t)c * 128;
            for (int o = 0; o < 32; ++o)
                s1[o] += x[0] * w[4 * o] + x[1] * w[4 * o + 1] + x[2] * w[4 * o + 2] + x[3] * w[4 * o + 3];
        }
    }
    (void)nnz;
}
#endif

static void l1_int16(const NNUEAccumulator& acc, int stm, int32_t* s1) {
    const int H = g_net.H;
    const int16_t QA = (int16_t)g_net.QA;
    alignas(64) int16_t in16[2 * NNUE_MAX_H];
    alignas(64) uint16_t nz[NNUE_MAX_H + 8];
    (void)nz;
    const int16_t* a = acc.v[stm];
    const int16_t* b = acc.v[stm ^ 1];
    const int16_t* W1 = g_net.l1_wq16.data();
#ifdef __AVX2__
    if ((H & 15) == 0) {
        // clipped ReLU [0, QA] as int16, perspective order [stm, nstm]
        const __m256i qa = _mm256_set1_epi16(QA), zero = _mm256_setzero_si256();
        for (int h = 0; h < 2; ++h) {
            const int16_t* src = h ? b : a;
            for (int i = 0; i < H; i += 16) {
                __m256i x = _mm256_load_si256((const __m256i*)(src + i));
                _mm256_store_si256((__m256i*)(in16 + h * H + i), _mm256_max_epi16(_mm256_min_epi16(x, qa), zero));
            }
        }
        // indices of non-zero 2-input chunks (one int32 each)
        const int32_t* in32 = (const int32_t*)in16;
        int nnz = 0;
        for (int c = 0; c < H; c += 8) {
            __m256i v = _mm256_load_si256((const __m256i*)(in32 + c));
            unsigned m = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) ^ 0xFFu;
            __m128i idx = _mm_add_epi16(_mm_set1_epi16((short)c), _mm_load_si128((const __m128i*)g_nzlut[m]));
            _mm_storeu_si128((__m128i*)(nz + nnz), idx);
            nnz += __builtin_popcount(m);
        }
        __m256i r0 = zero, r1 = zero, r2 = zero, r3 = zero;
        for (int k = 0; k < nnz; ++k) {
            const int c = nz[k];
            const __m256i x = _mm256_set1_epi32(in32[c]);
            const __m256i* w = (const __m256i*)(W1 + (size_t)c * 64);
            r0 = _mm256_add_epi32(r0, _mm256_madd_epi16(x, _mm256_load_si256(w + 0)));
            r1 = _mm256_add_epi32(r1, _mm256_madd_epi16(x, _mm256_load_si256(w + 1)));
            r2 = _mm256_add_epi32(r2, _mm256_madd_epi16(x, _mm256_load_si256(w + 2)));
            r3 = _mm256_add_epi32(r3, _mm256_madd_epi16(x, _mm256_load_si256(w + 3)));
        }
        _mm256_storeu_si256((__m256i*)(s1 + 0), r0);
        _mm256_storeu_si256((__m256i*)(s1 + 8), r1);
        _mm256_storeu_si256((__m256i*)(s1 + 16), r2);
        _mm256_storeu_si256((__m256i*)(s1 + 24), r3);
        return;
    }
#endif
    for (int i = 0; i < 2 * H; ++i) {
        int v = i < H ? a[i] : b[i - H];
        in16[i] = (int16_t)(v < 0 ? 0 : (v > QA ? QA : v));
    }
    for (int o = 0; o < 32; ++o) s1[o] = 0;
    for (int c = 0; c < H; ++c) {
        const int16_t* x = in16 + 2 * c;
        if (!(x[0] | x[1])) continue;
        const int16_t* w = W1 + (size_t)c * 64;
        for (int o = 0; o < 32; ++o) s1[o] += x[0] * w[2 * o] + x[1] * w[2 * o + 1];
    }
}

float nnue_forward_raw(const NNUEAccumulator& acc, int stm) {
    alignas(64) int32_t s1[32];
#ifdef NNUE_L1_INT8
    l1_int8(acc, stm, s1);
#else
    l1_int16(acc, stm, s1);
#endif
    alignas(64) float h1[32], h2[32], acc2[32];
    const float sc = g_net.l1_scale;
    for (int o = 0; o < 32; ++o) h1[o] = clamp01((float)s1[o] * sc + g_net.l1_b[o]);
    // layer 2 as 32 independent accumulators (transposed weights): vectorizes, no serial FMA chain
    for (int o = 0; o < 32; ++o) acc2[o] = g_net.l2_b[o];
    for (int i = 0; i < 32; ++i) {
        const float x = h1[i];
        const float* w = g_net.l2_wT.data() + i * 32;
        for (int o = 0; o < 32; ++o) acc2[o] += w[o] * x;
    }
    for (int o = 0; o < 32; ++o) h2[o] = clamp01(acc2[o]);
    float y = g_net.l3_b[0];
    for (int i = 0; i < 32; ++i) y += g_net.l3_w[i] * h2[i];
    return y;
}

int nnue_forward(const NNUEAccumulator& acc, int stm) {
    float cp = std::nearbyint(nnue_forward_raw(acc, stm) * 400.0f);
    if (!(cp == cp)) return 0;  // NaN guard
    if (cp > 20000.f) cp = 20000.f;
    if (cp < -20000.f) cp = -20000.f;
    return (int)cp;
}

int nnue_evaluate(const uint8_t board[64], int stm) {
    if (!g_loaded) return 0;
    NNUEAccumulator acc;
    nnue_refresh_accumulator(board, acc);
    return nnue_forward(acc, stm);
}

// Unquantized dense float forward pass (the trainer's semantics), for accuracy tests.
float nnue_evaluate_float_raw(const uint8_t board[64], int stm) {
    if (!g_loaded) return 0.f;
    const Net& n = g_net;
    const int H = n.H;
    std::vector<double> acc(2 * (size_t)H);
    for (int h = 0; h < 2; ++h) {
        const int persp = h == 0 ? stm : stm ^ 1;
        for (int i = 0; i < H; ++i) acc[(size_t)h * H + i] = n.ft_b[i];
        for (int sq = 0; sq < 64; ++sq)
            if (board[sq]) {
                const float* row = n.ft_w.data() + (size_t)nnue_feature(persp, board[sq], sq) * H;
                for (int i = 0; i < H; ++i) acc[(size_t)h * H + i] += row[i];
            }
    }
    float h1[32], h2[32];
    for (int o = 0; o < 32; ++o) {
        double s = n.l1_b[o];
        for (int i = 0; i < 2 * H; ++i) s += (double)n.l1_w[(size_t)o * 2 * H + i] * clamp01((float)acc[i]);
        h1[o] = clamp01((float)s);
    }
    for (int o = 0; o < 32; ++o) {
        double s = n.l2_b[o];
        for (int i = 0; i < 32; ++i) s += (double)n.l2_w[o * 32 + i] * h1[i];
        h2[o] = clamp01((float)s);
    }
    double y = n.l3_b[0];
    for (int i = 0; i < 32; ++i) y += (double)n.l3_w[i] * h2[i];
    return (float)y;
}

// Incremental update: dst = src + rows(new pieces) - rows(old pieces), computed from the square-wise
// difference between the board src was built for (oldsq) and the current board (newsq). Handles any
// move kind (castling, ep, promotion, null) because it only looks at the boards. Returns #changes.
int nnue_board_diff(const uint8_t oldsq[64], const uint8_t newsq[64]) {
    int n = 0;
    for (int s = 0; s < 64; ++s) n += oldsq[s] != newsq[s];
    return n;
}

void nnue_update_from(const NNUEAccumulator& src, const uint8_t oldsq[64], const uint8_t newsq[64],
                      NNUEAccumulator& dst) {
    const int H = g_net.H;
    const int16_t* W = g_net.ft_wq.data();
    const int16_t* add[2][32];
    const int16_t* sub[2][32];
    int na = 0, ns = 0;
    for (int s = 0; s < 64; ++s) {
        int o = oldsq[s], n = newsq[s];
        if (o == n) continue;
        if (o && ns < 32) {
            sub[0][ns] = W + (size_t)nnue_feature(0, o, s) * H;
            sub[1][ns] = W + (size_t)nnue_feature(1, o, s) * H;
            ++ns;
        }
        if (n && na < 32) {
            add[0][na] = W + (size_t)nnue_feature(0, n, s) * H;
            add[1][na] = W + (size_t)nnue_feature(1, n, s) * H;
            ++na;
        }
    }
    for (int p = 0; p < 2; ++p) {
        const int16_t* a = src.v[p];
        int16_t* d = dst.v[p];
        int i = 0;
#ifdef __AVX2__
        // fused single pass over H; 8 ymm registers (128 int16) per block
        for (; i + 128 <= H; i += 128) {
            __m256i r[8];
            for (int j = 0; j < 8; ++j) r[j] = _mm256_load_si256((const __m256i*)(a + i + 16 * j));
            for (int k = 0; k < ns; ++k) {
                const int16_t* w = sub[p][k] + i;
                for (int j = 0; j < 8; ++j) r[j] = _mm256_sub_epi16(r[j], _mm256_loadu_si256((const __m256i*)(w + 16 * j)));
            }
            for (int k = 0; k < na; ++k) {
                const int16_t* w = add[p][k] + i;
                for (int j = 0; j < 8; ++j) r[j] = _mm256_add_epi16(r[j], _mm256_loadu_si256((const __m256i*)(w + 16 * j)));
            }
            for (int j = 0; j < 8; ++j) _mm256_store_si256((__m256i*)(d + i + 16 * j), r[j]);
        }
#endif
        for (; i < H; ++i) {
            uint16_t x = (uint16_t)a[i];
            for (int k = 0; k < ns; ++k) x = (uint16_t)(x - (uint16_t)sub[p][k][i]);
            for (int k = 0; k < na; ++k) x = (uint16_t)(x + (uint16_t)add[p][k][i]);
            d[i] = (int16_t)x;
        }
    }
}
