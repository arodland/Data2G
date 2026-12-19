// The runtime comparison's hand-written contender: the nets of make_models.py (.bin) in plain C++, NHWC, OpenMP over
// rows. Full and 1x1 convolutions: a 4-pixel x 8-channel indirect kernel (NEON by-element FMA); depthwise: per
// channel vector. g++ -O3 -fopenmp -std=c++20 bench.cpp -o bench; ./bench THREADS REPS DIR NET...
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <omp.h>
#include <string>
#include <vector>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#ifdef PATCH22
constexpr int T = 250, K = 24, NI = 64, NO = 12;
#else
constexpr int T = 499, K = 48, NI = 16, NO = 3;
#endif
using V = std::vector<float>;
struct Conv {
    int groups, co, ci, k, d0, d1;
    V w, b;  // w packed: full [panel of 8][tap][ci][8]; depthwise [tap][c]
    void pack(const V& o, const V& bias) {
        b.assign((co + 7) / 8 * 8, 0.f);
        std::copy(bias.begin(), bias.end(), b.begin());
        const int taps = k * k;
        if (groups > 1) {
            w.resize(taps * co);
            for (int c = 0; c < co; ++c) for (int t = 0; t < taps; ++t) w[t * co + c] = o[c * taps + t];
            return;
        }
        w.assign(size_t(co + 7) / 8 * 8 * taps * ci, 0.f);
        for (int c = 0; c < co; ++c) for (int i = 0; i < ci; ++i) for (int t = 0; t < taps; ++t)
            w[((size_t(c / 8) * taps + t) * ci + i) * 8 + c % 8] = o[(c * ci + i) * taps + t];
    }
    void run(const float* x, float* y, bool relu, const float* zero) const {  // relu: of the input, on the fly: no (done before)
        (void)relu;
        const int r = k / 2, taps = k * k;
#pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            std::vector<const float*> in(size_t(taps) * 4);
            for (int p = 0; p < K; p += 4) {
                const int np = std::min(4, K - p);
                for (int q = 0; q < 4; ++q) for (int a = 0; a < k; ++a) for (int c = 0; c < k; ++c) {
                    const int tt = t + (a - r) * d0, kk = p + std::min(q, np - 1) + (c - r) * d1;
                    in[(a * k + c) * 4 + q] = tt < 0 || tt >= T || kk < 0 || kk >= K ? zero : x + (size_t(tt) * K + kk) * ci * groups;
                }
                float* o = y + (size_t(t) * K + p) * co;
                if (groups > 1) {
                    for (int q = 0; q < np; ++q) dw(in.data(), q, o + size_t(q) * co);
                    continue;
                }
                for (int c0 = 0; c0 < co; c0 += 8) panel(in.data(), taps, c0, np, o);
            }
        }
    }
    void dw(const float* const* in, int q, float* o) const {
        const int taps = k * k;
#ifdef __aarch64__
        for (int c = 0; c + 8 <= co; c += 8) {
            float32x4_t a = vld1q_f32(&b[c]), d = vld1q_f32(&b[c + 4]);
            for (int t = 0; t < taps; ++t) {
                a = vfmaq_f32(a, vld1q_f32(in[t * 4 + q] + c), vld1q_f32(&w[size_t(t) * co + c]));
                d = vfmaq_f32(d, vld1q_f32(in[t * 4 + q] + c + 4), vld1q_f32(&w[size_t(t) * co + c + 4]));
            }
            vst1q_f32(o + c, a); vst1q_f32(o + c + 4, d);
        }
#else
        for (int c = 0; c < co; ++c) { float s = b[c]; for (int t = 0; t < taps; ++t) s += in[t * 4 + q][c] * w[size_t(t) * co + c]; o[c] = s; }
#endif
    }
    void panel(const float* const* in, int taps, int c0, int np, float* o) const {
        const float* W = &w[size_t(c0 / 8) * taps * ci * 8];
        alignas(32) float s[4][8];
#ifdef __aarch64__
        float32x4_t a0 = vld1q_f32(&b[c0]), b0 = vld1q_f32(&b[c0 + 4]), a1 = a0, b1 = b0, a2 = a0, b2 = b0, a3 = a0, b3 = b0;
        for (int t = 0; t < taps; ++t) {
            const float *i0 = in[t * 4], *i1 = in[t * 4 + 1], *i2 = in[t * 4 + 2], *i3 = in[t * 4 + 3];
            for (int i = 0; i < ci; i += 4) {  // ci a multiple of 4 (12, 16, 24, 32, 64)
                const float32x4_t x0 = vld1q_f32(i0 + i), x1 = vld1q_f32(i1 + i), x2 = vld1q_f32(i2 + i), x3 = vld1q_f32(i3 + i);
#define L(l) { const float32x4_t u = vld1q_f32(W), v = vld1q_f32(W + 4); W += 8; \
    a0 = vfmaq_laneq_f32(a0, u, x0, l); b0 = vfmaq_laneq_f32(b0, v, x0, l); a1 = vfmaq_laneq_f32(a1, u, x1, l); \
    b1 = vfmaq_laneq_f32(b1, v, x1, l); a2 = vfmaq_laneq_f32(a2, u, x2, l); b2 = vfmaq_laneq_f32(b2, v, x2, l); \
    a3 = vfmaq_laneq_f32(a3, u, x3, l); b3 = vfmaq_laneq_f32(b3, v, x3, l); }
                L(0) L(1) L(2) L(3)
#undef L
            }
        }
        vst1q_f32(s[0], a0); vst1q_f32(s[0] + 4, b0); vst1q_f32(s[1], a1); vst1q_f32(s[1] + 4, b1);
        vst1q_f32(s[2], a2); vst1q_f32(s[2] + 4, b2); vst1q_f32(s[3], a3); vst1q_f32(s[3] + 4, b3);
#else
        typedef float v8 __attribute__((vector_size(32)));
        v8 a[4], u; for (auto& z : a) std::memcpy(&z, &b[c0], 32);
        for (int t = 0; t < taps; ++t) for (int i = 0; i < ci; ++i, W += 8) {
            std::memcpy(&u, W, 32);
            for (int q = 0; q < 4; ++q) a[q] += u * in[t * 4 + q][i];
        }
        std::memcpy(s, a, sizeof s);
#endif
        for (int q = 0; q < np; ++q) std::memcpy(o + size_t(q) * co + c0, s[q], 4 * size_t(std::min(8, co - c0)));
    }
};
V npy(const std::string& p, size_t n) {
    std::ifstream f(p, std::ios::binary | std::ios::ate); const auto sz = size_t(f.tellg()); V v(n);
    f.seekg(std::streamoff(sz - 4 * n)); f.read(reinterpret_cast<char*>(v.data()), std::streamsize(4 * n)); return v;
}
int main(int argc, char** argv) {
    const int th = std::atoi(argv[1]), reps = std::atoi(argv[2]); const std::string dir = argv[3]; omp_set_num_threads(th);
    const V xc = npy(dir + "/x.npy", size_t(NI) * T * K); V x(xc.size());
    for (int c = 0; c < NI; ++c) for (int i = 0; i < T * K; ++i) x[size_t(i) * NI + c] = xc[size_t(c) * T * K + i];
    const V zero(256, 0.f);
    for (int a = 4; a < argc; ++a) {
        const std::string n = argv[a]; std::ifstream f(dir + "/" + n + ".bin", std::ios::binary);
        int h[4]; f.read(reinterpret_cast<char*>(h), 16); std::vector<Conv> cs(h[3]);
        for (auto& c : cs) { int g[4]; f.read(reinterpret_cast<char*>(g), 16); c.groups = g[0]; c.co = g[1]; c.ci = g[2]; c.k = g[3] & 255; c.d0 = g[3] >> 8 & 255; c.d1 = g[3] >> 16;
            V o(size_t(g[1]) * g[2] * c.k * c.k), b(g[1]); f.read(reinterpret_cast<char*>(o.data()), std::streamsize(4 * o.size()));
            f.read(reinterpret_cast<char*>(b.data()), 4 * g[1]); c.pack(o, b); }
        const size_t C = size_t(h[0]), px = size_t(T) * K; V z(px * C), r(px * C), u(px * C), v(px * C), y(px * NO); const int per = h[2] ? 2 : 1;
        const auto relu = [&](const V& p, V& q) {
#pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) for (size_t i = size_t(t) * K * C; i < size_t(t + 1) * K * C; ++i) q[i] = std::max(p[i], 0.f); };
        std::vector<double> ms;
        for (int rep = 0; rep < reps + 1; ++rep) {
            const auto t0 = std::chrono::steady_clock::now(); size_t k = 0; cs[k++].run(x.data(), z.data(), false, zero.data());
            const auto layer = [&](const V& in, V& out) { if (per == 2) { cs[k++].run(in.data(), v.data(), false, zero.data()); cs[k++].run(v.data(), out.data(), false, zero.data()); }
                                                          else cs[k++].run(in.data(), out.data(), false, zero.data()); };
            for (int b = 0; b < h[1]; ++b) { relu(z, r); layer(r, u); relu(u, r); layer(r, u);
#pragma omp parallel for schedule(static)
                for (int t = 0; t < T; ++t) for (size_t i = size_t(t) * K * C; i < size_t(t + 1) * K * C; ++i) z[i] += u[i]; }
            cs[k].run(z.data(), y.data(), false, zero.data());
            if (rep) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
        const V want = npy(dir + "/" + n + ".y.npy", px * NO); double e = 0, m = 0;
        for (int c = 0; c < NO; ++c) for (size_t i = 0; i < px; ++i) { e = std::max(e, double(std::fabs(y[i * NO + c] - want[c * px + i]))); m = std::max(m, double(std::fabs(want[c * px + i]))); }
        std::sort(ms.begin(), ms.end()); std::printf("hand float %s t%d p50 %.1f max %.1f ms err %.1e\n", n.c_str(), th, ms[ms.size() / 2], ms.back(), e / m); std::fflush(stdout);
    }
}
