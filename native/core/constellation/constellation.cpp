#include "constellation/constellation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include "dsp/dsp.hpp"
#include "util/pool.hpp"
#include "util/simd.hpp"

namespace data2g::constellation {

namespace {

// numpy's pairwise sum, so per-axis LLRs sum in the reference's order.
double np_sum(const double* a, int n) { return dsp::pairwise_sum(std::span<const double>(a, static_cast<std::size_t>(n))); }

// numpy's complex multiply on FMA hardware (its SIMD loop; measured on
// numpy 2.5, AVX-512): both parts rounded through one fma. Matching it makes
// products bitwise equal to the reference there. a conj(b) is mul(a, conj(b)).
cd mul(cd a, cd b) {
    return {std::fma(a.real(), b.real(), -(a.imag() * b.imag())), std::fma(a.real(), b.imag(), a.imag() * b.real())};
}

bool gray_square(const Constellation& c) { return c.name.starts_with("gray-qam"); }

// Gray QPSK: each bit rides one axis, so the exact LLR is linear.
void llr_qpsk(std::span<const cd> y, std::span<const cd> h, std::span<const double> var, double* out) {
    const double s0 = -2 * std::sqrt(2.0);
    for (std::size_t i = 0; i < y.size(); ++i) {
        const cd p = mul(y[i], std::conj(h[i]));
        const double s = s0 / var[i];
        out[2 * i] = p.real() * s;
        out[2 * i + 1] = p.imag() * s;
    }
}

// Gray square QAM, one axis at a time: the first m/2 bits ride I, the rest
// Q, so each bit's LLR needs only its axis's 2^(m/2) levels.
void llr_square(std::span<const cd> y, std::span<const cd> h, std::span<const double> var, const Constellation& c,
                double* out) {
    const int k = c.m / 2, n = 1 << k;
    constexpr double ninf = -std::numeric_limits<double>::infinity();
    std::array<double, 16> amp{}, d{}, e{};
    for (int l = 0; l < n; ++l) amp[l] = c.points[std::size_t(l) << k].real();
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double ah = std::hypot(h[i].real(), h[i].imag()), g2 = ah * ah, w = g2 / var[i];  // numpy's abs
        double zr = 0, zi = 0;
        if (g2 > 0) {  // y conj(h) / g2, as numpy divides complex by complex (Smith)
            const cd p = mul(y[i], std::conj(h[i]));
            const double pr = p.real(), pi = p.imag();
            const double rat = 0.0 / g2, scl = 1.0 / (g2 + 0.0 * rat);
            zr = (pr + pi * rat) * scl;
            zi = (pi - pr * rat) * scl;
        }
        double* o = out + std::size_t(i) * c.m;
        for (const double t : {zr, zi}) {
            for (int l = 0; l < n; ++l) d[l] = -w * ((t - amp[l]) * (t - amp[l]));
            for (int j = 0; j < k; ++j) {
                double lse[2];
                for (int b = 0; b < 2; ++b) {
                    double mx = ninf;
                    for (int l = 0; l < n; ++l)
                        if ((l >> (k - 1 - j) & 1) == b) mx = std::max(mx, d[l]);
                    for (int l = 0; l < n; ++l) e[l] = (l >> (k - 1 - j) & 1) == b ? std::exp(d[l] - mx) : 0.0;
                    lse[b] = mx + std::log(np_sum(e.data(), n));
                }
                *o++ = lse[0] - lse[1];
            }
        }
    }
}

#ifdef DATA2G_HAVE_SIMD_CLONES
// exp(v[i]) in place for v[i] <= 0, branch-free so it vectorizes (std::exp does not): 2^k exp(r), |r| <= ln2 / 2,
// Taylor to r^11 (relative error < 1e-14). Scaled by 2^(k + 64), then 2^-64, so a result below 2^-1022 rounds to
// a subnormal as libm's does: those terms count when the rest of a half's sum sits just above llr_general's
// 1e-300 floor. Clamped at -746, which rounds to 0 as exp does; NaN passes through. Only with the AVX2 and
// AVX-512 clones: per 256-point symbol 2.4x and 5.3x std::exp, SSE2 even, and slower than glibc's on a Pi 4's
// NEON, vectorized or not (7.5 against 3.6-5.9 us).
DATA2G_SIMD_CLONES void exp_nonpos(double* __restrict v, std::size_t n) {
    constexpr double LN2 = 0x1.62e42fefa39efp-1;
    constexpr double LN2_HI = 0x1.62e42fee00000p-1, LN2_LO = 0x1.a39ef35793c76p-33;
    constexpr double SHIFTER = 0x1.8p52;  // adding it rounds to an integer, held in the low bits
    for (std::size_t i = 0; i < n; ++i) {
        const double x = v[i] < -746.0 ? -746.0 : v[i];  // NaN stays NaN; std::max became a branch
        const double m = x * (1.0 / LN2) + SHIFTER;
        const double k = m - SHIFTER;
        const double r = (x - k * LN2_HI) - k * LN2_LO;
        const double p = 1 + r * (1 + r * (1. / 2 + r * (1. / 6 + r * (1. / 24 + r * (1. / 120 + r * (1. / 720 +
                         r * (1. / 5040 + r * (1. / 40320 + r * (1. / 362880 + r * (1. / 3628800 + r * (1. / 39916800)))))))))));
        v[i] = std::bit_cast<double>((std::bit_cast<std::uint64_t>(m) << 52) + (std::uint64_t{1023 + 64} << 52)) * p *
               0x1p-64;
    }
}
#endif

// Equalized squared distances: d[p] = scale * ((zr - xr[p])^2 + (zi - xi[p])^2) and returns max(d).
DATA2G_SIMD_CLONES double dist_general(double zr, double zi, double scale, const double* __restrict xr,
                                       const double* __restrict xi, double* __restrict d, std::size_t M) {
    double mx = -std::numeric_limits<double>::infinity();
    for (std::size_t p = 0; p < M; ++p) {
        const double dr = zr - xr[p], di = zi - xi[p];
        const double v = scale * (dr * dr + di * di);
        d[p] = v;
        mx = v > mx ? v : mx;
    }
    return mx;
}

std::atomic<bool> exact_llr{std::getenv("DATA2G_EXACT_LLR") != nullptr};

void llr_general(std::span<const cd> y, std::span<const cd> h, std::span<const double> var, const Constellation& c,
                 double* out) {
    const std::size_t M = c.points.size();
#ifndef DATA2G_HAVE_SIMD_CLONES
    if (!exact_llr.load(std::memory_order_relaxed) && M <= 256) {
        // 8-lane transposed float32 demapper (aarch64 NEON: 2.2x faster on 256-pt OFDM, #659).
        constexpr int LANES = 8;
        std::vector<float> xr(M), xi(M);
        for (std::size_t p = 0; p < M; ++p) {
            xr[p] = static_cast<float>(c.points[p].real());
            xi[p] = static_cast<float>(c.points[p].imag());
        }
        float d[256][LANES], zr[LANES], zi[LANES], sc[LANES], mx[LANES];
        bool dead[LANES];
        const std::size_t N = y.size();
        for (std::size_t i = 0; i < N; i += LANES) {
            const int here = static_cast<int>(std::min<std::size_t>(LANES, N - i));
            for (int k = 0; k < LANES; ++k) {
                const std::size_t idx = i + static_cast<std::size_t>(std::min(k, here - 1));
                const double hr = h[idx].real(), hi = h[idx].imag(), h2 = hr * hr + hi * hi;
                dead[k] = !(h2 > 0.0);
                if (dead[k]) {
                    zr[k] = zi[k] = sc[k] = 0.0f;
                } else {
                    const double inv_h2 = 1.0 / h2;
                    const double yr = y[idx].real(), yi = y[idx].imag();
                    zr[k] = static_cast<float>((yr * hr + yi * hi) * inv_h2);
                    zi[k] = static_cast<float>((yi * hr - yr * hi) * inv_h2);
                    sc[k] = static_cast<float>(-h2 / var[idx]);
                }
                mx[k] = -1e30f;
            }
            for (std::size_t p = 0; p < M; ++p) {
                const float px = xr[p], py = xi[p];
                for (int k = 0; k < LANES; ++k) {
                    const float dr = zr[k] - px, di = zi[k] - py;
                    const float v = sc[k] * (dr * dr + di * di);
                    d[p][k] = v;
                    mx[k] = simd::pick(v > mx[k], v, mx[k]);
                }
            }
            for (std::size_t p = 0; p < M; ++p) {
                for (int k = 0; k < LANES; ++k) {
                    float x = d[p][k] - mx[k];
                    x = simd::pick(x < -80.0f, -80.0f, x);
                    const float yv = x * 1.44269504f;
                    const int ki = static_cast<int>(yv + 128.5f);
                    const float f = (yv - static_cast<float>(ki - 128)) * 0.693147181f;
                    const float poly = 1.0f + f * (1.0f + f * (0.5f + f * (0.166666667f + f * (0.0416666667f + f * 0.00833333333f))));
                    d[p][k] = poly * std::bit_cast<float>((ki - 1) << 23);
                }
            }
            for (int j = c.m - 1, half = static_cast<int>(M / 2); j >= 0; --j, half /= 2) {
                float s0[LANES] = {}, s1[LANES] = {};
                for (int p = 0; p < half; ++p)
                    for (int k = 0; k < LANES; ++k) {
                        const float lo = d[2 * p][k], hi = d[2 * p + 1][k];
                        s0[k] += lo;
                        s1[k] += hi;
                        d[p][k] = lo + hi;
                    }
                for (int k = 0; k < here; ++k)
                    out[(i + static_cast<std::size_t>(k)) * c.m + j] =
                        dead[k] ? 0.0
                                : (std::log(std::max(static_cast<double>(s0[k]), 1e-35)) -
                                   std::log(std::max(static_cast<double>(s1[k]), 1e-35)));
            }
        }
        return;
    }
#endif
    // Split constellation points once so the inner distance loop vectorizes cleanly without std::fma PLT calls.
    std::vector<double> xr(M), xi(M), d(M), ping(M), pong(M), s0(c.m), s1(c.m);
    for (std::size_t p = 0; p < M; ++p) {
        xr[p] = c.points[p].real();
        xi[p] = c.points[p].imag();
    }
    // The sums over the points whose bit j is 0 / 1, from a tree of partial sums: each pass pairs
    // neighbouring entries (labels differing in their last remaining bit), so the even and odd entries
    // summed on the way are bit j's two halves, 2 M adds in all instead of M c.m data-dependent ones.
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double hr = h[i].real(), hi = h[i].imag();
        const double h2 = hr * hr + hi * hi;
        double* o = out + i * c.m;
        if (!(h2 > 0.0)) {  // dead carrier (h == 0): every point has identical distance -> LLR = 0
            std::fill_n(o, static_cast<std::size_t>(c.m), 0.0);
            continue;
        }
        const double inv_h2 = 1.0 / h2;
        const double yr = y[i].real(), yi = y[i].imag();
        const double zr = (yr * hr + yi * hi) * inv_h2;
        const double zi = (yi * hr - yr * hi) * inv_h2;
        const double mx = dist_general(zr, zi, -h2 / var[i], xr.data(), xi.data(), d.data(), M);
#ifdef DATA2G_HAVE_SIMD_CLONES
        for (std::size_t p = 0; p < M; ++p) ping[p] = d[p] - mx;
        exp_nonpos(ping.data(), M);
#else
        for (std::size_t p = 0; p < M; ++p) ping[p] = std::exp(d[p] - mx);
#endif
        double *a = ping.data(), *b = pong.data();
        std::size_t n = M;
        for (int j = c.m - 1; j >= 0; --j) {
            double zeros = 0.0, ones = 0.0;
            for (std::size_t q = 0; q < n; q += 2) {
                b[q / 2] = a[q] + a[q + 1];
                zeros += a[q];
                ones += a[q + 1];
            }
            s0[j] = zeros;
            s1[j] = ones;
            n /= 2;
            std::swap(a, b);
        }
        // A half underflowing (|LLR| > ~690) is floored, as in the reference.
        for (int j = 0; j < c.m; ++j) o[j] = std::log(std::max(s0[j], 1e-300)) - std::log(std::max(s1[j], 1e-300));
    }
}

}  // namespace

bool set_exact_llr(bool exact) { return exact_llr.exchange(exact); }

const Constellation* find(std::string_view name) {
    for (const auto& c : tables::CONSTELLATIONS)
        if (c.name == name) return &c;
    return nullptr;
}

std::vector<cd> modulate(std::span<const std::uint8_t> bits, const Constellation& c) {
    if (bits.size() % c.m) throw std::invalid_argument("bit count is not a multiple of bits per symbol");
    std::vector<cd> out(bits.size() / c.m);
    for (std::size_t s = 0; s < out.size(); ++s) {
        std::size_t idx = 0;
        for (int j = 0; j < c.m; ++j) {
            const auto b = bits[s * c.m + j];
            if (b > 1) throw std::invalid_argument("bits must be 0 or 1");
            idx = idx << 1 | b;
        }
        out[s] = c.points[idx];
    }
    return out;
}

std::vector<double> llr(std::span<const cd> y, std::span<const cd> h, std::span<const double> var,
                        const Constellation& c) {
    if (h.size() != y.size() || var.size() != y.size()) throw std::invalid_argument("y, h, var sizes differ");
    std::vector<double> out(y.size() * c.m);
    // Symbols are independent: chunks on the pool, the same bits for any pool size. A burst's 256-point
    // soft bits were a third of its decode on one core.
    constexpr std::size_t CHUNK = 512;
    pool::parallel_for((y.size() + CHUNK - 1) / CHUNK, [&](std::size_t k) {
        const std::size_t lo = k * CHUNK, n = std::min(CHUNK, y.size() - lo);
        const auto ys = y.subspan(lo, n), hs = h.subspan(lo, n);
        const auto vs = var.subspan(lo, n);
        double* o = out.data() + lo * static_cast<std::size_t>(c.m);
        if (gray_square(c) && c.m == 2)
            llr_qpsk(ys, hs, vs, o);
        else if (gray_square(c) && c.m <= 8)
            llr_square(ys, hs, vs, c, o);
        else
            llr_general(ys, hs, vs, c, o);
    });
    return out;
}

std::vector<cd> ace_project(std::span<const cd> got, std::span<const cd> want, std::span<const cd> dirs) {
    if (want.size() != got.size() || dirs.size() != 2 * got.size())
        throw std::invalid_argument("ace_project: got, want, dirs sizes differ");
    std::vector<cd> out(got.size());
    for (std::size_t n = 0; n < got.size(); ++n) {
        const cd e = got[n] - want[n];
        const cd r1 = dirs[2 * n], r2 = dirs[2 * n + 1];
        const double d1 = mul(e, std::conj(r1)).real();
        const double c1 = d1 * (d1 > 0);
        const double d2 = mul(e, std::conj(r2)).real();
        const double c2 = d2 * (d2 > 0);
        const cd ray = (c1 >= c2) ? cd{r1.real() * c1, r1.imag() * c1} : cd{r2.real() * c2, r2.imag() * c2};
        const double sin_t = mul(std::conj(r1), r2).imag();
        const bool has_2d = sin_t > 1e-6;
        if (has_2d) {
            const double a1 = mul(std::conj(e), r2).imag() / sin_t;
            const double a2 = mul(std::conj(r1), e).imag() / sin_t;
            if (a1 >= 0 && a2 >= 0) {
                out[n] = want[n] + e;
                continue;
            }
        }
        out[n] = want[n] + ray;
    }
    return out;
}

}  // namespace data2g::constellation
