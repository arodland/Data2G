#include "singlecarrier/singlecarrier.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

#include "config/config.hpp"
#include "constellation/constellation.hpp"
#include "dsp/dsp.hpp"
#include "dsp/fft.hpp"
#include "front/front.hpp"
#include "util/linalg.hpp"
#include "util/pool.hpp"
#include "util/simd.hpp"
#include "waveform/dsp.hpp"

namespace data2g::singlecarrier {
namespace {

using cd = std::complex<double>;
constexpr double PI = std::numbers::pi;
constexpr double FS = config::FS;
constexpr double DELAY_DB = -15.0;           // singlecarrier.DELAY_DB: Reading's
constexpr std::size_t MEASURE_BINS = 32;
constexpr double N0_STEPS[] = {0.4, 0.63, 1, 1.6, 2.5};

// data2g/singlecarrier.py's, where they are explained
constexpr double SKIRT_NEAR_HZ = 12.0, SKIRT_FAR_HZ = 15.0;  // SKIRT_HZ
constexpr std::array<double, 6> SPREADS = {0.15, 0.5, 1.2, 2.5, 5.0, 10.0};
constexpr int CG_STEPS = 12;
constexpr double CG_TOL = 1e-5;
constexpr int WORD_EM = 1, EM = 2;
constexpr int BASIS_MIN = 16;
constexpr double BASIS_RATE = 6;
constexpr double WORDS_MIN = 3.0;
const double PRUNE = std::pow(10.0, -38.0 / 10);
constexpr float V_MIN = 1e-4f;
constexpr int EQ_STEPS = 12;
constexpr double EQ_TOL = 0.003;
constexpr float V_FLOOR = 0.03f;
constexpr int EVEN_STEPS = 4, EQ_POLY = 3, MARKS = 8;
constexpr float EP_MIN = 0.25f, LLR_CLIP = 30.0f;
constexpr int TRUST_EVERY = 4;
constexpr std::array<float, 9> TRUST = {0.05f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.8f, 1.0f};
constexpr int AHEAD = 1, SECTION = 32, MARGIN = 4;

constexpr int OBS0 = -4;          // _word_model's samples from a word's first symbol: from here
int obs_of(const Band& b) { return OS * b.nu + 24 - OBS0; }  // ... and how many
int lags_of(const Band& b) { return b.early + b.late; }
int frame_of(const Band& b) { return b.nd + (b.guard ? b.guard : b.nu); }  // Band.frame
int pair_of(const Band& b) { return b.nu + HDR; }                          // Band.pair
int copy_of(const Band& b) { return pair_of(b) + b.copy_at * (b.nu + b.nd); }  // Band.copy
constexpr int ND_MAX = 224;       // the longest data block of any band
constexpr int GROUP = 4;          // blocks equalized together: FFTs go four lines to a vector at the least
constexpr int LANES = 8;          // symbols demapped together

// --- loops the compiler can vectorize ---------------------------------------------------

inline float* fl(cf* p) { return reinterpret_cast<float*>(p); }
inline const float* fl(const cf* p) { return reinterpret_cast<const float*>(p); }

// o += a x (or conj(a) x with CONJ), a scalar x
template <bool CONJ = false>
inline void axpy(cf* __restrict oc, const cf* __restrict ac, cf x, int n) {
    float* __restrict o = fl(oc);
    const float* __restrict a = fl(ac);
    const float xr = x.real(), xi = x.imag();
    for (int i = 0; i < n; ++i) {
        const float ar = a[2 * i], ai = CONJ ? -a[2 * i + 1] : a[2 * i + 1];
        o[2 * i] += ar * xr - ai * xi;
        o[2 * i + 1] += ar * xi + ai * xr;
    }
}
inline void axpy(float* __restrict o, const float* __restrict a, float x, int n) {
    for (int i = 0; i < n; ++i) o[i] += a[i] * x;
}
// o += a b (conj(b) with CONJ), elementwise
template <bool CONJ>
inline void mul_add(cf* __restrict oc, const cf* __restrict ac, const cf* __restrict bc, int n) {
    float* __restrict o = fl(oc);
    const float* __restrict a = fl(ac);
    const float* __restrict b = fl(bc);
    for (int i = 0; i < n; ++i) {
        const float ar = a[2 * i], ai = a[2 * i + 1], br = b[2 * i], bi = CONJ ? -b[2 * i + 1] : b[2 * i + 1];
        o[2 * i] += ar * br - ai * bi;
        o[2 * i + 1] += ar * bi + ai * br;
    }
}
// Re sum conj(a) b, in lanes
inline double dot(const cf* a, const cf* b, std::size_t n) {
    float s[8] = {};
    const float *x = fl(a), *y = fl(b);
    const std::size_t m = 2 * n / 8;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t k = 0; k < 8; ++k) s[k] += x[8 * i + k] * y[8 * i + k];
    double t = 0.0;
    for (const float v : s) t += v;
    for (std::size_t i = 8 * m; i < 2 * n; ++i) t += x[i] * y[i];
    return t;
}
// sum conj(a) b
inline cd cdot(const cf* a, const cf* b, std::size_t n) {
    float re[8] = {}, im[8] = {};
    const float *x = fl(a), *y = fl(b);
    const std::size_t m = n / 8;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t k = 0; k < 8; ++k) {
            const std::size_t q = 2 * (8 * i + k);
            re[k] += x[q] * y[q] + x[q + 1] * y[q + 1];
            im[k] += x[q] * y[q + 1] - x[q + 1] * y[q];
        }
    double r = 0.0, j = 0.0;
    for (int k = 0; k < 8; ++k) r += re[k], j += im[k];
    for (std::size_t i = 8 * m; i < n; ++i) {
        r += x[2 * i] * y[2 * i] + x[2 * i + 1] * y[2 * i + 1];
        j += x[2 * i] * y[2 * i + 1] - x[2 * i + 1] * y[2 * i];
    }
    return {r, j};
}
// exp to 3e-6 of itself, x <= 0 or little over; under -80 as -80
inline float fast_exp(float x) {
    x = simd::pick(x < -80.0f, -80.0f, x);
    const float y = x * 1.44269504f;
    const int k = static_cast<int>(y + 128.5f);
    const float f = (y - static_cast<float>(k - 128)) * 0.693147181f;
    const float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.166666667f + f * (0.0416666667f + f * 0.00833333333f))));
    return p * std::bit_cast<float>((k - 1) << 23);
}

double clip(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }

// --- the bands' pulses and filters ------------------------------------------------------

double rx_cut(const Band& b) { return rate(b) * (1 + b.rolloff) / 2 + b.margin; }
double density(const Band& b) { return OS * rate(b) / (2 * rx_cut(b)); }

double rrc(double t, double a, int span) {  // _rrc
    double p;
    if (std::abs(t) < 1e-9)
        p = 1 - a + 4 * a / PI;
    else if (std::abs(std::abs(t) - 1 / (4 * a)) < 1e-9)
        p = a / std::sqrt(2.0) * ((1 + 2 / PI) * std::sin(PI / 4 / a) + (1 - 2 / PI) * std::cos(PI / 4 / a));
    else
        p = (std::sin(PI * t * (1 - a)) + 4 * a * t * std::cos(PI * t * (1 + a))) /
            (PI * t * (1 - (4 * a * t) * (4 * a * t)));
    return std::abs(t) <= span ? p * std::cos(PI * t / (2 * (span + 1))) : 0.0;
}

double bessel_i0(double x) {
    double s = 1.0, t = 1.0;
    for (int k = 1; k < 60; ++k) s += t *= (x / (2 * k)) * (x / (2 * k));
    return s;
}

std::vector<cd> make_word(const Band& b) {
    std::vector<cd> v;
    for (const double p : b.word) v.push_back(std::polar(1.0, 2 * PI * p));
    return v;
}

// The equalizer's fixed tables: a sample's place in its frame to the powers 0 .. EQ_POLY - 1, the marks, and the
// polynomial through the marks (np.linalg.pinv).
struct Frame {
    int n;  // receiver samples, two a symbol
    std::vector<float> U[EQ_POLY];
    int at[MARKS];
    float fit[EQ_POLY][MARKS];
};
Frame make_frame(int M) {
    Frame r;
    r.n = M;
    for (auto& u : r.U) u.resize(static_cast<std::size_t>(M));
    for (int j = 0; j < M; ++j) {
        const double u = (j - (M - 1) / 2.0) / (M / 2.0);
        double p = 1.0;
        for (int q = 0; q < EQ_POLY; ++q, p *= u) r.U[q][static_cast<std::size_t>(j)] = static_cast<float>(p);
    }
    double V[MARKS][EQ_POLY];
    for (int k = 0; k < MARKS; ++k) {
        r.at[k] = static_cast<int>(std::nearbyint(static_cast<double>(k) * (M - 1) / (MARKS - 1)));
        const double u = (r.at[k] - (M - 1) / 2.0) / (M / 2.0);
        double p = 1.0;
        for (int q = 0; q < EQ_POLY; ++q, p *= u) V[k][q] = p;
    }
    double A[EQ_POLY * EQ_POLY] = {}, B[EQ_POLY * MARKS];
    for (int i = 0; i < EQ_POLY; ++i) {
        for (int j = 0; j < EQ_POLY; ++j)
            for (int k = 0; k < MARKS; ++k) A[i * EQ_POLY + j] += V[k][i] * V[k][j];
        for (int k = 0; k < MARKS; ++k) B[i * MARKS + k] = V[k][i];
    }
    linalg::lu_solve(A, EQ_POLY, B, MARKS);
    for (int i = 0; i < EQ_POLY; ++i)
        for (int k = 0; k < MARKS; ++k) r.fit[i][k] = static_cast<float>(B[i * MARKS + k]);
    return r;
}

// What the receiver needs of a band, made once.
struct Air {
    std::vector<cd> word;             // the known word
    std::vector<double> g;            // _rx_pulse, 2 span OS + 1
    std::vector<float> gf, g2;        // ... and its square
    std::vector<cd> s;                // the known word through it, from span symbols before
    std::vector<std::vector<float>> taps;  // _rx_fir by phase: resample_poly's sums, over x[first - t]
    int half;                         // the filter's middle, at FS * rs_up
    std::vector<double> corr;         // _band_corr: the pulse's correlation so many receiver samples apart, 1 at 0
    Mat<double> S_re, S_im, leak;     // _word_model's (obs_of, lags_of)
    std::vector<cf> spectrum;         // _frame_pulse, a frame's samples
    Frame frame;
};

Air make_air(const Band& b) {
    const int NU = b.nu, SPAN = b.span, EARLY = b.early, LATE = b.late, LAGS = lags_of(b), OBS = obs_of(b), M = OS * frame_of(b);
    Air a;
    a.word = make_word(b);
    a.frame = make_frame(M);
    a.corr.assign(static_cast<std::size_t>(LAGS), 0.0);
    for (int i = -SPAN * OS; i <= SPAN * OS; ++i) a.g.push_back(rrc(static_cast<double>(i) / OS, b.rolloff, SPAN));
    for (const double x : a.g) a.gf.push_back(static_cast<float>(x)), a.g2.push_back(static_cast<float>(x * x));
    const int ng = static_cast<int>(a.g.size());
    a.s.assign(static_cast<std::size_t>(OS * (NU - 1) + ng), 0.0);
    for (int k = 0; k < NU; ++k)
        for (int i = 0; i < ng; ++i) a.s[static_cast<std::size_t>(OS * k + i)] += a.word[static_cast<std::size_t>(k)] * a.g[static_cast<std::size_t>(i)];

    // signal.firwin(1601, rx_cut, window=("kaiser", 7.0)) at FS * rs_up, gain rs_up
    constexpr int N = 1601;
    a.half = N / 2;
    std::vector<double> h(N);
    const double c = rx_cut(b) / (FS * b.rs_up / 2);
    for (int i = 0; i < N; ++i) {
        const double m = i - a.half, u = m / a.half;
        const double sinc = m == 0 ? 1.0 : std::sin(PI * c * m) / (PI * c * m);
        h[static_cast<std::size_t>(i)] = c * sinc * bessel_i0(7.0 * std::sqrt(std::max(0.0, 1 - u * u))) / bessel_i0(7.0);
    }
    const double sum = std::accumulate(h.begin(), h.end(), 0.0);
    a.taps.resize(static_cast<std::size_t>(b.rs_up));
    for (int p = 0; p < b.rs_up; ++p)
        for (int i = p; i < N; i += b.rs_up) a.taps[static_cast<std::size_t>(p)].push_back(static_cast<float>(h[static_cast<std::size_t>(i)] / sum * b.rs_up));

    for (std::size_t d = 0; d < a.corr.size(); ++d)
        for (std::size_t i = 0, k = std::min(d, static_cast<std::size_t>(2 * SPAN)); i + k < a.g.size(); ++i) a.corr[d] += a.g[i] * a.g[i + k];
    for (std::size_t d = a.corr.size(); d-- > 0;) a.corr[d] /= a.corr[0];

    const int ns = static_cast<int>(a.s.size());
    a.S_re = a.S_im = a.leak = Mat<double>(static_cast<std::size_t>(OBS), static_cast<std::size_t>(LAGS));
    for (int o = 0; o < OBS; ++o)
        for (int l = 0; l < LAGS; ++l) {
            const int i = o + OBS0 - (l - EARLY) + OS * SPAN;
            const auto O = static_cast<std::size_t>(o), L = static_cast<std::size_t>(l);
            if (i >= 0 && i < ns) a.S_re[O][L] = a.s[static_cast<std::size_t>(i)].real(), a.S_im[O][L] = a.s[static_cast<std::size_t>(i)].imag();
            double e = 0.0;
            auto add = [&](int near) {
                if (const int k = i - OS * near; k >= 0 && k < ng) e += a.g[static_cast<std::size_t>(k)] * a.g[static_cast<std::size_t>(k)];
            };
            for (int k = -3 * SPAN - LATE; k < 0; ++k) add(k);
            for (int k = NU; k < NU + 3 * SPAN + LATE; ++k) add(k);
            a.leak[O][L] = e;
        }
    std::vector<cd> f(static_cast<std::size_t>(M), 0.0);
    for (int i = 0; i < ng; ++i) f[static_cast<std::size_t>((i - OS * SPAN + M) % M)] = a.g[static_cast<std::size_t>(i)];
    for (const cd& x : dsp::fft(f, true)) a.spectrum.emplace_back(x);
    return a;
}

const Air& air(const Band& b) {
    static const std::vector<Air> all = [] {
        std::vector<Air> v;
        for (const auto& x : tables::SC_BANDS) v.push_back(make_air(x));
        return v;
    }();
    return all[static_cast<std::size_t>(&b - tables::SC_BANDS.data())];
}

// Audio from sample a0 (zeros outside y), n_fs samples of it, mixed down by fc + cfo about sample a0 + lead and
// resampled to OS a symbol: n samples of it (_resample).
std::vector<cf> baseband(std::span<const double> y, std::int64_t a0, int n_fs, double hz, int lead, const Band& b,
                         const Air& a, int n) {
    std::vector<cf> x(static_cast<std::size_t>(n_fs), cf(0));
    const auto ny = static_cast<std::int64_t>(y.size());
    for (std::int64_t i = std::max<std::int64_t>(0, -a0); i < std::min<std::int64_t>(n_fs, ny - a0); ++i) {
        const double ph = -2 * PI * hz * static_cast<double>(i - lead) / FS, s = y[static_cast<std::size_t>(a0 + i)];
        x[static_cast<std::size_t>(i)] = cf(static_cast<float>(s * std::cos(ph)), static_cast<float>(s * std::sin(ph)));
    }
    std::vector<cf> z(static_cast<std::size_t>(n), cf(0));
    for (int k = 0; k < n; ++k) {
        const int at = a.half + k * b.rs_down, p = at % b.rs_up, first = at / b.rs_up;  // sum h[at - i up] x[i]
        const auto& h = a.taps[static_cast<std::size_t>(p)];
        const int t0 = std::max(0, first - n_fs + 1), t1 = std::min(static_cast<int>(h.size()), first + 1);
        float re[8] = {}, im[8] = {};
        int t = t0;
        for (; t + 8 <= t1; t += 8) {
            const float* q = fl(x.data()) + 2 * (first - t - 7);
            for (int i = 0; i < 8; ++i) re[i] += h[static_cast<std::size_t>(t + 7 - i)] * q[2 * i], im[i] += h[static_cast<std::size_t>(t + 7 - i)] * q[2 * i + 1];
        }
        float r = 0, j = 0;
        for (int i = 0; i < 8; ++i) r += re[i], j += im[i];
        for (; t < t1; ++t) {
            const cf q = x[static_cast<std::size_t>(first - t)];
            r += h[static_cast<std::size_t>(t)] * q.real(), j += h[static_cast<std::size_t>(t)] * q.imag();
        }
        z[static_cast<std::size_t>(k)] = {r, j};
    }
    return z;
}

// --- the Gaussian-process fit -----------------------------------------------------------

double doppler_corr(double dt, double spread) {  // _corr
    const double x = PI * spread / 2 * dt;
    return std::exp(-2 * x * x);
}

struct Basis {
    int n = 0;          // functions
    Mat<float> P, Pt;   // at the observations' times, at the wanted ones
    std::vector<double> lam;
};

struct Eig {
    std::vector<double> lam;
    Mat<double> U;  // (places, functions kept)
};

// The eigenfunctions at n places evenly over `span` s: the same few of them come up burst after burst.
std::shared_ptr<const Eig> doppler_eig(int n, double span, double spread) {
    static std::mutex mutex;
    static std::map<std::tuple<int, double, double>, std::shared_ptr<const Eig>> cache;
    const std::tuple key{n, span, spread};
    {
        std::lock_guard lock(mutex);
        if (const auto it = cache.find(key); it != cache.end()) return it->second;
    }
    const auto N = static_cast<std::size_t>(n);
    std::vector<double> a(N * N), v;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j)
            a[i * N + j] = doppler_corr((static_cast<double>(i) - static_cast<double>(j)) * span / std::max(n - 1, 1), spread);
    const auto lam = linalg::eigh_ql(a, v, n);
    const double top = *std::max_element(lam.begin(), lam.end());
    std::vector<std::size_t> keep;
    for (std::size_t i = 0; i < N; ++i)
        if (lam[i] > 1e-5 * top) keep.push_back(i);
    auto e = std::make_shared<Eig>();
    e->U = Mat<double>(N, keep.size());
    for (std::size_t j = 0; j < keep.size(); ++j) {
        e->lam.push_back(lam[keep[j]]);
        for (std::size_t i = 0; i < N; ++i) e->U[i][j] = v[i * N + keep[j]];
    }
    std::lock_guard lock(mutex);
    if (cache.size() >= 128) cache.clear();  // (bursts of every length: 4 MB at most)
    return cache.emplace(key, std::move(e)).first->second;
}

DATA2G_SIMD_CLONES void add_scaled(double* __restrict o, const double* __restrict a, double x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) o[i] += a[i] * x;
}

Basis basis(std::span<const double> t, double spread, std::span<const double> to) {  // _basis
    const double span = t.back() - t.front();
    const int n = std::min(static_cast<int>(t.size()), BASIS_MIN + static_cast<int>(BASIS_RATE * spread * span));
    const auto e = doppler_eig(n, span, spread);
    const double k = std::sqrt(static_cast<double>(n) / static_cast<double>(t.size()));
    Basis b;
    b.n = static_cast<int>(e->lam.size());
    const auto R = e->lam.size();
    auto at = [&](std::span<const double> q) {
        Mat<float> P(q.size(), R);
        std::vector<double> row(R);
        for (std::size_t i = 0; i < q.size(); ++i) {
            std::fill(row.begin(), row.end(), 0.0);
            for (int c = 0; c < n; ++c)
                add_scaled(row.data(), e->U[static_cast<std::size_t>(c)],
                           doppler_corr(q[i] - (t.front() + c * span / std::max(n - 1, 1)), spread), R);
            for (std::size_t j = 0; j < R; ++j) P[i][j] = static_cast<float>(row[j] / e->lam[j] * k);
        }
        return P;
    };
    b.P = at(t);
    if (!to.empty()) b.Pt = at(to);
    for (const double l : e->lam) b.lam.push_back(l / (k * k));
    return b;
}

// S^H W S and S^H W Y a segment (or one S^H W S, the same for all), and Y's own part of the evidence.
struct Observed {
    int segs, nt;
    bool same;
    std::vector<cf> G, b;
    double yy;
};

struct Fit {
    Mat<cf> h;                // (wanted times, taps); empty: none wanted
    std::vector<float> mse;
    std::vector<double> gam;
    double ev;
};

// o += the rows of a, `stride` apart, each by its x
inline void axpy4(float* __restrict o, const float* __restrict a, std::size_t stride, const float* x, int n) {
    const float *__restrict b = a + stride, *__restrict c = b + stride, *__restrict d = c + stride;
    const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
    for (int i = 0; i < n; ++i) o[i] += a[i] * x0 + b[i] * x1 + c[i] * x2 + d[i] * x3;
}

// V = P (x sq), Gs V, P^T of it: x's rows are the functions, its columns the L taps in use. Four segments and four
// functions at a time, for the loads and stores that saves.
DATA2G_SIMD_CLONES void apply_normal(const Mat<float>& P, const std::vector<cf>& Gs, bool same, const std::vector<float>& sq,
                                     const std::vector<cf>& x, std::vector<cf>& out, int L) {
    const std::size_t R = P.cols, l = static_cast<std::size_t>(L), row = 2 * l;
    std::vector<cf> xs(x.size()), v(4 * l), w(4 * l);
    for (std::size_t r = 0; r < R; ++r)
        for (std::size_t i = 0; i < l; ++i) xs[r * l + i] = x[r * l + i] * sq[r];
    std::fill(out.begin(), out.end(), cf(0));
    for (std::size_t s0 = 0; s0 < P.rows; s0 += 4) {
        const std::size_t k = std::min<std::size_t>(4, P.rows - s0);
        std::fill(v.begin(), v.end(), cf(0)), std::fill(w.begin(), w.end(), cf(0));
        for (std::size_t s = 0; s < k; ++s) {
            const float* p = P[s0 + s];
            float* o = fl(v.data() + s * l);
            std::size_t r = 0;
            for (; r + 4 <= R; r += 4) axpy4(o, fl(xs.data() + r * l), row, p + r, 2 * L);
            for (; r < R; ++r) axpy(o, fl(xs.data() + r * l), p[r], 2 * L);
            const cf* G = Gs.data() + (same ? 0 : (s0 + s) * l * l);
            for (std::size_t j = 0; j < l; ++j) axpy<true>(w.data() + s * l, G + j * l, v[s * l + j], L);  // column j: Hermitian
        }
        for (std::size_t r = 0; r < R; ++r) {
            float p[4] = {};
            for (std::size_t s = 0; s < k; ++s) p[s] = P[s0 + s][r];
            axpy4(fl(out.data() + r * l), fl(w.data()), row, p, 2 * L);
        }
    }
    for (std::size_t r = 0; r < R; ++r)
        for (std::size_t i = 0; i < l; ++i) out[r * l + i] = out[r * l + i] * sq[r] + x[r * l + i];
}

// z = ((q conj(Q)) inv) Q^T: the problem solved at the mean S^H S. Qt: Q's transpose
DATA2G_SIMD_CLONES void precondition(const std::vector<cf>& Q, const std::vector<cf>& Qt, const std::vector<float>& inv,
                                     const std::vector<cf>& q, std::vector<cf>& z, int R, int L) {
    const auto l = static_cast<std::size_t>(L);
    std::vector<cf> y(l);
    std::fill(z.begin(), z.end(), cf(0));
    for (std::size_t r = 0; r < static_cast<std::size_t>(R); ++r) {
        std::fill(y.begin(), y.end(), cf(0));
        for (std::size_t i = 0; i < l; ++i) axpy<true>(y.data(), Q.data() + i * l, q[r * l + i], L);
        for (std::size_t e = 0; e < l; ++e) axpy(z.data() + r * l, Qt.data() + e * l, y[e] * inv[r * l + e], L);
    }
}

// o += (ur + i ui) (re + i im)
DATA2G_SIMD_CLONES void add_turned(double* __restrict o_re, double* __restrict o_im, const double* __restrict re, const double* __restrict im,
                                   double ur, double ui, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) {
        o_re[j] += ur * re[j] - ui * im[j];
        o_im[j] += ur * im[j] + ui * re[j];
    }
}

// The observations' normal matrices whitened by the taps' powers, and their mean's eigenvectors: what a step of fit starts from.
struct Whitened {
    std::vector<int> on;  // the taps still in
    std::vector<double> root, mu;
    std::vector<cf> Gs;
    std::vector<cd> eq;
};

// to = from by g and row's elements; sum += to
DATA2G_SIMD_CLONES void scale_row(float* __restrict to, double* __restrict sum, const float* __restrict from, const float* __restrict row, float g, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) {
        to[j] = from[j] * (g * row[j]);
        sum[j] += to[j];
    }
}

// Into w, whose memory is used again: Gs is a megabyte for a section's data.
void whiten(const Observed& o, const std::vector<double>& gam, Whitened& w) {
    w.on.clear();
    const auto NT = static_cast<std::size_t>(o.nt);
    const std::size_t nG = o.same ? 1 : static_cast<std::size_t>(o.segs);
    const double floor = PRUNE * *std::max_element(gam.begin(), gam.end());
    for (int i = 0; i < o.nt; ++i)
        if (gam[static_cast<std::size_t>(i)] > floor) w.on.push_back(i);
    const auto l = w.on.size();
    w.root.resize(l);
    for (std::size_t i = 0; i < l; ++i) w.root[i] = std::sqrt(gam[static_cast<std::size_t>(w.on[i])]);
    w.Gs.resize(nG * l * l);
    std::vector<cd> mean(l * l, 0.0);
    const std::vector<float> rf(w.root.begin(), w.root.end());
    const bool whole = static_cast<std::size_t>(w.on.back() - w.on.front()) + 1 == l;  // no tap missing between the ends
    std::vector<float> twice;
    for (const float x : rf) twice.insert(twice.end(), {x, x});
    for (std::size_t s = 0; s < nG; ++s)
        for (std::size_t i = 0; i < l; ++i) {
            const float* from = fl(o.G.data() + (s * NT + static_cast<std::size_t>(w.on[i])) * NT);
            float* to = fl(w.Gs.data() + (s * l + i) * l);
            double* sum = reinterpret_cast<double*>(mean.data() + i * l);
            if (whole) {
                scale_row(to, sum, from + 2 * w.on[0], twice.data(), rf[i], 2 * l);
                continue;
            }
            for (std::size_t j = 0; j < l; ++j) {
                const auto k = 2 * static_cast<std::size_t>(w.on[j]);
                const float g = rf[i] * rf[j];
                to[2 * j] = from[k] * g, to[2 * j + 1] = from[k + 1] * g;
            }
            for (std::size_t j = 0; j < 2 * l; ++j) sum[j] += to[j];
        }
    for (auto& g : mean) g /= static_cast<double>(nG);
    w.mu = linalg::eigh_ql(mean, w.eq, static_cast<int>(l));
}

// first: whiten(o, gam), if it is at hand
Fit fit(const Observed& o, const Basis& B, std::vector<double> gam, int em, const Air& a, const Whitened* first = nullptr) {  // _fit
    const int R = B.n, nt = o.nt;
    const auto RR = static_cast<std::size_t>(R), NT = static_cast<std::size_t>(nt);
    std::vector<cf> c(RR * NT, cf(0)), Pb(RR * NT, cf(0));  // coefficients; P^T b
    for (int s = 0; s < o.segs; ++s)
        for (int r = 0; r < R; ++r)
            axpy(fl(Pb.data()) + 2 * static_cast<std::size_t>(r) * NT, fl(o.b.data()) + 2 * static_cast<std::size_t>(s) * NT,
                 B.P[static_cast<std::size_t>(s)][r], 2 * nt);
    std::vector<float> sq(RR);
    for (std::size_t r = 0; r < RR; ++r) sq[r] = static_cast<float>(std::sqrt(B.lam[r]));
    Whitened own;
    std::vector<double> inv;
    std::vector<cf> x, Q, Qt;
    double quad = 0.0;
    for (int it = 0; it <= em; ++it) {
        const bool given = !it && first;
        if (!given) whiten(o, gam, own);
        const auto& [on, root, mu, Gs, eq] = given ? *first : own;
        const int L = static_cast<int>(on.size());
        const auto l = static_cast<std::size_t>(L);
        Q.assign(eq.begin(), eq.end());
        Qt.resize(l * l);
        for (std::size_t i = 0; i < l; ++i)
            for (std::size_t j = 0; j < l; ++j) Qt[j * l + i] = Q[i * l + j];
        inv.resize(RR * l);
        for (std::size_t r = 0; r < RR; ++r)
            for (std::size_t e = 0; e < l; ++e) inv[r * l + e] = 1 / (1 + B.lam[r] * std::max(mu[e], 0.0));
        const std::vector<float> invf(inv.begin(), inv.end());
        auto solve = [&](const std::vector<cf>& q, std::vector<cf>& z) { precondition(Q, Qt, invf, q, z, R, L); };
        std::vector<cf> rhs(RR * l), res(RR * l), z(RR * l), d, q(RR * l);
        x.assign(RR * l, cf(0));
        for (std::size_t r = 0; r < RR; ++r)
            for (std::size_t i = 0; i < l; ++i) {
                const auto k = static_cast<std::size_t>(on[i]);
                rhs[r * l + i] = Pb[r * NT + k] * (static_cast<float>(root[i]) * sq[r]);
                if (it) x[r * l + i] = c[r * NT + k] / std::max(static_cast<float>(root[i]) * sq[r], 1e-30f);
            }
        if (!it) solve(rhs, x);
        apply_normal(B.P, Gs, o.same, sq, x, q, L);
        for (std::size_t i = 0; i < res.size(); ++i) res[i] = rhs[i] - q[i];
        solve(res, z);
        d = z;
        double rz = dot(res.data(), z.data(), z.size());
        const double r0 = dot(rhs.data(), x.data(), x.size());
        for (int step = 0; step < CG_STEPS && rz >= CG_TOL * r0; ++step) {
            apply_normal(B.P, Gs, o.same, sq, d, q, L);
            const auto al = static_cast<float>(rz / dot(d.data(), q.data(), q.size()));
            axpy(fl(x.data()), fl(d.data()), al, static_cast<int>(2 * x.size()));
            axpy(fl(res.data()), fl(q.data()), -al, static_cast<int>(2 * x.size()));
            solve(res, z);
            const double old = rz;
            rz = dot(res.data(), z.data(), z.size());
            const auto be = static_cast<float>(rz / old);
            for (std::size_t i = 0; i < d.size(); ++i) d[i] = z[i] + be * d[i];
        }
        quad = dot(rhs.data(), x.data(), x.size());
        std::fill(c.begin(), c.end(), cf(0));
        for (std::size_t r = 0; r < RR; ++r)
            for (std::size_t i = 0; i < l; ++i) c[r * NT + static_cast<std::size_t>(on[i])] = x[r * l + i] * (static_cast<float>(root[i]) * sq[r]);
        if (it == em) break;
        std::vector<double> next(NT, 0.0), var(l, 0.0);  // var: sum over the functions of inv @ |Q|^2, over R
        std::vector<double> inv_sum(l, 0.0);
        for (std::size_t r = 0; r < RR; ++r)
            for (std::size_t e = 0; e < l; ++e) inv_sum[e] += inv[r * l + e];
        for (std::size_t i = 0; i < l; ++i) {
            for (std::size_t e = 0; e < l; ++e) var[i] += inv_sum[e] * std::norm(eq[i * l + e]);
            const auto k = static_cast<std::size_t>(on[i]);
            double p = 0.0;
            for (std::size_t r = 0; r < RR; ++r) p += std::norm(c[r * NT + k]) / B.lam[r];
            next[k] = (p + var[i] * gam[k]) / R;
        }
        gam = std::move(next);
    }
    Fit f;
    f.gam = gam;
    f.ev = quad - o.yy;
    for (const double v : inv) f.ev += std::log(v);
    if (B.Pt.rows == 0) return f;
    const auto& [on, root, mu, Gs, eq] = own;  // the last step's: em is 1 at least, so never `first`
    const std::size_t l = on.size();
    std::vector<double> err(l, 0.0), e_at(RR, 0.0);
    std::vector<double> row(2 * l);
    for (std::size_t i = 0; i < l; ++i) {  // diag(Q^H R Q), R the taps' correlation under their powers
        std::fill(row.begin(), row.end(), 0.0);
        for (std::size_t j = 0; j < l; ++j)
            add_scaled(row.data(), reinterpret_cast<const double*>(eq.data() + j * l),
                       a.corr[static_cast<std::size_t>(std::abs(on[i] - on[j]))] * root[i] * root[j], 2 * l);
        for (std::size_t e = 0; e < l; ++e) err[e] += eq[i * l + e].real() * row[2 * e] + eq[i * l + e].imag() * row[2 * e + 1];
    }
    for (std::size_t r = 0; r < RR; ++r)
        for (std::size_t e = 0; e < l; ++e) e_at[r] += inv[r * l + e] * err[e] * B.lam[r];
    const double total = std::accumulate(gam.begin(), gam.end(), 0.0);
    f.h = Mat<cf>(B.Pt.rows, NT);
    f.mse.resize(B.Pt.rows);
    for (std::size_t s = 0; s < B.Pt.rows; ++s) {
        double m = 0.0, have = 0.0;
        for (std::size_t r = 0; r < RR; ++r) {
            const double p = B.Pt[s][r];
            m += p * p * e_at[r], have += p * p * B.lam[r];
            axpy(fl(f.h[s]), fl(c.data()) + 2 * r * NT, static_cast<float>(p), 2 * nt);
        }
        f.mse[s] = static_cast<float>(m + total * std::max(1 - have, 0.0));
    }
    return f;
}

// --- demapping --------------------------------------------------------------------------

constexpr int MAX_BITS = 8, MAX_POINTS = 1 << MAX_BITS;  // the largest set the demapper has room for

struct Points {
    int n = 0, m = 0;
    std::vector<float> re, im, pow;
};

Points points(const Mode& mode) {
    const auto* c = constellation::find(mode.constellation);
    if (!c) throw std::invalid_argument("no constellation " + std::string(mode.constellation));
    Points p;
    p.m = mode.bits_per_cu;
    if (p.m > MAX_BITS) throw std::invalid_argument("too many points: " + std::string(mode.constellation));
    p.n = 1 << p.m;
    for (const auto& x : c->points) {
        p.re.push_back(static_cast<float>(x.real()));
        p.im.push_back(static_cast<float>(x.imag()));
        p.pow.push_back(static_cast<float>(std::norm(x)));
    }
    return p;
}

// LANES symbols: d[c] = -|x - point|^2 / v less the prior LLRs of c's set bits, less the best: the points' log
// probabilities. x null: from L alone. best: what was taken off.
inline void point_logs(const Points& p, const float* xr, const float* xi, const float* iv, const float (*L)[LANES],
                       float (*__restrict d)[LANES], float* __restrict best) {
    for (int k = 0; k < LANES; ++k) best[k] = -1e30f;
    // the priors: a point's is that of the one without its last set bit (c's bits are its label's, the first the highest),
    // less that bit's LLR
    float prior[MAX_POINTS][LANES];
    for (int k = 0; k < LANES; ++k) prior[0][k] = 0.0f;
    for (int c = 1; c < p.n; ++c) {
        const float* from = prior[c & (c - 1)];
        const float* bit = L[p.m - 1 - std::countr_zero(static_cast<unsigned>(c))];
        for (int k = 0; k < LANES; ++k) prior[c][k] = from[k] - bit[k];
    }
    for (int c = 0; c < p.n; ++c) {
        if (xr) {
            const float a = p.re[static_cast<std::size_t>(c)], b = p.im[static_cast<std::size_t>(c)];
            for (int k = 0; k < LANES; ++k) {
                const float u = xr[k] - a, w = xi[k] - b;
                d[c][k] = prior[c][k] - (u * u + w * w) * iv[k];
            }
        } else {
            for (int k = 0; k < LANES; ++k) d[c][k] = prior[c][k];
        }
        for (int k = 0; k < LANES; ++k) best[k] = simd::pick(d[c][k] > best[k], d[c][k], best[k]);
    }
    for (int c = 0; c < p.n; ++c)
        for (int k = 0; k < LANES; ++k) d[c][k] -= best[k];
}

// demap (ext, mu, pv; each may be null) of n symbols x, variances v, prior LLRs L (n, m); x null: moments(L).
DATA2G_SIMD_CLONES void demap(const Points& p, const cf* x, const float* v, const float* L, int n, float* ext, cf* mu, float* pv) {
    float d[MAX_POINTS][LANES], l[MAX_BITS][LANES], xr[LANES], xi[LANES], iv[LANES], best[LANES];
    for (int i = 0; i < n; i += LANES) {
        for (int k = 0; k < LANES; ++k) {
            const int q = std::min(i + k, n - 1);
            for (int b = 0; b < p.m; ++b) l[b][k] = L[q * p.m + b];
            if (x) xr[k] = x[q].real(), xi[k] = x[q].imag(), iv[k] = 1.0f / v[q];
        }
        point_logs(p, x ? xr : nullptr, xi, iv, l, d, best);
        for (int c = 0; c < p.n; ++c)
            for (int k = 0; k < LANES; ++k) d[c][k] = fast_exp(d[c][k]);
        const int here = std::min(LANES, n - i);
        if (mu) {
            float t[LANES] = {}, re[LANES] = {}, im[LANES] = {}, e[LANES] = {};
            for (int c = 0; c < p.n; ++c) {
                const auto C = static_cast<std::size_t>(c);
                for (int k = 0; k < LANES; ++k)
                    t[k] += d[c][k], re[k] += d[c][k] * p.re[C], im[k] += d[c][k] * p.im[C], e[k] += d[c][k] * p.pow[C];
            }
            for (int k = 0; k < here; ++k) {
                const float r = re[k] / t[k], j = im[k] / t[k];
                mu[i + k] = {r, j};
                pv[i + k] = std::max(e[k] / t[k] - (r * r + j * j), 0.0f);
            }
        }
        if (ext)  // (d is used up: each bit from the last, its two halves added, half the points for the next)
            for (int b = p.m - 1, half = p.n / 2; b >= 0; --b, half /= 2) {
                float s0[LANES] = {}, s1[LANES] = {};
                for (int c = 0; c < half; ++c)
                    for (int k = 0; k < LANES; ++k) {
                        const float lo = d[2 * c][k], hi = d[2 * c + 1][k];
                        s0[k] += lo, s1[k] += hi, d[c][k] = lo + hi;
                    }
                for (int k = 0; k < here; ++k)
                    ext[(i + k) * p.m + b] = std::log(std::max(s0[k], 1e-30f) / std::max(s1[k], 1e-30f)) - l[b][k];
            }
    }
}

}  // namespace

// --- modes and layout -------------------------------------------------------------------

const Mode* mode(std::string_view name) {
    for (const auto& m : tables::SC_MODES)
        if (m.name == name) return &m;
    return nullptr;
}
const Band& band(const Mode& m) { return tables::SC_BANDS[static_cast<std::size_t>(m.band)]; }
const Band* band_of_front(int i) {
    for (const auto& b : tables::SC_BANDS)
        if (b.front == i) return &b;
    return nullptr;
}
const Band& band_named(std::string_view name) {
    for (const auto& b : tables::SC_BANDS)
        if (b.name == name) return b;
    throw std::out_of_range("no single-carrier band " + std::string(name));
}
double rate(const Band& b) { return FS * b.down / b.up; }
std::int64_t samples(const Band& b, double n) { return static_cast<std::int64_t>(std::nearbyint(n * b.up / b.down)); }
int n_data(const Mode& m, int n_cw) { return n_cw * m.copies * m.coded_bits / m.bits_per_cu; }

Layout layout(int n, const Band& b) {
    const int NU = b.nu, ND = b.nd;
    Layout l;
    l.is_data.assign(static_cast<std::size_t>(2 * NU + HDR), 0);
    l.heads = {NU};
    for (int i = 0; n > 0; ++i, n -= ND) {
        if (i == b.copy_at) {
            l.heads.push_back(static_cast<int>(l.is_data.size()));
            l.is_data.resize(l.is_data.size() + static_cast<std::size_t>(HDR + NU), 0);
        }
        const int len = std::min(n, ND);
        l.starts.push_back(static_cast<int>(l.is_data.size()));
        l.lens.push_back(len);
        l.is_data.resize(l.is_data.size() + static_cast<std::size_t>(len), 1);
        l.is_data.resize(l.is_data.size() + static_cast<std::size_t>(NU), 0);
    }
    return l;
}

namespace {
std::int64_t body_samples(const Mode& m, int n_cw) {
    const Band& b = band(m);
    const auto n = static_cast<std::int64_t>(layout(n_data(m, n_cw), b).is_data.size()) + 2 * b.span;
    return (n * b.up + b.down - 1) / b.down;
}
}  // namespace

bool frontless(const Mode& m) { return m.index >= 2; }
double burst_seconds(const Mode& m, int n_cw, bool with_front) {
    return static_cast<double>((with_front ? front::ofdm_samples() : 0) + body_samples(m, n_cw) + config::LEADOUT_SAMPLES) / FS;
}
int header_value(const Mode& m, int n_cw) { return m.index << COUNT_BITS | (n_cw - 1); }  // (version 0)

std::vector<cf> known_symbols(const Mode& m, int n_cw) {
    const auto l = layout(n_data(m, n_cw), band(m));
    const auto word = make_word(band(m));
    std::vector<cf> a(l.is_data.size(), cf(0));
    const auto v = static_cast<unsigned>(header_value(m, n_cw));
    std::vector<std::uint8_t> head(a.size(), 0);
    for (const int h : l.heads)
        for (int i = 0; i < HDR; ++i) {
            const auto I = static_cast<std::size_t>(i);
            // gray-qam4, whose bit 0 is the negative side. The second copy: its sign turned
            const double r = std::sqrt(0.5) * (h == l.heads.front() ? -1 : 1);
            a[static_cast<std::size_t>(h + i)] = cf(cd(std::popcount(v & tables::SC_HDR_I[I]) & 1 ? -r : r,
                                                       std::popcount(v & tables::SC_HDR_Q[I]) & 1 ? -r : r));
            head[static_cast<std::size_t>(h + i)] = 1;
        }
    std::size_t w = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!l.is_data[i] && !head[i]) a[i] = cf(word[w++ % word.size()]);
    return a;
}

// --- transmit ---------------------------------------------------------------------------

namespace {
constexpr int PASSES = 12;       // clip and filter

// Which of a codeword's coded bits its sent bit `pos` is: copy i is rolled by i (repeat).
inline int coded_of(int pos, int n) { return (pos % n - pos / n + n) % n; }

// x limited to `top`; whether any of it was over
DATA2G_SIMD_CLONES bool clip_envelope(std::vector<cf>& xc, float top) {
    float* x = fl(xc.data());
    float most = 0.0f;
    const float top2 = top * top;
    for (std::size_t i = 0; i < xc.size(); ++i) {
        const float p = x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
        most = simd::pick(p > most, p, most);
    }
    if (most <= top2) return false;
    for (std::size_t i = 0; i < xc.size(); ++i) {
        const float p = x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
        const float k = simd::pick(p > top2, top / std::sqrt(std::max(p, top2)), 1.0f);
        x[2 * i] *= k, x[2 * i + 1] *= k;
    }
    return true;
}

// np.convolve(x, h, "same") for a short odd-length real h, by overlap-save
class Filter {
public:
    explicit Filter(const std::vector<double>& h) : N(h.size() > 512 ? 4096 : 1024), half_(static_cast<int>(h.size() / 2)) {
        std::vector<cd> f(static_cast<std::size_t>(N), 0.0);
        std::copy(h.begin(), h.end(), f.begin());
        for (const cd& c : dsp::fft(f, true)) H_.emplace_back(c);
    }
    void operator()(std::vector<cf>& x) {
        const auto n = static_cast<std::ptrdiff_t>(x.size());
        const int step = N - 2 * half_;
        const auto L = static_cast<std::size_t>(N);
        const auto rows = static_cast<std::size_t>((n + step - 1) / step);
        in_.assign(rows * L, cf(0));
        for (std::size_t r = 0; r < rows; ++r) {
            const std::ptrdiff_t from = static_cast<std::ptrdiff_t>(r) * step - half_, lo = std::max<std::ptrdiff_t>(from, 0),
                                 hi = std::min(from + N, n);
            std::copy(x.begin() + lo, x.begin() + hi, in_.begin() + static_cast<std::ptrdiff_t>(r * L) + (lo - from));
        }
        out_.assign(in_.size(), cf(0));
        dsp::fft_rows_into(in_.data(), in_.data(), rows, L, true);
        for (std::size_t r = 0; r < rows; ++r) mul_add<false>(out_.data() + r * L, in_.data() + r * L, H_.data(), N);
        dsp::fft_rows_into(out_.data(), out_.data(), rows, L, false);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::ptrdiff_t at = static_cast<std::ptrdiff_t>(r) * step;
            std::copy_n(out_.begin() + static_cast<std::ptrdiff_t>(r * L) + 2 * half_, std::min<std::ptrdiff_t>(step, n - at), x.begin() + at);
        }
    }

private:
    int N, half_;
    std::vector<cf> H_, in_, out_;
};

// Symbols -> the burst's complex envelope at FS, clipped, from span symbols before the first (shape)
std::vector<cf> shape(const std::vector<cf>& a, double headroom, const Band& b) {
    const int SPAN = b.span, ng = 2 * SPAN * b.up + 1, n = static_cast<int>(a.size());
    std::vector<float> g;
    for (int i = -SPAN * b.up; i <= SPAN * b.up; ++i) g.push_back(static_cast<float>(rrc(static_cast<double>(i) / b.up, b.rolloff, SPAN)));
    std::vector<cf> x(static_cast<std::size_t>(((n - 1) * b.up + ng + b.down - 1) / b.down));
    for (int k = 0; k < static_cast<int>(x.size()); ++k) {  // upfirdn
        const int at = k * b.down;
        cf s = 0;
        for (int i = std::max(0, (at - ng + b.up) / b.up); i <= std::min(n - 1, at / b.up); ++i)
            s += a[static_cast<std::size_t>(i)] * g[static_cast<std::size_t>(at - i * b.up)];
        x[static_cast<std::size_t>(k)] = s;
    }
    Filter filter(dsp::firwin_lowpass(b.clip_taps, rate(b) * (1 + b.rolloff) / 2, FS));
    const auto top = static_cast<float>(std::pow(10.0, headroom / 20));
    for (int i = 0; i < PASSES && clip_envelope(x, top); ++i) filter(x);
    return x;
}
}  // namespace

bool default_on() {
    static const bool on = [] {
        const char* v = std::getenv("DATA2G_SINGLE_CARRIER");
        return config::PROFILE == "hf" && v && std::string_view(v) == "1";
    }();
    return on;
}

double full_level(const Mode& m) { return waveform::clip_level(m.headroom + m.regrowth); }

std::vector<double> modulate_coded(const Mat<std::uint8_t>& coded, const Mode& m, bool with_front) {
    const int n_cw = static_cast<int>(coded.rows), bits = m.bits_per_cu;
    if (n_cw < 1 || n_cw > MAX_CODEWORDS || coded.cols != static_cast<std::size_t>(m.coded_bits))
        throw std::invalid_argument("singlecarrier::modulate_coded: 1 to " + std::to_string(MAX_CODEWORDS) + " codewords of the mode's coded bits");
    const Band& b = band(m);
    const auto* points = constellation::find(m.constellation);
    if (!points) throw std::invalid_argument("no constellation " + std::string(m.constellation));
    const auto l = layout(n_data(m, n_cw), b);
    auto a = known_symbols(m, n_cw);
    for (std::size_t s = 0, j = 0; s < a.size(); ++s) {
        if (!l.is_data[s]) continue;
        const int cw = static_cast<int>(j) % n_cw, at = static_cast<int>(j) / n_cw * bits;
        std::size_t v = 0;
        for (int i = 0; i < bits; ++i) v = v << 1 | (coded[static_cast<std::size_t>(cw)][coded_of(at + i, m.coded_bits)] & 1);
        a[s] = cf(points->points[v]);
        ++j;
    }
    const auto x = shape(a, m.headroom, b);
    auto out = front::tones_ahead(front::OFDM_GRID, front::FAMILY[static_cast<std::size_t>(b.front)], full_level(m));
    if (!with_front) out.clear();
    const std::size_t head = out.size();
    out.resize(head + static_cast<std::size_t>(body_samples(m, n_cw) + config::LEADOUT_SAMPLES), 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double ph = 2 * PI * std::fmod(b.fc * static_cast<double>(i) / FS, 1.0);
        out[head + i] = std::numbers::sqrt2 * (x[i].real() * std::cos(ph) - x[i].imag() * std::sin(ph));
    }
    return out;
}

// --- a section of a burst ---------------------------------------------------------------

// singlecarrier.py LINE_RATIO, LINE_NEAR_HZ, LINE_S, LINES, LINE_EDGE
constexpr double LINE_RATIO = 16.0, LINE_NEAR_HZ = 60.0, LINE_S = 0.4;
constexpr int LINES = 4, LINE_EDGE = 7;

DATA2G_SIMD_CLONES void window(cf* __restrict o, const cf* __restrict z, const float* __restrict w, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) o[i] = {z[i].real() * w[i], z[i].imag() * w[i]};
}

DATA2G_SIMD_CLONES void powers(float* __restrict p, const cf* __restrict f, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) p[i] = f[i].real() * f[i].real() + f[i].imag() * f[i].imag();
}

double hann(std::size_t i, std::size_t m) {  // np.hanning(m + 2)[1:-1][i]
    return 0.5 - 0.5 * std::cos(2 * PI * static_cast<double>(i + 1) / static_cast<double>(m + 1));
}

// z less the steady carriers in it, looked for where `look` is 1 (singlecarrier.py without_lines)
void without_lines(std::vector<cf>& z, double rate, const std::vector<double>& look) {
    const auto n = z.size(), N = dsp::next_fast_len(n);
    const auto near = std::max<std::size_t>(4, static_cast<std::size_t>(std::nearbyint(LINE_NEAR_HZ * static_cast<double>(N) / rate)));
    if (n < 2 * near + 1) return;
    std::vector<float> win(n), p(N);
    for (std::size_t i = 0; i < n; ++i) win[i] = static_cast<float>(hann(i, n) * look[i]);
    std::vector<double> up(N + 1);
    std::vector<cf> f(N);
    for (int line = 0; line < LINES; ++line) {
        window(f.data(), z.data(), win.data(), n);
        std::fill(f.begin() + static_cast<std::ptrdiff_t>(n), f.end(), cf(0));
        dsp::fft_rows_into(f.data(), f.data(), 1, N, true);
        powers(p.data(), f.data(), N);
        for (std::size_t i = 0; i < N; ++i) up[i + 1] = up[i] + p[i];
        const auto around = [&](std::size_t i, std::size_t m) {  // the sum of p over i - m .. i + m, round the end
            const auto to = [&](std::size_t q) { return q > N ? up[N] + up[q - N] : up[q]; };
            return i < m ? up[N] - up[i + N - m] + up[i + m + 1] : to(i + m + 1) - up[i - m];
        };
        std::size_t k = 0;
        double best = -1.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double mean = (around(i, near) - around(i, 3)) / static_cast<double>(2 * near - 6), q = p[i] / std::max(mean, 1e-30);
            if (q > best) best = q, k = i;
        }
        if (best < LINE_RATIO) return;
        const auto lg = [&](std::size_t i) { return std::log(std::max(static_cast<double>(p[i % N]), 1e-30)); };
        const double a = lg(k + N - 1), b = lg(k), c = lg(k + 1);
        const double turn = (static_cast<double>(k) + 0.5 * (a - c) / (a - 2 * b + c)) / static_cast<double>(N);
        // there: the carrier, followed over LINE_S; `sum`: what of that window is in
        const auto half = static_cast<std::size_t>(std::nearbyint(LINE_S * rate / 2)), taps = 2 * half + 1, len = dsp::next_fast_len(n + taps - 1);
        std::vector<cd> x(len), h(len), tone(n);
        for (std::size_t i = 0; i < n; ++i) {
            tone[i] = std::polar(1.0, 2 * PI * turn * static_cast<double>(i));
            x[i] = cd(z[i]) * std::conj(tone[i]);
        }
        std::vector<double> sum(taps + 1);
        for (std::size_t i = 0; i < taps; ++i) h[i] = hann(i, taps), sum[i + 1] = sum[i] + h[i].real();
        x = dsp::fft(x, true), h = dsp::fft(h, true);
        for (std::size_t i = 0; i < len; ++i) x[i] *= h[i];
        x = dsp::fft(x, false);
        for (std::size_t i = 0; i < n; ++i) {
            const double in = sum[std::min(taps, i + half + 1)] - sum[i + half + 1 > n ? i + half + 1 - n : 0];
            z[i] -= cf(x[i + half] / in * tone[i]);
        }
    }
}

class Rx {
public:
    // blocks: its data blocks [b0, b1). like: the chunk before's (null: none); after: take the channel's shape from
    // these instead of looking for it.
    Rx(std::span<const double> y, std::int64_t at, double cfo, const Mode& m, const Layout& l, int b0, int b1,
       const Seen* like, std::span<const Seen> after)
        : air_(air(band(m))), band_(band(m)), gain_(m.clip_gain), clip_var_(m.clip_var), density_(density(band_)), cfo(cfo) {
        const int NU = band_.nu, PAD = band_.pad, SEG = band_.seg;
        const auto B0 = static_cast<std::size_t>(b0), B1 = static_cast<std::size_t>(b1);
        const int total = static_cast<int>(l.is_data.size());
        const int lo = b0 ? l.starts[B0] - NU : 0, hi = l.starts[B1 - 1] + l.lens[B1 - 1] + NU;
        sym0 = lo, sym1 = hi;
        cut0_ = lo > 0, cut1_ = hi < total;
        data0 = std::accumulate(l.lens.begin(), l.lens.begin() + b0, 0);
        is_data.assign(l.is_data.begin() + lo, l.is_data.begin() + hi);
        for (int b = b0, d = 0; b < b1; ++b) {
            starts.push_back(l.starts[static_cast<std::size_t>(b)] - lo);
            lens.push_back(l.lens[static_cast<std::size_t>(b)]);
            data_at.push_back(d);
            d += lens.back();
        }
        std::vector<int> words = {0};
        for (const int h : l.heads) words.push_back(h + HDR);
        for (std::size_t b = 0; b < l.starts.size(); ++b) words.push_back(l.starts[b] + l.lens[b]);
        std::sort(words.begin(), words.end());
        for (const int w : words)
            if (w >= lo && w < hi) word_at_.push_back(w - lo);

        at += samples(band_, lo);
        n_ = (hi - lo) * OS + 2 * PAD;
        const int up = band_.rs_up, down = band_.rs_down, lead = PAD * down / up, n_fs = n_ * down / up + 8;
        auto z = baseband(y, at - lead, n_fs, band_.fc + cfo, lead, band_, air_, n_);
        double e = 0.0;
        for (const cf& c : z) e += std::norm(c);
        if (!(e > 0)) {  // digital silence (a sound card's dropout): noise in its place, for the fits' sake
            for (int j = 0; j < n_; ++j) z[static_cast<std::size_t>(j)] = cf(std::polar(1.0, 2 * PI * std::fmod(0.6180339887 * j * j, 1.0)));
        }
        without_lines(z, OS * rate(band_), off_words());
        e = 0.0;
        for (const cf& c : z) e += std::norm(c);
        scale_ = std::sqrt(2 * e / n_ * OS);  // (baseband leaves sqrt(2) out)
        r_.resize(z.size());
        const auto k = static_cast<float>(std::sqrt(2.0) / scale_);
        for (std::size_t i = 0; i < z.size(); ++i) r_[i] = z[i] * k;
        if (band_.skirts) beside_ = skirts();
        for (int j = SEG / 2; j < n_; j += SEG) grid_.push_back(time(j));
        if (after.empty())
            find_words(like);
        else
            take(after);
    }

    // (what Seen says of the SNR only for a chunk's: find_words has made n0_read_)
    Seen seen() const {
        Seen s{lag0_, gam_, scale_, n0_, spread_, cfo, 0.0, {}};
        if (!(n0_read_ > 0)) return s;
        const double power = std::max(1.0 / OS - n0_read_ / density_, 1e-3);  // of the signal: r_'s, less the noise that the filter passes
        s.psd = power / n0_read_;
        s.snr.resize(h_.rows * MEASURE_BINS);
        double sum = 0.0;
        for (std::size_t b = 0; b < MEASURE_BINS; ++b) {
            const double f = ((static_cast<double>(b) + 0.5) / MEASURE_BINS - 0.5) / OS;  // cycles a receiver sample
            std::vector<cd> e(h_.cols);
            for (std::size_t l = 0; l < e.size(); ++l) e[l] = std::polar(1.0, -2 * PI * f * (lag0_ + static_cast<double>(l)));
            for (std::size_t i = 0; i < h_.rows; ++i) {
                cd H = 0;
                for (std::size_t l = 0; l < e.size(); ++l) H += cd(h_[i][l]) * e[l];
                sum += s.snr[i * MEASURE_BINS + b] = std::norm(H);
            }
        }
        const double g = OS * power * static_cast<double>(s.snr.size()) / sum;
        for (std::size_t i = 0; i < s.snr.size(); ++i) s.snr[i] *= g / (n0_read_ + g * static_cast<double>(mse_[i / MEASURE_BINS]));
        return s;
    }

    // reestimate, in three so that the fits of every section run side by side: prepare, fit_one(0 .. fits() - 1), finish
    void prepare(std::span<const cf> a, std::span<const float> v);
    int fits() const { return static_cast<int>(cands_.size()); }
    void fit_one(int i) {
        const auto I = static_cast<std::size_t>(i);
        auto& b = bases_[cands_[I]];
        if (!b.n) b = basis(seg_t_, SPREADS[cands_[I]], grid_);
        found_[I] = fit(seen_as_, b, gam_, EM, air_);
    }
    void finish();

    void residual(std::span<const cf> a);  // what equalize starts from: r less all that a says was sent
    // equalize's estimates (variances) of the k <= GROUP data blocks from b on, into x, v at data_at
    void equalize(int b, int k, std::span<const cf> a, std::span<const float> v, cf* x, float* var) const;

    int sym0, sym1, data0;  // its symbols in the burst, its first data symbol of the burst's
    std::vector<std::uint8_t> is_data;
    std::vector<int> starts, lens, data_at;  // data blocks: symbols, and data symbols, of its own

private:
    const Air& air_;
    const Band& band_;
    double gain_, clip_var_, density_;
    bool cut0_, cut1_;
    int n_ = 0;
    std::vector<int> word_at_;
    std::vector<cf> r_, e_, s_;    // received; less what was sent; what was sent
    std::vector<float> w_;         // 1 / noise a sample
    std::vector<double> sv_;       // unknown energy a sample
    std::vector<double> grid_, seg_t_;
    double scale_ = 0, n0_ = 0, spread_ = 0, beside_ = 0;
    int lag0_ = 0;
    std::vector<double> gam_;
    double n0_read_ = 0.0;         // singlecarrier.Rx.n0_read
    Mat<cf> h_;                    // (grid, taps)
    std::vector<float> mse_;
    std::array<Basis, SPREADS.size()> bases_;  // reestimate's: its times never change
    std::vector<std::size_t> cands_;
    std::vector<Fit> found_;
    Observed seen_as_;

public:
    double cfo, words = 0.0;       // words: how far the known words stand out

private:
    double time(double j) const { return (j - band_.pad) / (OS * rate(band_)); }
    std::vector<double> off_words() const;
    double skirts() const;
    void find_words(const Seen* like);
    void take(std::span<const Seen> after);
    std::vector<cf> sent(std::span<const cf> a) const;
    std::vector<cf> through(const std::vector<cf>& s) const;
    std::vector<double> spread_energy() const;  // sv_ through the taps' powers
    // grid row and fraction of sample j (_h_at)
    std::pair<std::size_t, float> place(int j) const {
        const int SEG = band_.seg;
        const double x = clip(static_cast<double>(j - SEG / 2) / SEG, 0, static_cast<double>(grid_.size()) - 1.001);
        const auto i = static_cast<std::size_t>(x);
        return {i, static_cast<float>(x - static_cast<double>(i))};
    }
};

std::vector<double> Rx::off_words() const {  // _off_words
    const int half = LINE_EDGE / 2;
    double sum = 0.0;
    for (int e = 0; e < LINE_EDGE; ++e) sum += hann(static_cast<std::size_t>(e), LINE_EDGE);
    std::vector<double> look(static_cast<std::size_t>(n_), 1.0);
    for (const int k : word_at_)
        for (int j = band_.pad + OS * k - OS / 2; j < band_.pad + OS * (k + band_.nu) - OS / 2; ++j)
            for (int e = 0; e < LINE_EDGE; ++e)
                if (const int at = j + e - half; at >= 0 && at < n_)
                    look[static_cast<std::size_t>(at)] -= hann(static_cast<std::size_t>(e), LINE_EDGE) / sum;
    return look;
}

double Rx::skirts() const {  // _skirts
    const auto n = static_cast<std::size_t>(n_);
    std::vector<cd> x(n);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double w = 0.5 - 0.5 * std::cos(2 * PI * static_cast<double>(i) / static_cast<double>(n - 1));  // np.hanning
        x[i] = cd(r_[i]) * w, sum += w * w;
    }
    x = dsp::fft(x, true);
    const double bin = OS * rate(band_) / n_, near = rate(band_) * (1 + band_.rolloff) / 2 + SKIRT_NEAR_HZ, far = rx_cut(band_) - SKIRT_FAR_HZ;
    double least = std::numeric_limits<double>::infinity();
    for (const bool up : {false, true}) {
        double p = 0.0;
        int k = 0;
        for (int i = 1; i <= (n_ - 1) / 2; ++i)
            if (const double f = i * bin; f > near && f < far) p += std::norm(x[static_cast<std::size_t>(up ? i : n_ - i)]), ++k;
        least = std::min(least, p / (sum * k));
    }
    return least;
}

void Rx::find_words(const Seen* like) {  // _words, _word_model
    const int NU = band_.nu, SPAN = band_.span, PAD = band_.pad, EARLY = band_.early, LAGS = lags_of(band_), OBS = obs_of(band_);
    const auto NL = static_cast<std::size_t>(LAGS), NO = static_cast<std::size_t>(OBS);
    const auto nw = word_at_.size();
    const int ns = static_cast<int>(air_.s.size());
    double ss = 0.0;
    std::vector<cf> s;
    for (const cd& x : air_.s) ss += std::norm(x), s.emplace_back(x);
    std::vector<cf> padded(static_cast<std::size_t>(n_ + 2 * (LAGS + ns)), cf(0));  // (zeros past either end)
    const int off = LAGS + ns;
    std::copy(r_.begin(), r_.end(), padded.begin() + off);
    Mat<cd> c(nw, NL);
    for (std::size_t i = 0; i < nw; ++i)
        for (int l = 0; l < LAGS; ++l)
            c[i][static_cast<std::size_t>(l)] =
                cdot(s.data(), padded.data() + off + PAD + OS * (word_at_[i] - SPAN) + l - EARLY, static_cast<std::size_t>(ns)) / ss;
    std::vector<double> gap;
    for (std::size_t i = 1; i < nw; ++i) gap.push_back((word_at_[i] - word_at_[i - 1]) / rate(band_));
    auto sorted = gap;
    std::sort(sorted.begin(), sorted.end());
    const double usual = sorted.size() % 2 ? sorted[sorted.size() / 2] : (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]) / 2;
    cd turn = 0.0;
    for (std::size_t i = 1; i < nw; ++i)
        if (std::abs(gap[i - 1] - usual) < 1e-9)
            for (std::size_t l = 0; l < NL; ++l) turn += c[i][l] * std::conj(c[i - 1][l]);
    const double f = std::arg(turn) / (2 * PI * usual);
    cfo += f;
    for (int j = 0; j < n_; ++j) r_[static_cast<std::size_t>(j)] *= cf(std::polar(1.0, -2 * PI * f * time(j)));

    std::vector<double> p(NL), q(NL), floor(NL);
    for (std::size_t l = 0; l < NL; ++l) {
        for (std::size_t i = 0; i < nw; ++i) p[l] += std::norm(c[i][l]);
        p[l] /= static_cast<double>(nw);
    }
    const double top = *std::max_element(p.begin(), p.end());
    words = top / dsp::quantile({p.begin(), p.end()}, 0.5);
    auto peak = [&] {
        for (std::size_t l = 0; l < NL; ++l) q[l] = p[l] == top ? p[l] : 0.0;
    };
    peak();
    for (int it = 0; it < 4; ++it) {
        std::vector<double> rest(NL);
        for (int l = 0; l < LAGS; ++l) {
            double far = 0.0;
            for (int k = 0; k < LAGS; ++k)
                far += std::min(static_cast<double>(std::abs(l - k)) / (OS * NU), 1.0) / NU * q[static_cast<std::size_t>(k)];
            floor[static_cast<std::size_t>(l)] = far / OS;
            rest[static_cast<std::size_t>(l)] = p[static_cast<std::size_t>(l)] - far / OS;
        }
        const double low = std::max(dsp::quantile(rest, 0.2), 0.0);
        bool any = false;
        for (std::size_t l = 0; l < NL; ++l) {
            const double fl_ = floor[l] + low;
            q[l] = p[l] > std::max(fl_ * (1 + 5 / std::sqrt(static_cast<double>(nw))), 0.01 * top) ? p[l] - fl_ : 0.0;
            any = any || q[l] != 0.0;
        }
        if (!any) peak();
    }
    int on0 = 0, on1 = LAGS - 1;
    while (on0 < LAGS - 1 && q[static_cast<std::size_t>(on0)] == 0.0) ++on0;
    while (on1 > on0 && q[static_cast<std::size_t>(on1)] == 0.0) --on1;
    const int l0 = std::max(0, on0 - band_.around), l1 = std::min(LAGS, on1 + 1 + band_.around), nt = l1 - l0;
    lag0_ = l0 - EARLY;
    std::vector<double> gam(static_cast<std::size_t>(nt));
    const double q_top = *std::max_element(q.begin(), q.end());
    for (int l = l0; l < l1; ++l) gam[static_cast<std::size_t>(l - l0)] = std::max(q[static_cast<std::size_t>(l)], 1e-3 * q_top);

    Mat<cf> Y(nw, NO);
    std::vector<double> t(nw);
    for (std::size_t i = 0; i < nw; ++i) {
        t[i] = (word_at_[i] + NU / 2.0) / rate(band_);
        for (int o = 0; o < OBS; ++o)
            Y[i][static_cast<std::size_t>(o)] = r_[static_cast<std::size_t>(std::clamp(PAD + OS * word_at_[i] + o + OBS0, 0, n_ - 1))];
    }
    const auto NT = static_cast<std::size_t>(nt);
    // the words as seen at a noise n0 besides `leak` times what gam puts there
    auto observed = [&](double n0, double leak, const std::vector<double>& g) {
        Observed o{static_cast<int>(nw), nt, true, std::vector<cf>(NT * NT), std::vector<cf>(nw * NT), 0.0};
        std::vector<cd> G(NT * NT), b(nw * NT);
        std::vector<double> Gr(NT * NT), Gi(NT * NT), br(nw * NT), bi(nw * NT);
        for (std::size_t k = 0; k < NO; ++k) {
            double v = n0;
            for (std::size_t l = 0; l < NT; ++l) v += leak * air_.leak[k][l + static_cast<std::size_t>(l0)] * g[l];
            const double w = 1 / v;
            const double *re = air_.S_re[k] + l0, *im = air_.S_im[k] + l0;
            for (std::size_t i = 0; i < NT; ++i)
                add_turned(Gr.data() + i * NT + i, Gi.data() + i * NT + i, re + i, im + i, re[i] * w, -im[i] * w, NT - i);
            for (std::size_t s_ = 0; s_ < nw; ++s_) {  // conj(S) Y
                const cd y = cd(Y[s_][k]) * w;
                add_turned(br.data() + s_ * NT, bi.data() + s_ * NT, re, im, y.real(), -y.imag(), NT);
            }
            for (std::size_t s_ = 0; s_ < nw; ++s_) o.yy += w * std::norm(Y[s_][k]) - std::log(w);
        }
        for (std::size_t i = 0; i < G.size(); ++i) G[i] = {Gr[i], Gi[i]};
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = {br[i], -bi[i]};
        for (std::size_t i = 0; i < NT; ++i)
            for (std::size_t j = i; j < NT; ++j) o.G[i * NT + j] = cf(G[i * NT + j]), o.G[j * NT + i] = std::conj(cf(G[i * NT + j]));
        for (std::size_t i = 0; i < b.size(); ++i) o.b[i] = cf(b[i]);
        return o;
    };
    struct Try { double spread, n0; Fit f; };
    auto best_of = [&](std::vector<Try>& tries) {  // (fills in their fits)
        // the spreads share a noise level, and with it all but the basis
        const bool shared = std::all_of(tries.begin(), tries.end(), [&](const Try& a) { return a.n0 == tries[0].n0; });
        Observed one;
        Whitened first;
        if (shared) one = observed(tries[0].n0, 1.0, gam), whiten(one, gam, first);
        pool::parallel_for(tries.size(), [&](std::size_t i) {
            const auto B = basis(t, tries[i].spread, {});
            tries[i].f = shared ? fit(one, B, gam, WORD_EM, air_, &first) : fit(observed(tries[i].n0, 1.0, gam), B, gam, WORD_EM, air_);
        });
        return *std::max_element(tries.begin(), tries.end(), [](const Try& a, const Try& b) { return a.f.ev < b.f.ev; });
    };
    auto smooth = [&](const Fit& g) {
        const double m = *std::max_element(g.gam.begin(), g.gam.end());
        for (std::size_t l = 0; l < NT; ++l) gam[l] = g.gam[l] + 1e-3 * m;
    };
    Try best;
    if (!like) {
        std::vector<Try> v;
        for (const double x : {10., 15., 20., 25., 30., 35.}) v.push_back({1.2, std::pow(10, -x / 10), {}});
        best = best_of(v);
        smooth(best.f);
        v.clear();
        for (const double sp : SPREADS) v.push_back({sp, best.n0, {}});
        best = best_of(v);
    } else {
        const auto i = std::find(SPREADS.begin(), SPREADS.end(), like->spread) - SPREADS.begin();
        const double n0 = like->n0 / density_ * (like->scale / scale_) * (like->scale / scale_);
        std::vector<Try> v;
        for (auto k = std::max<std::ptrdiff_t>(0, i - 1); k < std::min<std::ptrdiff_t>(SPREADS.size(), i + 2); ++k)
            v.push_back({SPREADS[static_cast<std::size_t>(k)], n0, {}});
        best = best_of(v);
        smooth(best.f);
    }
    std::vector<Try> v;
    for (const double x : N0_STEPS) v.push_back({best.spread, best.n0 * x, {}});
    best = best_of(v);
    {  // where the evidence peaks between those steps: for measure alone (a step is 2 dB)
        std::size_t i = 0;
        while (v[i].n0 != best.n0) ++i;
        i = std::clamp<std::size_t>(i, 1, v.size() - 2);
        const double lo = v[i - 1].f.ev, mid = v[i].f.ev, hi = v[i + 1].f.ev, bend = lo - 2 * mid + hi;
        const double off = bend < 0 ? (lo - hi) / (2 * bend) : 0.0;
        n0_read_ = std::max(v[i].n0 * density_ * std::pow(N0_STEPS[3], std::clamp(off, -1.5, 1.5)), beside_);
    }
    spread_ = best.spread;
    n0_ = std::max(best.n0 * density_, beside_);
    auto got = fit(observed(n0_, density_, best.f.gam), basis(t, spread_, grid_), best.f.gam, 1, air_);
    h_ = std::move(got.h), mse_ = std::move(got.mse), gam_ = std::move(got.gam);
}

void Rx::take(std::span<const Seen> after) {  // Rx.after
    int lo = after[0].lag0, hi = lo;
    std::vector<double> spreads;
    for (const auto& s : after) {
        lo = std::min(lo, s.lag0), hi = std::max(hi, s.lag0 + static_cast<int>(s.gam.size()));
        spreads.push_back(s.spread);
    }
    lag0_ = lo;
    gam_.assign(static_cast<std::size_t>(hi - lo), 0.0);
    n0_ = 0.0;
    for (const auto& s : after) {
        const double k = (s.scale / scale_) * (s.scale / scale_) / static_cast<double>(after.size());
        for (std::size_t i = 0; i < s.gam.size(); ++i) gam_[static_cast<std::size_t>(s.lag0 - lo) + i] += s.gam[i] * k;
        n0_ += s.n0 * k;
    }
    std::sort(spreads.begin(), spreads.end());
    spread_ = spreads[spreads.size() / 2];
}

// symbols at gain a (data) through the pulse, from receiver sample 0
DATA2G_SIMD_CLONES void pulse_through(const cf* a, int n_sym, const float* g, int ng, cf* out, int n, int PAD, int SPAN) {
    for (int k = 0; k < n_sym; ++k) {
        const int j0 = PAD + OS * (k - SPAN), lo = std::max(0, -j0), hi = std::min(ng, n - j0);
        const float re = a[k].real(), im = a[k].imag();
        float* __restrict o = fl(out + j0);
        for (int i = lo; i < hi; ++i) o[2 * i] += g[i] * re, o[2 * i + 1] += g[i] * im;
    }
}

std::vector<cf> Rx::sent(std::span<const cf> a) const {
    std::vector<cf> b(a.begin(), a.end()), s(static_cast<std::size_t>(n_), cf(0));
    for (std::size_t i = 0; i < b.size(); ++i)
        if (is_data[i]) b[i] *= static_cast<float>(gain_);
    pulse_through(b.data(), static_cast<int>(b.size()), air_.gf.data(), static_cast<int>(air_.gf.size()), s.data(), n_, band_.pad, band_.span);
    return s;
}

DATA2G_SIMD_CLONES void add_path(cf* __restrict out, const cf* __restrict s, cf h, cf dh, float f0, int n, float step) {
    float* __restrict o = fl(out);
    const float* __restrict q = fl(s);
    for (int j = 0; j < n; ++j) {
        const float f = f0 + static_cast<float>(j) * step;
        const float a = h.real() + f * dh.real(), b = h.imag() + f * dh.imag();
        o[2 * j] += a * q[2 * j] - b * q[2 * j + 1];
        o[2 * j + 1] += a * q[2 * j + 1] + b * q[2 * j];
    }
}

std::vector<cf> Rx::through(const std::vector<cf>& s) const {
    const int SEG = band_.seg, LAGS = lags_of(band_);
    // (s is zero by its ends, so np.roll's wrap is nothing)
    std::vector<cf> padded(static_cast<std::size_t>(n_ + 2 * LAGS), cf(0)), out(static_cast<std::size_t>(n_), cf(0));
    std::copy(s.begin(), s.end(), padded.begin() + LAGS);
    for (int j = 0; j < n_;) {  // stretches between grid points; the taps hold still before the first and past the last
        const int g = j < SEG / 2 ? -1 : (j - SEG / 2) / SEG, end = std::min(n_, SEG / 2 + (g + 1) * SEG);
        const bool flat = g < 0 || g + 1 >= static_cast<int>(grid_.size());
        const auto [i, f] = place(j);
        for (std::size_t l = 0; l < gam_.size(); ++l) {
            if (!(gam_[l] > 0)) continue;
            cf h = h_[i][l], dh = h_[i + 1][l] - h;
            if (flat) h += f * dh, dh = 0;
            add_path(out.data() + j, padded.data() + LAGS + j - lag0_ - static_cast<int>(l), h, dh, flat ? 0.0f : f, end - j, 1.0f / static_cast<float>(SEG));
        }
        j = end;
    }
    return out;
}

std::vector<double> Rx::spread_energy() const {
    std::vector<double> k(static_cast<std::size_t>(n_), 0.0);
    for (std::size_t l = 0; l < gam_.size(); ++l) {
        if (gam_[l] == 0.0) continue;
        const auto d = static_cast<std::size_t>((lag0_ + static_cast<int>(l) + n_) % n_), n = k.size();  // (np.roll)
        add_scaled(k.data() + d, sv_.data(), gam_[l], n - d);
        add_scaled(k.data(), sv_.data() + (n - d), gam_[l], d);
    }
    return k;
}

void Rx::prepare(std::span<const cf> a, std::span<const float> v) {
    const int PAD = band_.pad, SEG = band_.seg, LAGS = lags_of(band_), MORE = PAD / OS;
    s_ = sent(a);
    // unknown energy a sample; past a cut nothing is known of what is on air
    const auto more = static_cast<std::size_t>(MORE);
    std::vector<cf> e(v.size() + 2 * more);
    const double g2 = gain_ * gain_;
    for (std::size_t i = 0; i < e.size(); ++i)
        e[i] = static_cast<float>((i < more ? cut0_ : i >= v.size() + more ? cut1_ : v[i - more]) * g2);
    std::vector<cf> sv(static_cast<std::size_t>(n_ + PAD), cf(0));
    pulse_through(e.data(), static_cast<int>(e.size()), air_.g2.data(), static_cast<int>(air_.g2.size()), sv.data(), n_ + PAD, PAD, band_.span);
    sv_.resize(static_cast<std::size_t>(n_));
    for (std::size_t i = 0; i < sv_.size(); ++i) sv_[i] = sv[i + static_cast<std::size_t>(PAD)].real();

    const int segs = n_ / SEG, nt = static_cast<int>(gam_.size());
    const auto NT = static_cast<std::size_t>(nt);
    if (seg_t_.empty())
        for (int s = 0; s < segs; ++s) seg_t_.push_back(time(s * SEG + (SEG - 1) / 2.0));
    const auto kern = spread_energy();
    const double clip_e = clip_var_ * std::accumulate(gam_.begin(), gam_.end(), 0.0);
    auto& o = seen_as_;
    o = {segs, nt, false, std::vector<cf>(static_cast<std::size_t>(segs) * NT * NT), std::vector<cf>(static_cast<std::size_t>(segs) * NT), 0.0};
    std::vector<cf> padded(static_cast<std::size_t>(n_ + 2 * (LAGS + 1)), cf(0));
    std::copy(s_.begin(), s_.end(), padded.begin() + LAGS + 1);
    const cf* s0 = padded.data() + LAGS + 1 - lag0_;  // s0[j - l]: what tap l has at sample j
    for (int s = 0; s < segs; ++s) {
        double w = 0.0, yy = 0.0;
        for (int j = s * SEG; j < (s + 1) * SEG; ++j) {
            const auto J = static_cast<std::size_t>(j);
            w += 1 / (n0_ + density_ * (kern[J] + clip_e));
            yy += std::norm(r_[J]);
        }
        w /= SEG;
        o.yy += w * yy - SEG * std::log(w);
        const auto S = static_cast<std::size_t>(s);
        cf* G = o.G.data() + S * NT * NT;
        const cf* at = s0 + s * SEG;
        // G[p, q] = sum conj(s[j - p]) s[j - q]: down a diagonal, one sample in and one out
        for (std::size_t q = 0; q < NT; ++q) {
            cd g = cdot(at, at - q, static_cast<std::size_t>(SEG));
            for (std::size_t p = 0; p + q < NT; ++p) {
                const cf z = cf(g * w);
                G[p * NT + p + q] = z, G[(p + q) * NT + p] = std::conj(z);
                const auto P = static_cast<std::ptrdiff_t>(p), Q = static_cast<std::ptrdiff_t>(p + q);
                g += std::conj(cd(at[-1 - P])) * cd(at[-1 - Q]) - std::conj(cd(at[SEG - 1 - P])) * cd(at[SEG - 1 - Q]);
            }
            o.b[S * NT + q] = cf(cdot(at - q, r_.data() + s * SEG, static_cast<std::size_t>(SEG)) * w);
        }
    }
    const auto i = static_cast<std::size_t>(std::find(SPREADS.begin(), SPREADS.end(), spread_) - SPREADS.begin());
    cands_ = {i};
    found_.assign(cands_.size(), {});
}

void Rx::finish() {
    std::size_t best = 0;
    for (std::size_t i = 1; i < found_.size(); ++i)
        if (found_[i].ev > found_[best].ev + 2) best = i;
    spread_ = SPREADS[cands_[best]];
    h_ = std::move(found_[best].h), mse_ = std::move(found_[best].mse), gam_ = std::move(found_[best].gam);
    const int PAD = band_.pad;
    // thermal noise: what is left where the symbols are surest
    const auto t = through(s_);
    const auto q = spread_energy();
    double num = 0.0, den = 0.0;
    for (int j = PAD; j < n_ - PAD; ++j) {
        const auto J = static_cast<std::size_t>(j);
        const double u = 1 / (n0_ + density_ * q[J]), w = u * u;
        num += w * (std::norm(r_[J] - t[J]) - q[J]), den += w;
    }
    const double n0 = density_ * (num / den - clip_var_ * std::accumulate(gam_.begin(), gam_.end(), 0.0));
    n0_ = std::max(clip(n0, 0.25 * n0_, 4 * n0_), beside_);
}

void Rx::residual(std::span<const cf> a) {
    const int SEG = band_.seg;
    const auto t = through(sent(a));
    e_.resize(r_.size()), w_.resize(r_.size());
    for (int j = 0; j < n_; ++j) {
        const auto J = static_cast<std::size_t>(j);
        e_[J] = r_[J] - t[J];
        // np.interp over the grid
        const double x = clip(static_cast<double>(j - SEG / 2) / SEG, 0, static_cast<double>(grid_.size() - 1));
        const auto i = std::min(static_cast<std::size_t>(x), grid_.size() - 2);
        w_[J] = static_cast<float>(1 / (n0_ + mse_[i] + (x - static_cast<double>(i)) * (mse_[i + 1] - mse_[i])));
    }
}

namespace {
// Up to GROUP frames' channels and the work space of their solves.
struct Solver {
    const Frame& f;
    int M, FRAME;                // a frame: receiver samples, symbols
    int k;                       // blocks
    int lens[GROUP];
    std::vector<cf> H, t, D, z;  // (k, EQ_POLY, M) channel polynomials; scratch; (k, FRAME); (k, M)
    std::vector<float> w;        // (k, M)

    Solver(int n, const Frame& of)
        : f(of), M(of.n), FRAME(of.n / OS), k(n), H(size(EQ_POLY * M)), t(size(EQ_POLY * M)), D(size(FRAME)), z(size(M)), w(static_cast<std::size_t>(n * M)) {}
    std::size_t size(int each) const { return static_cast<std::size_t>(k * each); }
};

// z = w * (d through the channel), a frame a block
DATA2G_SIMD_CLONES void frames_through(Solver& s, const cf* d) {
    const int FRAME = s.FRAME;
    const auto NF = static_cast<std::size_t>(FRAME);
    const int M = s.M;
    const auto NM = static_cast<std::size_t>(M);
    dsp::fft_rows_into(d, s.D.data(), static_cast<std::size_t>(s.k), NF, true);
    std::fill(s.t.begin(), s.t.end(), cf(0));
    for (int b = 0; b < s.k; ++b)
        for (int q = 0; q < EQ_POLY; ++q)
            for (int half = 0; half < 2; ++half) {
                const int at = (b * EQ_POLY + q) * M + half * FRAME;
                mul_add<false>(s.t.data() + at, s.D.data() + b * FRAME, s.H.data() + at, FRAME);
            }
    dsp::fft_rows_into(s.t.data(), s.t.data(), static_cast<std::size_t>(s.k * EQ_POLY), NM, false);
    const Frame& f = s.f;
    for (int b = 0; b < s.k; ++b) {
        float* __restrict o = fl(s.z.data() + b * M);
        const float* __restrict w = s.w.data() + b * M;
        const float *x0 = fl(s.t.data() + b * EQ_POLY * M), *x1 = x0 + 2 * M, *x2 = x1 + 2 * M;
        static_assert(EQ_POLY == 3);
        const float *__restrict U1 = f.U[1].data(), *__restrict U2 = f.U[2].data();
        for (int j = 0; j < M; ++j) {
            const float u1 = U1[j], u2 = U2[j];
            o[2 * j] = w[j] * (x0[2 * j] + u1 * x1[2 * j] + u2 * x2[2 * j]);
            o[2 * j + 1] = w[j] * (x0[2 * j + 1] + u1 * x1[2 * j + 1] + u2 * x2[2 * j + 1]);
        }
    }
}

// out = the adjoint of the channel on s.z, zero past each block's own symbols
DATA2G_SIMD_CLONES void frames_back(Solver& s, cf* out) {
    const int FRAME = s.FRAME;
    const auto NF = static_cast<std::size_t>(FRAME);
    const int M = s.M;
    const auto NM = static_cast<std::size_t>(M);
    const Frame& f = s.f;
    for (int b = 0; b < s.k; ++b)
        for (int q = 0; q < EQ_POLY; ++q) {
            float* __restrict o = fl(s.t.data() + (b * EQ_POLY + q) * M);
            const float* __restrict z = fl(s.z.data() + b * M);
            const float* __restrict u = f.U[q].data();
            for (int j = 0; j < M; ++j) o[2 * j] = z[2 * j] * u[j], o[2 * j + 1] = z[2 * j + 1] * u[j];
        }
    dsp::fft_rows_into(s.t.data(), s.t.data(), static_cast<std::size_t>(s.k * EQ_POLY), NM, true);
    std::fill(s.D.begin(), s.D.end(), cf(0));
    for (int b = 0; b < s.k; ++b)
        for (int q = 0; q < EQ_POLY; ++q)
            for (int half = 0; half < 2; ++half) {
                const int at = (b * EQ_POLY + q) * M + half * FRAME;
                mul_add<true>(s.D.data() + b * FRAME, s.t.data() + at, s.H.data() + at, FRAME);
            }
    dsp::fft_rows_into(s.D.data(), out, static_cast<std::size_t>(s.k), NF, false);
    for (int b = 0; b < s.k; ++b) {
        float* o = fl(out + b * FRAME);
        for (int i = 0; i < 2 * s.lens[b]; ++i) o[i] *= 1.0f / OS;
        std::fill(o + 2 * s.lens[b], o + 2 * FRAME, 0.0f);
    }
}

// out = pre applied to q in the frame's spectrum, zero past each block's own symbols
DATA2G_SIMD_CLONES void frames_solve(Solver& s, const cf* q, const float* pre, cf* out) {
    const int FRAME = s.FRAME;
    const auto NF = static_cast<std::size_t>(FRAME);
    dsp::fft_rows_into(q, s.D.data(), static_cast<std::size_t>(s.k), NF, true);
    float* __restrict d = fl(s.D.data());
    for (int i = 0; i < s.k * FRAME; ++i) d[2 * i] *= pre[i], d[2 * i + 1] *= pre[i];
    dsp::fft_rows_into(s.D.data(), out, static_cast<std::size_t>(s.k), NF, false);
    for (int b = 0; b < s.k; ++b) std::fill(out + b * FRAME + s.lens[b], out + (b + 1) * FRAME, cf(0));
}

// sum of 1 / (x[i] + a), in lanes
inline float sum_inverse(const float* x, float a, int n) {
    float s[8] = {};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; ++k) s[k] += 1.0f / (x[i + k] + a);
    float t = 0;
    for (const float v : s) t += v;
    for (; i < n; ++i) t += 1.0f / (x[i] + a);
    return t;
}

// A mark's `own` (equalize): from the channel's snr a symbol there, and the variances vb (inverses ivb) of the n symbols
DATA2G_SIMD_CLONES float own_precision(const float* snr, int FRAME, const float* vb, int n, float* even_out) {
    float mean = 0;
    for (int i = 0; i < n; ++i) mean += vb[i];
    float even = static_cast<float>(n) / mean;
    auto own_at = [&](float e) { return std::max(static_cast<float>(FRAME) / sum_inverse(snr, e, FRAME) - e, 1e-9f); };
    for (int it = 0; it < EVEN_STEPS; ++it) {
        const float own = own_at(even);
        // sum of 1 / (1 / vb + own) = (n - sum of 1 / (1 + own vb)) / own, but safe for a small own
        float s[8] = {}, left = 0;
        int i = 0;
        for (; i + 8 <= n; i += 8)
            for (int k = 0; k < 8; ++k) s[k] += vb[i + k] / (1.0f + own * vb[i + k]);
        for (const float v : s) left += v;
        for (; i < n; ++i) left += vb[i] / (1.0f + own * vb[i]);
        even = std::max(static_cast<float>(n) / left - own, 1e-9f);
    }
    *even_out = even;
    return own_at(even);
}
}  // namespace

void Rx::equalize(int b0, int k, std::span<const cf> a, std::span<const float> v, cf* x, float* var) const {
    const Frame& f = air_.frame;
    const int PAD = band_.pad, M = f.n, FRAME = M / OS;
    std::vector<int> on;
    for (std::size_t l = 0; l < gam_.size(); ++l)
        if (gam_[l] > 0) on.push_back(static_cast<int>(l));
    const int base = lag0_ + on[0] - (band_.guard ? band_.guard : 12);
    Solver s(k, f);
    const auto SZ = s.size(FRAME);
    std::vector<float> vb(SZ, 1.0f), ivb(SZ, 1.0f), pre(SZ), snr(static_cast<std::size_t>(FRAME));
    float own[GROUP][MARKS];
    std::vector<cf> Hm(static_cast<std::size_t>(k * MARKS * M), cf(0));
    std::vector<float> wm(static_cast<std::size_t>(k * MARKS));
    for (int b = 0; b < k; ++b) {
        const auto B = static_cast<std::size_t>(b0 + b);
        const int n = s.lens[b] = lens[B], k0 = PAD + OS * starts[B] + base;
        for (int j = 0; j < M; ++j) {
            const int at = k0 + j, c = std::clamp(at, 0, n_ - 1);
            const float w = s.w[static_cast<std::size_t>(b * M + j)] = w_[static_cast<std::size_t>(c)];
            s.z[static_cast<std::size_t>(b * M + j)] = at == c ? e_[static_cast<std::size_t>(c)] * w : cf(0);
        }
        for (int q = 0; q < MARKS; ++q) {
            const int c = std::clamp(k0 + f.at[q], 0, n_ - 1);
            const auto [i, fr] = place(c);
            wm[static_cast<std::size_t>(b * MARKS + q)] = w_[static_cast<std::size_t>(c)];
            cf* H = Hm.data() + (b * MARKS + q) * M;
            for (const int l : on)
                H[lag0_ + l - base] = h_[i][static_cast<std::size_t>(l)] * (1 - fr) + h_[i + 1][static_cast<std::size_t>(l)] * fr;
        }
        float mean = 0;
        const float* vs = v.data() + starts[B];
        for (int i = 0; i < n; ++i) mean += vs[i];
        const float least = std::max(V_MIN, V_FLOOR * mean / static_cast<float>(n));
        for (int i = 0; i < n; ++i) {
            const auto I = static_cast<std::size_t>(b * FRAME + i);
            vb[I] = std::max(vs[i], least), ivb[I] = 1 / vb[I];
        }
    }
    dsp::fft_rows_into(Hm.data(), Hm.data(), static_cast<std::size_t>(k * MARKS), static_cast<std::size_t>(M), true);
    const auto g = static_cast<float>(gain_);
    for (int b = 0; b < k; ++b) {
        float* p = pre.data() + b * FRAME;
        for (int q = 0; q < MARKS; ++q) {
            cf* H = Hm.data() + (b * MARKS + q) * M;
            for (int j = 0; j < M; ++j) {
                const cf z = air_.spectrum[static_cast<std::size_t>(j)] * g;
                H[j] = {H[j].real() * z.real() - H[j].imag() * z.imag(), H[j].real() * z.imag() + H[j].imag() * z.real()};
            }
            const float w = wm[static_cast<std::size_t>(b * MARKS + q)] / OS;
            for (int i = 0; i < FRAME; ++i) snr[static_cast<std::size_t>(i)] = (std::norm(H[i]) + std::norm(H[i + FRAME])) * w;
            float even;
            own[b][q] = -std::log(own_precision(snr.data(), FRAME, vb.data() + b * FRAME, s.lens[b], &even));
            for (int i = 0; i < FRAME; ++i) p[i] += 1.0f / (snr[static_cast<std::size_t>(i)] + even) / MARKS;
            for (int r = 0; r < EQ_POLY; ++r)
                axpy(fl(s.H.data() + (b * EQ_POLY + r) * M), fl(H), f.fit[r][q], 2 * M);
        }
    }
    std::vector<cf> d(SZ, cf(0)), res(SZ), z(SZ), p(SZ, cf(0)), q(SZ);
    frames_back(s, res.data());
    double rz[GROUP] = {};
    for (int step = 0; step <= EQ_STEPS; ++step) {
        frames_solve(s, res.data(), pre.data(), z.data());
        bool going[GROUP] = {}, any = false;
        for (int b = 0; b < k; ++b) {
            const int o = b * FRAME;
            const double now = dot(res.data() + o, z.data() + o, static_cast<std::size_t>(FRAME));
            const auto be = static_cast<float>(step ? now / std::max(rz[b], 1e-30) : 0.0);
            for (int i = o; i < o + FRAME; ++i) p[static_cast<std::size_t>(i)] = z[static_cast<std::size_t>(i)] + be * p[static_cast<std::size_t>(i)];
            rz[b] = now;
            going[b] = now > EQ_TOL * s.lens[b];
            any = any || going[b];
        }
        if (!any) break;
        frames_through(s, p.data());
        frames_back(s, q.data());
        for (int b = 0; b < k; ++b) {
            if (!going[b]) continue;
            const int o = b * FRAME;
            for (int i = o; i < o + s.lens[b]; ++i) q[static_cast<std::size_t>(i)] += p[static_cast<std::size_t>(i)] * ivb[static_cast<std::size_t>(i)];
            const auto al = static_cast<float>(rz[b] / std::max(dot(p.data() + o, q.data() + o, static_cast<std::size_t>(FRAME)), 1e-30));
            axpy(fl(d.data() + o), fl(p.data() + o), al, 2 * FRAME);
            axpy(fl(res.data() + o), fl(q.data() + o), -al, 2 * FRAME);
        }
    }
    for (int b = 0; b < k; ++b) {
        const auto B = static_cast<std::size_t>(b0 + b);
        for (int i = 0, m = 0; i < s.lens[b]; ++i) {
            const auto I = static_cast<std::size_t>(b * FRAME + i), at = static_cast<std::size_t>(data_at[B] + i);
            auto mark = [&](int q_) { return static_cast<float>(f.at[q_] + base) / OS; };
            while (m < MARKS - 2 && static_cast<float>(i) >= mark(m + 1)) ++m;
            const float u = std::clamp((static_cast<float>(i) - mark(m)) / (mark(m + 1) - mark(m)), 0.0f, 1.0f);
            const float e = std::exp(own[b][m] + u * (own[b][m + 1] - own[b][m]));
            x[at] = a[static_cast<std::size_t>(starts[B] + i)] + d[I] * (1 + e * ivb[I]);
            var[at] = e + static_cast<float>(clip_var_);
        }
    }
}

// --- the turbo decoder ------------------------------------------------------------------

Turbo::Turbo(const Mode& m, int n_cw, double cfo)
    : mode_(&m), n_cw_(n_cw), cfo_(cfo), lay_(layout(n_data(m, n_cw), band(m))), a_(known_symbols(m, n_cw)) {
    for (std::size_t i = 1; i < lay_.starts.size(); ++i) ends_.push_back(lay_.starts[i]);
    ends_.push_back(static_cast<int>(lay_.is_data.size()));
    for (const auto d : lay_.is_data) v_.push_back(d);
    const auto n = static_cast<std::size_t>(n_data(m, n_cw));
    ext_.assign(n * static_cast<std::size_t>(m.bits_per_cu), 0.0f);
    x_.assign(n, cf(0));
    var_.assign(n, 1.0f);
}
Turbo::~Turbo() = default;

Reading Turbo::measure() const {
    if (seen_.empty()) throw std::logic_error("singlecarrier::Turbo::measure: no first look yet");
    Reading out{};
    double psd = 0.0;
    std::vector<double> spreads;
    std::map<int, double> gam;  // power by delay, every chunk's summing to 1
    for (const Seen& s : seen_) {
        psd += s.psd / static_cast<double>(seen_.size());
        spreads.push_back(s.spread);
        out.snr.insert(out.snr.end(), s.snr.begin(), s.snr.end());
        const double sum = std::accumulate(s.gam.begin(), s.gam.end(), 0.0);
        for (std::size_t l = 0; l < s.gam.size(); ++l) gam[s.lag0 + static_cast<int>(l)] += s.gam[l] / sum;
    }
    const double fs = OS * rate(band(*mode_));
    out.snr_est = 10 * std::log10(psd * fs / config::SNR_REF_BW_HZ);
    out.spread_hz = dsp::quantile(spreads, 0.5);
    double top = 0.0;
    for (const auto& [lag, g] : gam) top = std::max(top, g);
    std::vector<int> paths;
    for (const auto& [lag, g] : gam)
        if (g > std::pow(10.0, DELAY_DB / 10) * top) paths.push_back(lag);
    out.delay_ms = (paths.back() - paths.front()) / fs * 1000;
    return out;
}
Turbo::Turbo(const Turbo& o)  // all but parts_
    : mode_(o.mode_), n_cw_(o.n_cw_), cfo_(o.cfo_), lay_(o.lay_), ends_(o.ends_), a_(o.a_), v_(o.v_), ext_(o.ext_), x_(o.x_),
      var_(o.var_), looked_(o.looked_), dark_s_(o.dark_s_), seen_(o.seen_) {}
Turbo& Turbo::operator=(const Turbo& o) { return *this = Turbo(o); }
Turbo::Turbo(Turbo&&) noexcept = default;
Turbo& Turbo::operator=(Turbo&&) noexcept = default;

void Turbo::first(std::span<const double> y, std::int64_t at, bool over) {
    const Band& b = band(*mode_);
    const int n = blocks(), CHUNK = b.chunk;
    while (looked_ < n) {
        const int b0 = looked_, b1 = std::min(looked_ + CHUNK, n), lo = std::max(0, b0 - CHUNK), hi = std::min(b1 + AHEAD, n);
        if (!over && static_cast<std::int64_t>(y.size()) < at + samples(band(*mode_), ends_[static_cast<std::size_t>(hi - 1)] + 2 * b.pad / OS)) return;
        Part part{std::make_unique<Rx>(y, at, cfo_, *mode_, lay_, lo, hi, seen_.empty() ? nullptr : &seen_.back(), std::span<const Seen>{}),
                  b0 - lo, b1 - lo};
        seen_.push_back(part.rx->seen());
        cfo_ = part.rx->cfo;
        look({&part, 1}, std::vector<float>(ext_.size(), 0.0f));
        looked_ = b1;
        dark_s_ = part.rx->words < WORDS_MIN ? dark_s_ + (b1 - b0) * (b.nu + b.nd) / rate(b) : 0.0;
    }
}

void Turbo::look(std::span<Part> parts, const std::vector<float>& L) {
    const Points pts = points(*mode_);
    const auto m = static_cast<std::size_t>(pts.m);
    struct Mine {
        std::vector<cf> a, x;
        std::vector<float> v, var;
    };
    std::vector<Mine> mine(parts.size());
    std::vector<std::pair<std::size_t, int>> groups;  // (part, first block)
    for (std::size_t p = 0; p < parts.size(); ++p) {
        const Rx& rx = *parts[p].rx;
        mine[p].a.assign(a_.begin() + rx.sym0, a_.begin() + rx.sym1);
        mine[p].v.assign(v_.begin() + rx.sym0, v_.begin() + rx.sym1);
        const auto n = static_cast<std::size_t>(rx.data_at.back() + rx.lens.back());
        mine[p].x.resize(n), mine[p].var.resize(n);
        for (int b = parts[p].live0; b < parts[p].live1; b += GROUP) groups.emplace_back(p, b);
    }
    auto each = [&](auto f) {  // a group of blocks: equalized, then f(part, block, its first data symbol there)
        pool::parallel_for(parts.size(), [&](std::size_t p) { parts[p].rx->residual(mine[p].a); });
        pool::parallel_for(groups.size(), [&](std::size_t g) {
            const auto [p, b0] = groups[g];
            const int k = std::min(GROUP, parts[p].live1 - b0);
            parts[p].rx->equalize(b0, k, mine[p].a, mine[p].v, mine[p].x.data(), mine[p].var.data());
            for (int b = b0; b < b0 + k; ++b) f(p, static_cast<std::size_t>(b), static_cast<std::size_t>(parts[p].rx->data_at[static_cast<std::size_t>(b)]));
        });
    };
    // Expectation propagation, one step: the constellation's own word on each symbol, as a Gaussian prior for a second look
    each([&](std::size_t p, std::size_t b, std::size_t d) {
        const Rx& rx = *parts[p].rx;
        Mine& s = mine[p];
        const int n = rx.lens[b];
        std::array<cf, ND_MAX> mu;
        std::array<float, ND_MAX> pv;
        demap(pts, s.x.data() + d, s.var.data() + d, L.data() + (static_cast<std::size_t>(rx.data0) + d) * m, n, nullptr, mu.data(), pv.data());
        for (int i = 0; i < n; ++i) {
            const auto I = static_cast<std::size_t>(i), at = static_cast<std::size_t>(rx.starts[b]) + I;
            const float ip = 1 / std::max(pv[I], 1e-6f), iv = 1 / s.var[d + I], q = ip - iv;
            if (q > EP_MIN) {
                s.a[at] = (mu[I] * ip - s.x[d + I] * iv) / q;
                s.v[at] = std::max(1 / q, V_MIN);
            } else {
                s.v[at] = std::max(s.v[at], V_MIN);
            }
        }
    });
    each([&](std::size_t p, std::size_t b, std::size_t d) {
        const Rx& rx = *parts[p].rx;
        const auto at = static_cast<std::size_t>(rx.data0) + d;
        const int n = rx.lens[b];
        std::copy_n(mine[p].x.begin() + static_cast<std::ptrdiff_t>(d), n, x_.begin() + static_cast<std::ptrdiff_t>(at));
        std::copy_n(mine[p].var.begin() + static_cast<std::ptrdiff_t>(d), n, var_.begin() + static_cast<std::ptrdiff_t>(at));
        demap(pts, x_.data() + at, var_.data() + at, L.data() + at * m, n, ext_.data() + at * m, nullptr, nullptr);
    });
}

std::size_t Turbo::x_looked() const {
    return static_cast<std::size_t>(std::accumulate(lay_.lens.begin(), lay_.lens.begin() + looked_, 0));
}

Mat<double> Turbo::soft() const {
    const int m = mode_->bits_per_cu, n = mode_->coded_bits;
    Mat<double> out(static_cast<std::size_t>(n_cw_), static_cast<std::size_t>(n), 0.0);
    for (int j = 0; j < static_cast<int>(x_.size()); ++j)
        for (int b = 0; b < m; ++b)
            out[static_cast<std::size_t>(j % n_cw_)][coded_of(j / n_cw_ * m + b, n)] += ext_[static_cast<std::size_t>(j * m + b)];
    return out;
}

void Turbo::again(std::span<const double> y, std::int64_t at, const Mat<double>& post, std::span<const std::uint8_t> ok) {
    const int m = mode_->bits_per_cu, n = mode_->coded_bits, nb = blocks(), nd = static_cast<int>(x_.size()), CHUNK = band(*mode_).chunk;
    if (post.rows != static_cast<std::size_t>(n_cw_) || post.cols != static_cast<std::size_t>(n) || ok.size() != post.rows)
        throw std::invalid_argument("Turbo::again: a posterior a coded bit, an ok a codeword");
    if (parts_.empty()) {
        const int k = std::max(1, static_cast<int>(std::nearbyint(static_cast<double>(nb) / SECTION)));
        parts_.resize(static_cast<std::size_t>(k));
        pool::parallel_for(parts_.size(), [&](std::size_t p) {
            const int i = static_cast<int>(p), b0 = nb * i / k, b1 = nb * (i + 1) / k;
            const int lo = std::max(0, b0 - MARGIN), hi = std::min(nb, b1 + MARGIN);
            const auto s0 = std::min(static_cast<std::size_t>(b0 / CHUNK), seen_.size() - 1);
            const auto s1 = std::clamp(static_cast<std::size_t>((b1 + CHUNK - 1) / CHUNK), s0 + 1, seen_.size());
            const std::span<const Seen> near(seen_.data() + s0, s1 - s0);
            double cfo = 0.0;
            for (const auto& s : near) cfo += s.cfo / static_cast<double>(near.size());
            parts_[p] = {std::make_unique<Rx>(y, at, cfo, *mode_, lay_, lo, hi, nullptr, near), b0 - lo, b1 - lo};
        });
    }
    std::vector<float> L(ext_.size());
    std::vector<std::uint8_t> tried(post.rows, 0);
    for (std::size_t c = 0; c < post.rows; ++c) tried[c] = std::any_of(post[c], post[c] + post.cols, [](double v) { return v != 0.0; });
    for (int j = 0; j < nd; ++j) {
        const auto c = static_cast<std::size_t>(j % n_cw_);
        for (int b = 0; b < m; ++b) {
            const auto i = static_cast<std::size_t>(j * m + b);
            if (tried[c]) L[i] = std::clamp(static_cast<float>(post[c][coded_of(j / n_cw_ * m + b, n)]) - ext_[i], -LLR_CLIP, LLR_CLIP);
        }
    }
    // trust: the factor on each unconverged codeword's fed-back LLRs that makes its symbols' estimates likeliest
    const Points pts = points(*mode_);
    const auto T = TRUST.size(), C = post.rows;
    std::vector<float> factor(C, 1.0f);
    if (std::any_of(ok.begin(), ok.end(), [](std::uint8_t v) { return v == 0; })) {
        std::vector<int> fail_syms;
        for (int i = 0; i < nd; i += MAX_CODEWORDS * TRUST_EVERY) {
            const int i1 = std::min(nd, i + MAX_CODEWORDS);
            for (int j = i; j < i1; ++j)
                if (!ok[static_cast<std::size_t>(j % n_cw_)]) fail_syms.push_back(j);
        }
        const std::size_t nf = fail_syms.size();
        const std::size_t n_chunks = (nf + 255) / 256;
        Mat<double> evs(n_chunks, C * T, 0.0);
        pool::parallel_for(n_chunks, [&](std::size_t ch) {
            const std::size_t lo = ch * 256, hi = std::min(nf, lo + 256);
            std::vector<cf> fx(hi - lo);
            std::vector<float> fv(hi - lo), fL((hi - lo) * static_cast<std::size_t>(m));
            std::vector<int> fc(hi - lo);
            for (std::size_t u = 0; u < hi - lo; ++u) {
                const int j = fail_syms[lo + u];
                fx[u] = x_[static_cast<std::size_t>(j)];
                fv[u] = var_[static_cast<std::size_t>(j)];
                fc[u] = j % n_cw_;
                std::copy_n(L.data() + j * m, m, fL.data() + u * static_cast<std::size_t>(m));
            }
            float d[MAX_POINTS][LANES], l[MAX_BITS][LANES], tl[MAX_BITS][LANES], xr[LANES], xi[LANES], iv[LANES], best[LANES], sum[LANES], norm[LANES];
            const int cnt = static_cast<int>(hi - lo);
            double* ev = evs[ch];
            for (int i = 0; i < cnt; i += LANES) {
                for (int k = 0; k < LANES; ++k) {
                    const int q = std::min(i + k, cnt - 1);
                    for (int b = 0; b < pts.m; ++b) l[b][k] = fL[q * pts.m + b];
                    xr[k] = fx[q].real(), xi[k] = fx[q].imag(), iv[k] = 1.0f / fv[q];
                }
                for (std::size_t t = 0; t < TRUST.size(); ++t) {
                    for (int k = 0; k < LANES; ++k) sum[k] = norm[k] = 0.0f;
                    for (int b = 0; b < pts.m; ++b)
                        for (int k = 0; k < LANES; ++k) tl[b][k] = TRUST[t] * l[b][k];
                    point_logs(pts, xr, xi, iv, tl, d, best);
                    for (int c = 0; c < pts.n; ++c)
                        for (int k = 0; k < LANES; ++k) sum[k] += fast_exp(d[c][k]);
                    for (int b = 0; b < pts.m; ++b)
                        for (int k = 0; k < std::min(LANES, cnt - i); ++k)
                            norm[k] += std::max(-tl[b][k], 0.0f) + std::log1p(std::exp(-std::abs(tl[b][k])));
                    for (int k = 0; k < std::min(LANES, cnt - i); ++k)
                        ev[static_cast<std::size_t>(fc[i + k]) * TRUST.size() + t] +=
                            std::max(static_cast<double>(best[k]) + std::log(sum[k]) - norm[k], -690.7755);
                }
            }
        });
        for (std::size_t c = 0; c < C; ++c) {
            if (ok[c]) continue;
            std::array<double, TRUST.size()> ev{};
            for (std::size_t r = 0; r < n_chunks; ++r)
                for (std::size_t t = 0; t < T; ++t) ev[t] += evs[r][c * T + t];
            factor[c] = TRUST[static_cast<std::size_t>(std::max_element(ev.begin(), ev.end()) - ev.begin())];
        }
    }
    std::vector<float> all(L.size());
    for (int j = 0; j < nd; ++j) {
        const auto c = static_cast<std::size_t>(j % n_cw_);
        for (int b = 0; b < m; ++b) {
            const auto i = static_cast<std::size_t>(j * m + b);
            if (ok[c]) {
                all[i] = L[i] = static_cast<float>(post[c][coded_of(j / n_cw_ * m + b, n)]);
            } else {
                L[i] *= factor[c];
                all[i] = std::clamp(ext_[i] + L[i], -LLR_CLIP, LLR_CLIP);
            }
        }
    }
    // the symbols as the decoder has them, laid in place: O(1) lookup for converged hard bits,
    // factorized bit probabilities (m exp calls instead of 2^m) for soft symbols.
    std::vector<cf> mu(static_cast<std::size_t>(nd));
    std::vector<float> pv(static_cast<std::size_t>(nd));
    auto believe = [&](const std::vector<float>& l, float least) {
        pool::parallel_for(static_cast<std::size_t>((nd + 1023) / 1024), [&](std::size_t i) {
            const std::size_t at_ = i * 1024;
            const int cnt = std::min(1024, nd - static_cast<int>(at_));
            float p0[MAX_BITS], p1[MAX_BITS], prob[MAX_POINTS];
            for (int q = 0; q < cnt; ++q) {
                const float* lv = l.data() + (at_ + static_cast<std::size_t>(q)) * static_cast<std::size_t>(m);
                bool all_hard = true;
                std::size_t hidx = 0;
                for (int b = 0; b < m; ++b) {
                    if (std::fabs(lv[b]) < 29.0f) {
                        all_hard = false;
                        break;
                    }
                    hidx = (hidx << 1) | (lv[b] < 0.0f ? 1u : 0u);
                }
                if (all_hard) {
                    mu[at_ + static_cast<std::size_t>(q)] = {pts.re[hidx], pts.im[hidx]};
                    pv[at_ + static_cast<std::size_t>(q)] = 0.0f;
                } else {
                    for (int b = 0; b < m; ++b) {
                        const float v = std::clamp(lv[b], -30.0f, 30.0f);
                        p1[b] = v >= 0.0f ? (1.0f / (1.0f + fast_exp(-v))) * fast_exp(-v) : 1.0f / (1.0f + fast_exp(v));
                        p0[b] = 1.0f - p1[b];
                    }
                    prob[0] = 1.0f;
                    int cur = 1;
                    for (int b = 0; b < m; ++b) {
                        const float q0 = p0[b], q1 = p1[b];
                        for (int a = cur; a-- > 0;) {
                            const float pa = prob[a];
                            prob[2 * a] = pa * q0;
                            prob[2 * a + 1] = pa * q1;
                        }
                        cur *= 2;
                    }
                    float re = 0.0f, im = 0.0f, e2 = 0.0f;
                    for (int a = 0; a < pts.n; ++a) {
                        const float pa = prob[a];
                        re += pa * pts.re[static_cast<std::size_t>(a)];
                        im += pa * pts.im[static_cast<std::size_t>(a)];
                        e2 += pa * pts.pow[static_cast<std::size_t>(a)];
                    }
                    mu[at_ + static_cast<std::size_t>(q)] = {re, im};
                    pv[at_ + static_cast<std::size_t>(q)] = std::max(e2 - (re * re + im * im), 0.0f);
                }
            }
        });
        for (std::size_t s = 0, d = 0; s < a_.size(); ++s)
            if (lay_.is_data[s]) a_[s] = mu[d], v_[s] = std::max(pv[d], least), ++d;
    };
    // the channel from all that is known of each symbol, the next look from what the decoder adds to it
    believe(all, 0.0f);
    pool::parallel_for(parts_.size(), [&](std::size_t p) {
        Rx& rx = *parts_[p].rx;
        rx.prepare(std::span(a_).subspan(static_cast<std::size_t>(rx.sym0), static_cast<std::size_t>(rx.sym1 - rx.sym0)),
                   std::span(v_).subspan(static_cast<std::size_t>(rx.sym0), static_cast<std::size_t>(rx.sym1 - rx.sym0)));
    });
    std::vector<std::pair<Rx*, int>> fits;
    for (auto& p : parts_)
        for (int i = 0; i < p.rx->fits(); ++i) fits.emplace_back(p.rx.get(), i);
    pool::parallel_for(fits.size(), [&](std::size_t i) { fits[i].first->fit_one(fits[i].second); });
    pool::parallel_for(parts_.size(), [&](std::size_t p) { parts_[p].rx->finish(); });
    believe(L, V_MIN);
    look(parts_, L);
}

// --- the header -------------------------------------------------------------------------

namespace {
constexpr int VALUES = 1 << HDR_BITS;
using Near = std::pair<int, int>;  // the delays looked at, receiver samples before and after

struct Copy {
    Mat<float> c, turned;  // (delays, values): as a first copy, as a second (empty: not asked for)
    double energy = 0.0;  // mean over the delays
};

DATA2G_SIMD_CLONES void hadamard(float* a) {  // over VALUES complex, in place
    for (int h = 1; h < VALUES; h *= 2)
        for (int i = 0; i < VALUES; i += 2 * h) {
            float* __restrict p = a + 2 * i;
            float* __restrict q = a + 2 * (i + h);
            for (int k = 0; k < 2 * h; ++k) {
                const float u = p[k], v = q[k];
                p[k] = u + v, q[k] = u - v;
            }
        }
}

DATA2G_SIMD_CLONES void header_powers(const float* x, float cr, float ci, float k, float* __restrict out) {
    for (int v = 0; v < VALUES; ++v) {
        const float a = cr + x[2 * v] * static_cast<float>(std::numbers::sqrt2 / 2), b = ci + x[2 * v + 1] * static_cast<float>(std::numbers::sqrt2 / 2);
        out[v] = (a * a + b * b) * k;
    }
}

// Audio mixed down by fc + cfo and filtered, before the matched filter: one serves every CFO within BASE_REACH_HZ of its own
struct Base {
    double cfo;
    std::vector<cf> z;
};
// The bands' filters are flat to their own edge and this much more (s5's: 60 Hz of margin less half its 22 Hz of transition)
constexpr double BASE_REACH_HZ = 48.0;

// `base` as mixed down by fc + cfo instead (the phase is about its first sample, as baseband's)
std::vector<cf> turned_to(const Base& base, double cfo, const Band& b) {
    std::vector<cf> z = base.z;
    if (cfo == base.cfo) return z;
    const cd step = std::polar(1.0, -2 * PI * (cfo - base.cfo) / (OS * rate(b)));
    cd w = 1.0;
    for (cf& q : z) q *= cf(w), w *= step;
    return z;
}

// share: the last look's baseband at this place, used again if `cfo` is in its reach and left for the next (at one place and near only)
Copy look_at(std::span<const double> y, std::int64_t at, double cfo, const Band& b, int k, Near near, bool first, bool second,
             std::optional<Base>* share = nullptr) {  // read_header's look
    const int NU = b.nu, SPAN = b.span, n = 2 * NU + HDR;
    const int delays = near.first + near.second, lead = near.first / OS + SPAN + 8, m = n + delays / OS + 2 * SPAN + 16;
    const Air& a = air(b);
    Copy out;
    if (first) out.c = Mat<float>(static_cast<std::size_t>(delays), VALUES, 0.0f);
    if (second) out.turned = Mat<float>(static_cast<std::size_t>(delays), VALUES, 0.0f);
    const std::int64_t a0 = at + samples(b, k - lead);
    const auto n_fs = static_cast<int>(samples(b, m));
    if (std::min<std::int64_t>(a0 + n_fs, static_cast<std::int64_t>(y.size())) <= std::max<std::int64_t>(a0, 0)) return out;
    const int nz = (n_fs * b.rs_up + b.rs_down - 1) / b.rs_down;
    std::optional<Base> own;
    auto& base = share ? *share : own;
    if (!base || std::abs(cfo - base->cfo) > BASE_REACH_HZ) base = Base{cfo, baseband(y, a0, n_fs, b.fc + cfo, 0, b, a, nz)};
    if (!first && !second) return out;
    const auto z = turned_to(*base, cfo, b);
    std::vector<cf> f(z.size(), cf(0));  // matched
    for (int j = 0; j < nz; ++j)
        for (int i = std::max(0, OS * SPAN - j); i < std::min(static_cast<int>(a.gf.size()), nz + OS * SPAN - j); ++i)
            f[static_cast<std::size_t>(j)] += z[static_cast<std::size_t>(j + i - OS * SPAN)] * a.gf[static_cast<std::size_t>(i)];
    std::vector<double> e(static_cast<std::size_t>(delays), 0.0);
    pool::parallel_for(static_cast<std::size_t>(delays), [&](std::size_t d) {
        std::vector<cf> r(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) r[static_cast<std::size_t>(i)] = f[static_cast<std::size_t>(std::clamp(lead * OS + static_cast<int>(d) - near.first + OS * i, 0, nz - 1))];
        for (const cf& q : r) e[d] += std::norm(q);
        cd c = 0.0;
        const auto nu = static_cast<std::size_t>(NU);
        for (std::size_t i = 0; i < nu; ++i) c += cd(r[i] + r[nu + HDR + i]) * std::conj(a.word[i]);
        std::vector<cf> x(VALUES, cf(0));
        for (std::size_t i = 0; i < HDR; ++i) {
            const cf q = r[nu + i];
            x[tables::SC_HDR_I[i]] += q;
            x[tables::SC_HDR_Q[i]] += cf(q.imag(), -q.real());
        }
        hadamard(fl(x.data()));
        const auto re = static_cast<float>(c.real()), im = static_cast<float>(c.imag());
        // x is minus the headers' correlation (gray-qam4: bit 0 is the negative side): |words + header|^2 is |x - words|^2
        if (first) header_powers(fl(x.data()), -re, -im, 1.0f / static_cast<float>(n), out.c[d]);
        if (second) header_powers(fl(x.data()), re, im, 1.0f / static_cast<float>(n), out.turned[d]);  // |words - header|^2
    });
    out.energy = std::accumulate(e.begin(), e.end(), 0.0) / delays;
    return out;
}

// _path_energy: per header, its strongest delay's energy and the strongest other's a symbol or more away
DATA2G_SIMD_CLONES void path_energy(const Mat<float>& c, float* out) {
    std::vector<float> top(VALUES, -1.0f), rest(VALUES, 0.0f);
    std::vector<std::int32_t> at(VALUES, 0);
    const auto delays = static_cast<std::int32_t>(c.rows);
    for (std::int32_t d = 0; d < delays; ++d) {
        const float* x = c[static_cast<std::size_t>(d)];
        for (std::size_t v = 0; v < VALUES; ++v) {
            const bool up = x[v] > top[v];
            top[v] = up ? x[v] : top[v];
            at[v] = up ? d : at[v];
        }
    }
    for (std::int32_t d = 0; d < delays; ++d) {
        const float* x = c[static_cast<std::size_t>(d)];
        for (std::size_t v = 0; v < VALUES; ++v) {
            const float o = std::abs(d - at[v]) >= OS ? x[v] : 0.0f;
            rest[v] = o > rest[v] ? o : rest[v];
        }
    }
    for (std::size_t v = 0; v < VALUES; ++v) out[v] = top[v] + rest[v];
}

DATA2G_SIMD_CLONES float most(const float* x) {  // of VALUES
    float top[16];
    for (int i = 0; i < 16; ++i) top[i] = x[i];
    for (int v = 16; v < VALUES; v += 16)
        for (int i = 0; i < 16; ++i) top[i] = x[v + i] > top[i] ? x[v + i] : top[i];
    return *std::max_element(top, top + 16);
}

const Mode* header_mode(int v, const Band& b) {  // header_of's; the version is 0
    for (const auto& m : tables::SC_MODES)
        if (&band(m) == &b && m.index == v >> COUNT_BITS) return &m;
    return nullptr;
}

bool twice(int v, const Band& b) {  // _twice
    const Mode* m = header_mode(v, b);
    return m && n_data(*m, (v & (MAX_CODEWORDS - 1)) + 1) > b.copy_at * b.nd;
}
}  // namespace

namespace {
std::optional<Header> read_near(std::span<const double> y, std::int64_t at, double cfo, const Band& b, Near near, int copies, double least = HDR_MIN,
                                std::optional<Base>* share = nullptr) {
    auto c1 = look_at(y, at, cfo, b, 0, near, true, copies == 1, share);
    std::vector<float> p1(VALUES), p2(VALUES, 0.0f);
    path_energy(c1.c, p1.data());
    Copy c2;
    if (copies > 1) {
        c2 = look_at(y, at, cfo, b, copy_of(b), near, false, true);
        path_energy(c2.turned, p2.data());
    }
    int best = 0;
    double score = -1.0;
    if (copies == 1) {
        const float top = most(p1.data());
        best = static_cast<int>(std::find(p1.begin(), p1.end(), top) - p1.begin()) % VALUES;  // (NaN, no energy: none)
        score = top / c1.energy;
    }
    for (int v = 0; copies > 1 && v < VALUES; ++v) {
        const auto V = static_cast<std::size_t>(v);
        const double s = copies > 1 && twice(v, b) ? (p1[V] + p2[V]) / (c1.energy + c2.energy) : p1[V] / c1.energy;
        if (s > score) score = s, best = v;
    }
    if (copies == 1) {  // the one looked at may be a second copy: its burst began COPY symbols before
        path_energy(c1.turned, p2.data());
        bool second = false;
        const bool any = most(p2.data()) / c1.energy > score;
        for (int v = 0; any && v < VALUES; ++v)
            if (const double s = p2[static_cast<std::size_t>(v)] / c1.energy; s > score && twice(v, b)) score = s, best = v, second = true;
        if (second) std::swap(c1.c, c1.turned), at -= samples(b, copy_of(b));
    }
    const Mode* m = header_mode(best, b);
    if (!m || !(score >= least)) return std::nullopt;
    int d = 0;
    float top = -1.0f;
    for (int i = 0; i < near.first + near.second; ++i)
        if (const float c = c1.c[static_cast<std::size_t>(i)][best] + (copies > 1 && twice(best, b) ? c2.turned[static_cast<std::size_t>(i)][best] : 0.0f); c > top) top = c, d = i;
    return Header{m, (best & (MAX_CODEWORDS - 1)) + 1, at + samples(b, static_cast<double>(d - near.first) / OS), score};
}
}  // namespace

std::optional<Header> read_header(std::span<const double> y, std::int64_t at, double cfo, const Band& b) {
    return read_near(y, at, cfo, b, {b.look0, b.look1}, 2);
}

namespace {
// _read_near: read_header at each of the band's hdr_cfo about cfo, the best and its CFO
std::optional<std::pair<Header, double>> read_round(std::span<const double> y, std::int64_t at, double cfo, const Band& b) {
    std::optional<std::pair<Header, double>> best;
    for (const double d : b.hdr_cfo)
        if (const auto h = read_header(y, at, cfo + d, b); h && (!best || h->score > best->first.score)) best = {*h, cfo + d};
    return best;
}
}  // namespace

// --- a burst's lock and its first look ---------------------------------------------------

namespace {
const Band& band_of(const front::Hit& hit) {
    const Band* b = hit.kind == front::Kind::ofdm ? band_of_front(hit.index) : nullptr;
    if (!b) throw std::invalid_argument("not a single-carrier front");
    return *b;
}
}  // namespace

namespace {
std::optional<Lock> lock_of(const Header& h, std::int64_t start, double cfo, double max_s, bool with_front) {  // _lock
    if (burst_seconds(*h.mode, h.n_cw) > max_s) return std::nullopt;
    const auto n = static_cast<double>(layout(n_data(*h.mode, h.n_cw), band(*h.mode)).is_data.size());
    return Lock{h.mode, h.n_cw, start, h.at + samples(band(*h.mode), n), h.at, cfo, h.score, with_front};
}
}  // namespace

std::int64_t header_end(const front::Hit& hit, int copies) {
    const Band& b = band_of(hit);
    const int n = b.nu + pair_of(b) + (copies > 1 ? copy_of(b) : 0);
    return hit.start + front::ofdm_samples() + samples(b, n + b.look1 / OS + 3 * b.span + 16);
}

std::optional<Lock> lock(std::span<const double> y, const front::Hit& found, double max_s) {
    const Band& b = band_of(found);
    front::Hit hit = found;  // measured again: a stream's scan can end on the front's rising edge (singlecarrier.lock)
    const std::int64_t reach = front::OFDM_GRID.T;
    bool first = true;
    for (const auto& h : front::scan(y, std::max<std::int64_t>(0, found.start - reach), found.start + reach))
        if (h.kind == found.kind && h.index == found.index && (first || h.lam > hit.lam)) hit = h, first = false;
    const auto h = read_round(y, hit.start + front::ofdm_samples() + samples(b, b.span), hit.cfo, b);
    return h ? lock_of(h->first, hit.start, h->second, max_s, true) : std::nullopt;
}

// --- a burst without its front (singlecarrier.find_words) --------------------------------

namespace {
constexpr double PAIR_GLANCE = 0.12;
constexpr double WIDE_STEP_HZ = 24.0;  // WIDE_CFO_HZ: this far apart, WIDE_SIDE either side of 0
constexpr int WIDE_SIDE = 6;

// o += (wr + i wi) (re + i im)
DATA2G_SIMD_CLONES void add_word(float* __restrict o_re, float* __restrict o_im, const float* __restrict re, const float* __restrict im, float wr, float wi, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) {
        o_re[j] += wr * re[j] - wi * im[j];
        o_im[j] += wr * im[j] + wi * re[j];
    }
}

struct Pairs {
    std::vector<double> s, cfo;
};

// of y[a0:a1]; share: as look_at's, for one a0 and a1; from: the CFO its baseband is made at if it has to be
Pairs pair_scores(std::span<const double> y, std::int64_t a0, std::int64_t a1, double cfo, const Band& b, std::optional<Base>& share, double from) {
    const Air& a = air(b);
    const int NU = b.nu, SPAN = b.span, PAIR = pair_of(b);
    const auto& word = a.word;
    const auto n_fs = static_cast<int>(a1 - a0), nz = (n_fs * b.rs_up + b.rs_down - 1) / b.rs_down;
    const int gap = PAIR * OS, n_w = NU * OS;
    const int n = nz - gap - n_w;
    if (n <= 0) return {};
    if (!share || std::abs(cfo - share->cfo) > BASE_REACH_HZ) share = Base{from, baseband(y, a0, n_fs, b.fc + from, 0, b, a, nz)};
    const auto z = turned_to(*share, cfo, b);
    std::vector<cf> f(z.size(), cf(0));  // matched
    for (int j = 0; j < nz; ++j)
        for (int i = std::max(0, OS * SPAN - j); i < std::min(static_cast<int>(a.gf.size()), nz + OS * SPAN - j); ++i)
            f[static_cast<std::size_t>(j)] += z[static_cast<std::size_t>(j + i - OS * SPAN)] * a.gf[static_cast<std::size_t>(i)];
    std::vector<double> up(f.size() + 1);
    for (std::size_t i = 0; i < f.size(); ++i) up[i + 1] = up[i] + static_cast<double>(std::norm(f[i])) / OS;
    const auto m = static_cast<std::size_t>(n + gap);
    std::vector<float> re(f.size()), im(f.size()), cr(m), ci(m);
    for (std::size_t i = 0; i < f.size(); ++i) re[i] = f[i].real(), im[i] = f[i].imag();
    for (std::size_t k = 0; k < word.size(); ++k)
        add_word(cr.data(), ci.data(), re.data() + k * OS, im.data() + k * OS, static_cast<float>(word[k].real()), static_cast<float>(-word[k].imag()), m);
    std::vector<cd> turn(b.pair_cfo.size());
    for (std::size_t i = 0; i < turn.size(); ++i) turn[i] = std::polar(1.0, -2 * PI * b.pair_cfo[i] * PAIR / rate(b));
    const auto energy = [&](int i) {
        const auto at = [&](int k) { return up[static_cast<std::size_t>(k + n_w)] - up[static_cast<std::size_t>(k)]; };
        return at(i) + at(i + gap);
    };
    double top = 0.0;
    for (int i = 0; i < n; ++i) top = std::max(top, energy(i));
    Pairs out{std::vector<double>(static_cast<std::size_t>(n)), std::vector<double>(static_cast<std::size_t>(n))};
    for (int i = 0; i < n; ++i) {
        const auto I = static_cast<std::size_t>(i), J = static_cast<std::size_t>(i + gap);
        const cd p{static_cast<double>(cr[I]) * cr[J] + static_cast<double>(ci[I]) * ci[J],
                   static_cast<double>(cr[I]) * ci[J] - static_cast<double>(ci[I]) * cr[J]};
        double best = -std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < turn.size(); ++k)
            if (const double v = p.real() * turn[k].real() - p.imag() * turn[k].imag(); v > best) best = v, out.cfo[I] = cfo + b.pair_cfo[k];
        double s = 2 * best;
        if (b.pair_whole) s = (s + std::norm(cd(cr[I], ci[I])) + std::norm(cd(cr[J], ci[J]))) / 2;
        out.s[I] = s / (NU * std::max(energy(i), 1e-3 * top + 1e-30));
    }
    return out;
}
}  // namespace

std::int64_t words_end(const Band& b) { return samples(b, pair_of(b) + b.nu + b.pair_near1 / OS + 3 * b.span + 16); }

std::optional<Lock> find_words(std::span<const double> y, std::int64_t lo, std::int64_t hi, std::optional<double> cfo, const Band& b,
                               double max_s) {
    const Near NEAR{b.pair_near0, b.pair_near1};
    const std::int64_t first = samples(b, b.span), a0 = std::max<std::int64_t>(0, lo + first - samples(b, 2 * b.span));
    // each place at the CFO where it scores best; of many, a neighbour may be that one: in reach too, the header tells
    std::vector<double> s, f, about;
    std::optional<Base> all;
    constexpr int FIVE = 2 * static_cast<int>(BASE_REACH_HZ / WIDE_STEP_HZ) + 1;  // CFOs to a baseband, the middle one's
    for (int c = cfo ? 0 : -WIDE_SIDE; c <= (cfo ? 0 : WIDE_SIDE); ++c) {
        const double hz = cfo ? *cfo : c * WIDE_STEP_HZ;
        auto q = pair_scores(y, a0, std::min<std::int64_t>(hi + words_end(b), static_cast<std::int64_t>(y.size())), hz, b, all,
                             cfo ? hz : std::nearbyint(static_cast<double>(c) / FIVE) * FIVE * WIDE_STEP_HZ);
        if (about.empty()) {
            about.assign(q.s.size(), hz);
            s = std::move(q.s), f = std::move(q.cfo);
            continue;
        }
        for (std::size_t k = 0; k < s.size(); ++k)
            if (q.s[k] > s[k]) s[k] = q.s[k], f[k] = q.cfo[k], about[k] = hz;
    }
    const double round = rate(b) / pair_of(b), reach = (cfo ? *std::max_element(b.pair_cfo.begin(), b.pair_cfo.end()) : b.pair_wide) + 1e-6;
    const int turns = static_cast<int>(std::ceil(2 * reach / round));
    const auto at = [&](std::size_t i) { return a0 + static_cast<std::int64_t>(std::nearbyint(static_cast<double>(i) / OS * b.up / b.down)); };
    for (std::size_t k = 0; k < s.size(); ++k)
        if (at(k) < lo + first || at(k) >= hi + first) s[k] = 0;
    for (int turn = 0; turn < b.pair_tries && !s.empty(); ++turn) {
        const auto i = static_cast<std::size_t>(std::max_element(s.begin(), s.end()) - s.begin());
        const std::size_t from = i - std::min<std::size_t>(i, static_cast<std::size_t>(NEAR.first)),
                          to = std::min(s.size(), i + static_cast<std::size_t>(NEAR.second));
        double other = 0.0;  // another path: a symbol away at least
        for (std::size_t k = from; k < to; ++k)
            if (std::max(k, i) - std::min(k, i) >= OS) other = std::max(other, s[k]);
        const double pair = s[i] + other;
        if (pair < b.pair_min) return std::nullopt;
        // (the pair looks the same a turn of its gap's away: a long gap has more than one CFO in reach)
        std::vector<double> cfos;
        for (int k = -turns; k <= turns; ++k)
            if (const double g = f[i] + round * k; std::abs(g - about[i]) <= reach) cfos.push_back(g);
        if (cfos.size() > 1 || b.pair_whole) {
            std::vector<double> glance;
            std::optional<Base> base = std::nullopt;
            if (cfos.size() > 1) look_at(y, at(i), about[i], b, 0, {0, 1}, false, false, &base);  // made in the middle of them
            for (const double g : cfos) {
                const auto h = read_near(y, at(i), g, b, {0, 1}, 1, 0.0, &base);
                glance.push_back(h ? h->score : 0.0);
            }
            const double least = std::max(PAIR_GLANCE, glance.empty() ? 0.0 : *std::max_element(glance.begin(), glance.end()) / 2);
            std::vector<double> kept;
            for (std::size_t k = 0; k < cfos.size(); ++k)
                if (glance[k] >= least) kept.push_back(cfos[k]);
            cfos = std::move(kept);
        }
        std::optional<Header> h;
        double g = 0.0;
        for (const double c : cfos)
            if (const auto q = read_near(y, at(i), c, b, NEAR, 1); q && (!h || q->score > h->score)) h = q, g = c;
        if (h && h->score >= std::max(b.pair_hdr, b.pair_like * pair) && frontless(*h->mode)) return lock_of(*h, h->at - first, g, max_s, false);
        std::fill(s.begin() + static_cast<std::ptrdiff_t>(from), s.begin() + static_cast<std::ptrdiff_t>(to), 0.0);
    }
    return std::nullopt;
}

std::optional<Received> receive(std::span<const double> y, const front::Hit& hit) {
    const auto l = lock(y, hit, std::numeric_limits<double>::infinity());
    if (!l) return std::nullopt;
    return Stream(*l, {y.begin(), y.end()}).finish(y.size());
}

Stream::Stream(const Lock& l, std::vector<double> audio)
    : r_{l.mode, l.n_cw, l.cfo, l.score, l.start, l.at, std::move(audio), Turbo(*l.mode, l.n_cw, l.cfo)} {}

void Stream::feed(std::span<const double> x) {
    r_.audio.insert(r_.audio.end(), x.begin(), x.end());
    r_.turbo.first(r_.audio, r_.at, false);
    dark_s_.store(r_.turbo.dark_s(), std::memory_order_relaxed);
    if (const auto n = r_.turbo.x_looked(); n > seen_.size()) {  // (seen_ is written here alone)
        std::lock_guard lock(seen_mu_);
        seen_.insert(seen_.end(), r_.turbo.x().begin() + static_cast<std::ptrdiff_t>(seen_.size()), r_.turbo.x().begin() + static_cast<std::ptrdiff_t>(n));
    }
}

std::vector<cf> Stream::symbols(std::size_t from) const {
    std::lock_guard lock(seen_mu_);
    if (from >= seen_.size()) return {};
    return {seen_.begin() + static_cast<std::ptrdiff_t>(from), seen_.end()};
}

Received Stream::finish(std::size_t n) {
    r_.audio.resize(std::min(n, r_.audio.size()));
    r_.turbo.first(r_.audio, r_.at);
    return std::move(r_);
}

}  // namespace data2g::singlecarrier
