#include "movable/movable.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <numbers>
#include <numeric>
#include <stdexcept>

#include "constellation/constellation.hpp"
#include "dsp/dsp.hpp"
#include "dsp/fft.hpp"
#include "modem/timing.hpp"
#include "util/pool.hpp"
#include "util/simd.hpp"
#include "waveform/dsp.hpp"
#include "waveform/ofdm.hpp"
#include "waveform/sync.hpp"

namespace data2g::movable {

using cd = std::complex<double>;
using modem::SyncError;

namespace {

constexpr double PI = std::numbers::pi;
constexpr int FS = config::FS, NSYM = config::NSYM, M = config::M;
constexpr double GOLDEN = 0.6180339887498949;  // (sqrt(5) - 1) / 2
constexpr double GROUP_S = 1.0, TILT_REF_HZ = 1000.0;
constexpr int ROUNDS = 4, EVEN = 9;
constexpr double CLOCK_PPM = 200.0, CLOCK_STEP_PPM = 2.0;
constexpr int FINE = 16;
constexpr double OPENING_HEADROOM_DB = 2.0;
constexpr int HEADER_FAST = 13, HEADER_SLOW = 14;  // HEADERS: w submode numbers that no mode has

const constellation::Constellation& points(const Layout& lay) { return *constellation::find(lay.spec->constellation); }
const constellation::Constellation& qpsk() { return *constellation::find("gray-qam4"); }

// numpy's round: half to even
std::int64_t round_even(double v) { return static_cast<std::int64_t>(std::nearbyint(v)); }

std::vector<cd> pilot(int nc) {
    std::vector<cd> p(static_cast<std::size_t>(nc));
    for (std::int64_t i = 0; i < nc; ++i) p[static_cast<std::size_t>(i)] = std::polar(1.0, PI * static_cast<double>(i * i % (2 * nc)) / nc);
    return p;
}

int code_index(const Layout& lay) {
    return static_cast<int>(std::find(CODES.begin(), CODES.end(), lay.spec->name) - CODES.begin());
}

// (header_syms, nc) cells of a header word, as the opening's own header has them
Mat<cd> word_cells(int word) {
    const auto& b = waveform::band(OPENING);
    Mat<cd> out(static_cast<std::size_t>(b.spec->header_syms), static_cast<std::size_t>(b.nc()));
    out.data = constellation::modulate(modem::codeword(word, OPENING), qpsk());
    return out;
}

int with_crc(int v) { return v << 6 | modem::crc6(v); }

struct Words {
    std::vector<int> word;
    Mat<float> sign;  // a row per word: +1 for a 0
};
Words words_of(const std::vector<int>& values) {
    Words w;
    const std::size_t n = modem::header_cols(OPENING).size();
    w.sign = Mat<float>(values.size(), n);
    for (std::size_t i = 0; i < values.size(); ++i) {
        w.word.push_back(with_crc(values[i]));
        const auto bits = modem::codeword(w.word.back(), OPENING);
        for (std::size_t j = 0; j < n; ++j) w.sign[i][j] = bits[j] ? -1.0f : 1.0f;
    }
    return w;
}
const Words& first_words() {
    static const Words w = [] {
        std::vector<int> v;
        for (const int sub : {HEADER_FAST, HEADER_SLOW})
            for (int n = 0; n < config::max_codewords(OPENING); ++n) v.push_back(sub << 6 | n);
        return words_of(v);
    }();
    return w;
}
const Words& second_words() {
    static const Words w = [] {
        std::vector<int> v;
        for (int c = 0; c < static_cast<int>(CODES.size()) + N_RESERVED; ++c)
            for (int b = 0; b < N_BANDS; ++b) v.push_back(c << 6 | b);
        return words_of(v);
    }();
    return w;
}

// The word whose cells y (rows, nc) over channel h are most like -> (its index, normalized correlation)
std::pair<std::size_t, double> read_word(const Mat<cd>& y, const std::vector<cd>& h, const Words& words) {
    std::vector<cd> hs;
    for (std::size_t r = 0; r < y.rows; ++r) hs.insert(hs.end(), h.begin(), h.end());
    const std::vector<double> ones(y.data.size(), 1.0);
    const auto soft = constellation::llr(y.data, hs, ones, qpsk());
    double e = 0.0;
    for (const double v : soft) e += v * v;
    std::size_t best = 0;
    double top = -1e300;
    for (std::size_t i = 0; i < words.word.size(); ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < soft.size(); ++j) s += static_cast<double>(words.sign[i][j]) * soft[j];
        if (s > top) top = s, best = i;
    }
    return {best, top / (std::sqrt(e * static_cast<double>(soft.size())) + 1e-12)};
}

// (rows, nc): the section's symbols from its first sample on, each window half a prefix early
Mat<cd> symbols(const double* x, const Layout& lay, std::size_t rows) {
    const std::size_t size = static_cast<std::size_t>(samples(lay.symbol)), step = size + CP, nc = static_cast<std::size_t>(lay.nc());
    const std::size_t bins = size / 2 + 1, k0 = static_cast<std::size_t>(lay.first());
    Mat<cd> out(rows, nc), spec(rows, bins);
    if (!rows) return out;
    const pocketfft::shape_t shape{rows, size};
    const pocketfft::stride_t in{static_cast<std::ptrdiff_t>(step * sizeof(double)), static_cast<std::ptrdiff_t>(sizeof(double))};
    const pocketfft::stride_t to{static_cast<std::ptrdiff_t>(bins * sizeof(cd)), static_cast<std::ptrdiff_t>(sizeof(cd))};
    pocketfft::r2c(shape, in, to, pocketfft::shape_t{1}, true, x + CP / 2, spec.data.data(), 1.0);
    for (std::size_t r = 0; r < rows; ++r) std::copy_n(spec[r] + k0, nc, out[r]);
    return out;
}

double clock_offset(const Mat<cd>& Y, const Layout& lay, const std::vector<bool>& data) {
    const std::size_t nc = Y.cols;
    const double size = samples(lay.symbol);
    std::vector<std::pair<double, const cd*>> full;  // when, where
    for (std::size_t r = 0; r < data.size(); ++r)
        if (!data[r]) full.emplace_back(static_cast<double>(r) * (size + CP), Y[r]);
    const int n = static_cast<int>(2 * CLOCK_PPM / CLOCK_STEP_PPM) + 1;
    std::vector<double> power(static_cast<std::size_t>(n));
    pool::parallel_for(static_cast<std::size_t>(n), [&](std::size_t i) {
        const double q = (-CLOCK_PPM + static_cast<double>(i) * CLOCK_STEP_PPM) * 1e-6;
        std::vector<double> re(nc, 0.0), im(nc, 0.0);
        for (const auto& [t, y] : full) {
            const double turn = 2 * PI * q * t / size;
            cd w = std::polar(1.0, turn * lay.first());
            const cd step = std::polar(1.0, turn);
            for (std::size_t k = 0; k < nc; ++k) {
                re[k] += y[k].real() * w.real() - y[k].imag() * w.imag();
                im[k] += y[k].real() * w.imag() + y[k].imag() * w.real();
                w = cd(w.real() * step.real() - w.imag() * step.imag(), w.real() * step.imag() + w.imag() * step.real());
            }
        }
        double s = 0.0;
        for (std::size_t k = 0; k < nc; ++k) s += re[k] * re[k] + im[k] * im[k];  // (the pilot's phases do not change it)
        power[i] = s;
    });
    int i = static_cast<int>(std::max_element(power.begin(), power.end()) - power.begin());
    i = std::clamp(i, 1, n - 2);
    const double a = power[static_cast<std::size_t>(i - 1)], b = power[static_cast<std::size_t>(i)], c = power[static_cast<std::size_t>(i + 1)];
    const double curve = a - 2 * b + c;
    return (-CLOCK_PPM + i * CLOCK_STEP_PPM) * 1e-6 + (curve < 0 ? std::clamp(0.5 * (a - c) / curve, -1.0, 1.0) * CLOCK_STEP_PPM * 1e-6 : 0.0);
}

// np.convolve(np.pad(v, n // 2, mode="edge"), ones(n) / n, "valid")
template <class T>
std::vector<T> smooth(const std::vector<T>& v, int n) {
    const auto len = static_cast<std::int64_t>(v.size());
    std::vector<T> out(v.size());
    for (std::int64_t i = 0; i < len; ++i) {
        T s{};
        for (std::int64_t j = i - n / 2; j <= i + n / 2; ++j) s += v[static_cast<std::size_t>(std::clamp<std::int64_t>(j, 0, len - 1))];
        out[static_cast<std::size_t>(i)] = s / static_cast<double>(n);
    }
    return out;
}

std::vector<cd> even(const std::vector<cd>& h) {
    cd s{};
    for (std::size_t k = 1; k < h.size(); ++k) s += h[k] * std::conj(h[k - 1]);
    const double a = std::arg(s);
    std::vector<cd> flat(h.size());
    for (std::size_t k = 0; k < h.size(); ++k) flat[k] = h[k] * std::polar(1.0, -a * static_cast<double>(k));
    auto out = smooth(flat, EVEN);
    for (std::size_t k = 0; k < h.size(); ++k) out[k] *= std::polar(1.0, a * static_cast<double>(k));
    return out;
}

// signal.resample_poly(x, FINE, 1)'s filter: firwin(20 * FINE + 1, 1 / FINE, ("kaiser", 5)) * FINE, by phase
const std::vector<double>& fine_taps() {
    static const std::vector<double> h = [] {
        const int half = 10 * FINE;
        const auto i0 = [](double x) {
            double s = 1.0, t = 1.0;
            for (int k = 1; k < 60; ++k) s += t *= (x / (2 * k)) * (x / (2 * k));
            return s;
        };
        std::vector<double> v;
        for (int i = -half; i <= half; ++i) {
            const double u = static_cast<double>(i) / half, c = 1.0 / FINE;
            v.push_back((i ? std::sin(PI * c * i) / (PI * i) : c) * i0(5.0 * std::sqrt(std::max(0.0, 1 - u * u))) / i0(5.0));
        }
        const double sum = std::accumulate(v.begin(), v.end(), 0.0);
        for (double& x : v) x *= FINE / sum;
        return v;
    }();
    return h;
}

// np.interp on that table at (margin + i (1 + off)) FINE, for i in [0, n)
std::vector<double> resampled(const std::vector<double>& x, int margin, std::size_t n, double off) {
    const auto& h = fine_taps();
    const int half = 10 * FINE;
    const auto len = static_cast<std::int64_t>(x.size());
    const auto at = [&](std::int64_t k) {  // the table's k-th
        double s = 0.0;
        // h[k - FINE i + half] x[i]
        const std::int64_t lo = std::max<std::int64_t>(0, (k - half + FINE - 1) / FINE), hi = std::min<std::int64_t>(len - 1, (k + half) / FINE);
        for (std::int64_t i = lo; i <= hi; ++i) s += h[static_cast<std::size_t>(k - FINE * i + half)] * x[static_cast<std::size_t>(i)];
        return s;
    };
    std::vector<double> out(n);
    constexpr std::size_t BLOCK = 4096;
    pool::parallel_for((n + BLOCK - 1) / BLOCK, [&](std::size_t b) {
        for (std::size_t i = b * BLOCK; i < std::min(n, (b + 1) * BLOCK); ++i) {
            const double t = std::clamp((margin + static_cast<double>(i) * (1 + off)) * FINE, 0.0, static_cast<double>(len * FINE - 1));
            const auto k = static_cast<std::int64_t>(t);
            const double f = t - static_cast<double>(k);
            out[i] = f == 0.0 ? at(k) : (1 - f) * at(k) + f * at(std::min<std::int64_t>(k + 1, len * FINE - 1));
        }
    });
    return out;
}

// exp for x <= 0 in single precision, 0 under -87: 2^n times a 6th-order polynomial, 2e-7 of it
inline float exp_neg(float x) {
    const float y = std::max(x, -87.0f) * 1.44269504f;
    const auto n = static_cast<std::int32_t>(y - 0.5f);  // (toward zero: y <= 0)
    const float f = (y - static_cast<float>(n)) * 0.693147181f;
    const float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.166666667f + f * (0.0416666667f + f * (0.00833333333f + f * 0.00138888889f)))));
    return p * std::bit_cast<float>((n + 127) << 23);
}

struct Points {
    int m;
    std::vector<float> re, im, sq;
};

// Cells z of noise v -> each one's mean and variance and, with llr, its bits' LLRs (log of the sums over the points with a 0 and with a 1)
DATA2G_SIMD_CLONES void demap(const cd* z, const double* v, std::size_t n, const Points& P, cd* mean, double* var, double* llr) {
    const int N = 1 << P.m;
    alignas(64) float d[256], p[256];
    for (std::size_t i = 0; i < n; ++i) {
        const auto zr = static_cast<float>(z[i].real()), zi = static_cast<float>(z[i].imag()), g = static_cast<float>(-1.0 / v[i]);
        float top = -1e30f;
        for (int k = 0; k < N; ++k) {
            const float a = zr - P.re[static_cast<std::size_t>(k)], b = zi - P.im[static_cast<std::size_t>(k)];
            d[k] = (a * a + b * b) * g;
        }
        for (int k = 0; k < N; ++k) top = std::max(top, d[k]);
        for (int k = 0; k < N; ++k) p[k] = exp_neg(d[k] - top);
        float s = 0, sr = 0, si = 0, s2 = 0;
        for (int k = 0; k < N; ++k) s += p[k];
        for (int k = 0; k < N; ++k) sr += p[k] * P.re[static_cast<std::size_t>(k)];
        for (int k = 0; k < N; ++k) si += p[k] * P.im[static_cast<std::size_t>(k)];
        for (int k = 0; k < N; ++k) s2 += p[k] * P.sq[static_cast<std::size_t>(k)];
        mean[i] = cd(sr / s, si / s);
        var[i] = std::max(0.0, static_cast<double>(s2 / s) - std::norm(mean[i]));
        if (!llr) continue;
        // the first bit splits the points in halves; folded together, the next bit does
        for (int j = 0, half = N / 2; j < P.m; ++j, half /= 2) {
            float zero = 0, one = 0;
            for (int k = 0; k < half; ++k) zero += p[k];
            for (int k = 0; k < half; ++k) one += p[half + k];
            llr[i * static_cast<std::size_t>(P.m) + static_cast<std::size_t>(j)] =
                std::log(std::max(static_cast<double>(zero / s), 1e-30)) - std::log(std::max(static_cast<double>(one / s), 1e-30));
            for (int k = 0; k < half; ++k) p[k] += p[half + k];
        }
    }
}

// _opening: the preamble, the first word, a pilot and the second word, at unit rms
std::vector<double> opening(Symbol s, int n_cw, int word) {
    const auto& b = waveform::band(OPENING);
    const Mat<cd> one = [&] {
        Mat<cd> m(static_cast<std::size_t>(b.spec->header_syms), static_cast<std::size_t>(b.nc()));
        m.data = constellation::modulate(modem::codeword(with_crc((s == Symbol::fast ? HEADER_FAST : HEADER_SLOW) << 6 | (n_cw - 1)), OPENING), qpsk());
        return m;
    }(), two = word_cells(word);
    Mat<cd> all(one.rows + 1 + two.rows, one.cols);
    std::copy(one.data.begin(), one.data.end(), all.data.begin());
    std::copy(b.pilot.begin(), b.pilot.end(), all[one.rows]);
    std::copy(two.data.begin(), two.data.end(), all[one.rows + 1]);
    auto x = b.preamble_waveform();
    const auto y = b.modulate_symbols(all);
    x.insert(x.end(), y.begin(), y.end());
    return waveform::tx_condition(x, OPENING_HEADROOM_DB, config::CLIP_OVERSHOOT, 0, x.size(), b.tx_bandpass());
}

}  // namespace

std::string_view name(Symbol s) { return s == Symbol::fast ? "fast" : "slow"; }
Symbol symbol(std::string_view n) {
    if (n == "fast") return Symbol::fast;
    if (n == "slow") return Symbol::slow;
    throw std::invalid_argument("no such symbol: " + std::string(n));
}

std::string Layout::str() const {
    return std::to_string(low) + "-" + std::to_string(top) + " Hz " + std::string(movable::name(symbol)) + " " + std::string(spec->name);
}

bool is_code(std::string_view mode) { return std::find(CODES.begin(), CODES.end(), mode) != CODES.end(); }

int band_index(int low, int top) {
    const auto l = std::find(LOWS.begin(), LOWS.end(), low);
    const auto t = std::find(TOPS.begin(), TOPS.end(), top);
    if (l == LOWS.end() || t == TOPS.end()) throw std::invalid_argument("no such band: " + std::to_string(low) + "-" + std::to_string(top));
    return static_cast<int>((l - LOWS.begin()) * static_cast<std::ptrdiff_t>(TOPS.size()) + (t - TOPS.begin()));
}
std::pair<int, int> band_at(int i) {
    return {LOWS.at(static_cast<std::size_t>(i) / TOPS.size()), TOPS.at(static_cast<std::size_t>(i) % TOPS.size())};
}

Layout layout(int low, int top, Symbol s, std::string_view code) {
    (void)band_index(low, top);
    if (!is_code(code)) throw std::invalid_argument("no such code: " + std::string(code));
    return {low, top, s, config::submode(code)};
}

int top_most(int cap) { return cap == 2 ? 6400 : 3150; }
Layout plain(int cap, std::string_view code) {
    return cap == 2 ? layout(300, 5650, Symbol::fast, code) : layout(450, 3150, Symbol::fast, code);
}

std::vector<bool> shape(const Layout& lay, int n_cw) {
    const int need = (n_cw * lay.spec->coded_bits + lay.spec->bits_per_cu - 1) / lay.spec->bits_per_cu, n_data = (need + lay.nc() - 1) / lay.nc();
    std::vector<bool> out;
    for (int have = 0; have < n_data;) {
        out.push_back(out.size() % static_cast<std::size_t>(every(lay.symbol)) != 0);
        have += out.back();
    }
    out.push_back(false);
    return out;
}

std::int64_t data_samples(const Layout& lay, int n_cw) {
    return static_cast<std::int64_t>(shape(lay, n_cw).size()) * (samples(lay.symbol) + CP);
}

int opening_samples() {
    const auto& b = config::band(OPENING);
    return config::preamble_samples(b) + modem::header_samples(OPENING) + (1 + b.header_syms) * NSYM;
}

double burst_seconds(const Layout& lay, int n_cw) {
    return static_cast<double>(config::LEADIN_SAMPLES + opening_samples() + data_samples(lay, n_cw) + config::LEADOUT_SAMPLES) / FS;
}

std::vector<int> groups(const Layout& lay, int n_cw) {
    const double a_second = static_cast<double>(FS) / (samples(lay.symbol) + CP) * (1 - 1.0 / every(lay.symbol)) * lay.nc();
    const int per = static_cast<int>(std::max<std::int64_t>(1, round_even(GROUP_S * a_second * lay.spec->bits_per_cu / lay.spec->coded_bits)));
    std::vector<int> out;
    for (int g = 1; g < std::max(1, n_cw / per); ++g) out.push_back(per * g);
    out.push_back(n_cw);
    return out;
}

std::vector<std::int32_t> deal(const Layout& lay, int n_cw) {
    const std::int64_t each = lay.spec->coded_bits / lay.spec->bits_per_cu;
    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(each * n_cw));
    std::int64_t at = 0;
    for (const int end : groups(lay, n_cw)) {
        const std::int64_t n = end * each - at;
        std::int64_t s = round_even(GOLDEN * static_cast<double>(n));
        while (std::gcd(s, n) != 1) ++s;
        for (std::int64_t i = 0, c = 0; i < n; ++i, c = (c + s) % n) out.push_back(static_cast<std::int32_t>(at + c));
        at += n;
    }
    return out;
}

std::vector<std::pair<int, int>> ready(const Layout& lay, int n_cw) {
    const auto data = shape(lay, n_cw);
    const int each = lay.spec->coded_bits / lay.spec->bits_per_cu, nc = lay.nc();
    std::vector<std::pair<int, int>> out;
    for (const int end : groups(lay, n_cw)) {
        const int rows = (end * each + nc - 1) / nc;  // data symbols that hold its cells
        std::size_t r = 0;
        for (int have = 0; have < rows; ++r) have += data[r];
        for (--r; data[r];) ++r;  // from the last of them to the pilot behind it
        out.emplace_back(end, static_cast<int>(r) + 1);
    }
    return out;
}

std::vector<double> tilt(const Layout& lay, double db_oct) {
    std::vector<double> g(static_cast<std::size_t>(lay.nc()));
    double e = 0.0;
    for (std::size_t i = 0; i < g.size(); ++i) {
        const double hz = static_cast<double>(lay.first() + static_cast<int>(i)) * FS / samples(lay.symbol);
        g[i] = std::pow(hz / TILT_REF_HZ, db_oct / (20 * std::log10(2.0)));
        e += g[i] * g[i];
    }
    for (double& v : g) v /= std::sqrt(e / static_cast<double>(g.size()));
    return g;
}

// --- transmit -------------------------------------------------------------------------

Stream::Stream(Encode encode, int n_cw, const Layout& lay, double tilt_db_oct, double level_db, double gain, std::vector<double> tail)
    : encode_(std::move(encode)), n_cw_(n_cw), lay_(lay), gain_(gain) {
    if (n_cw < 1 || n_cw > config::max_codewords(OPENING))
        throw std::invalid_argument("1.." + std::to_string(config::max_codewords(OPENING)) + " codewords per burst, got " + std::to_string(n_cw));
    shape_ = shape(lay, n_cw);
    groups_ = groups(lay, n_cw);
    deal_ = deal(lay, n_cw);
    tilt_ = tilt(lay, tilt_db_oct);
    scale_ = std::pow(10.0, level_db / 20) / std::sqrt(2.0 * lay.nc());
    const auto p = pilot(lay.nc());
    const auto n_data = static_cast<std::size_t>(std::count(shape_.begin(), shape_.end(), true));
    for (std::size_t r = 0; r < n_data; ++r) cells_.insert(cells_.end(), p.begin(), p.end());  // (cells that no codeword needs stay pilots)
    const auto head = opening(lay.symbol, n_cw, with_crc(code_index(lay) << 6 | band_index(lay.low, lay.top)));
    at_ = config::LEADIN_SAMPLES + head.size();
    const auto section = static_cast<std::size_t>(data_samples(lay, n_cw));
    out_.assign(at_ + section + config::LEADOUT_SAMPLES + tail.size(), 0.0);
    for (std::size_t i = 0; i < head.size(); ++i) out_[config::LEADIN_SAMPLES + i] = head[i] * gain;
    std::copy(tail.begin(), tail.end(), out_.end() - static_cast<std::ptrdiff_t>(tail.size()));
    ready_ = at_;
}

void Stream::group() {
    const auto& pts = points(lay_);
    const std::size_t m = static_cast<std::size_t>(pts.m), each = static_cast<std::size_t>(lay_.spec->coded_bits) / m, nc = static_cast<std::size_t>(lay_.nc());
    const int from = g_ ? groups_[g_ - 1] : 0, to = groups_[g_];
    pool::parallel_for(static_cast<std::size_t>(to - from), [&](std::size_t i) {
        const int cw = from + static_cast<int>(i);
        const auto sym = constellation::modulate(encode_(cw), pts);
        for (std::size_t k = 0; k < each; ++k) cells_[static_cast<std::size_t>(deal_[static_cast<std::size_t>(cw) * each + k])] = sym[k];
    });
    ++g_;
    // the symbols whose every cell is in, and the pilots among them
    const bool last = g_ == groups_.size();
    const std::size_t full = last ? cells_.size() / nc : static_cast<std::size_t>(to) * each / nc;
    std::size_t end = row_, d = data_row_;
    while (end < shape_.size() && (!shape_[end] || d < full)) d += shape_[end++];
    const std::size_t size = static_cast<std::size_t>(samples(lay_.symbol)), bins = size / 2 + 1, k0 = static_cast<std::size_t>(lay_.first());
    const auto p = pilot(lay_.nc());
    Mat<cd> S(end - row_, bins);
    for (std::size_t r = row_; r < end; ++r) {
        const cd* c = shape_[r] ? &cells_[nc * data_row_++] : p.data();
        for (std::size_t k = 0; k < nc; ++k) S[r - row_][k0 + k] = c[k] * tilt_[k];
    }
    if (S.rows) {
        Mat<double> s(S.rows, size);
        const pocketfft::stride_t in{static_cast<std::ptrdiff_t>(bins * sizeof(cd)), static_cast<std::ptrdiff_t>(sizeof(cd))};
        const pocketfft::stride_t to_{static_cast<std::ptrdiff_t>(size * sizeof(double)), static_cast<std::ptrdiff_t>(sizeof(double))};
        pocketfft::c2r(pocketfft::shape_t{S.rows, size}, in, to_, pocketfft::shape_t{1}, false, S.data.data(), s.data.data(), scale_ * gain_);
        for (std::size_t r = 0; r < S.rows; ++r) {
            double* o = &out_[at_ + (row_ + r) * (size + CP)];
            std::copy_n(s[r] + size - CP, CP, o);
            std::copy_n(s[r], size, o + CP);
        }
    }
    row_ = end;
    ready_ = last ? out_.size() : at_ + row_ * (size + CP);
}

std::size_t Stream::produce(std::size_t want) {
    want = std::min(want, out_.size());
    while (ready_ < want) {
        const std::size_t from = ready_;
        group();
        if (gain_ != 1.0)
            for (std::size_t i = from; i < ready_; ++i) out_[i] = std::clamp(out_[i], -1.0, 1.0);
    }
    return ready_;
}

std::vector<double> modulate_coded(const Encode& encode, int n_cw, const Layout& lay, double tilt_db_oct, double level_db) {
    Stream s(encode, n_cw, lay, tilt_db_oct, level_db, 1.0);
    s.produce(s.size());
    return {s.output().begin(), s.output().end()};
}

// --- receive --------------------------------------------------------------------------

std::optional<Lock> find(std::span<const double> x, std::span<const modem::BandStat> stats) {
    const Mat<double>* S = nullptr;
    std::int64_t col0 = 0;
    for (const auto& st : stats)
        if (st.band == OPENING) {
            if (st.quiet) throw SyncError("no preamble found");
            S = st.S;
            col0 = st.col0;
        }
    const auto z = waveform::to_baseband(x);
    const auto& b = waveform::band(OPENING);
    const auto acq = waveform::acquire(z, b, {}, config::ACQUIRE_REACH_HZ, {}, S, col0);  // (SyncError: no preamble)
    const auto& words = second_words();
    const auto len = static_cast<std::int64_t>(z.size());
    const std::int64_t first_end = b.preamble_samples() + modem::header_samples(OPENING) + NSYM;
    const double least = modem::header_min_score(OPENING);
    struct Best {
        double score;
        std::int64_t at;
        int sub, n_cw, v;
    };
    std::optional<Best> best;
    double coming = 0.0;
    std::vector<std::int64_t> starts{acq.preamble_start};
    for (const auto& a : acq.alternatives) starts.push_back(a.first);
    for (const auto start : starts)
        for (const int i : {0, -1, 1, -2, 2}) {
            const std::int64_t at = start + i * M;
            if (!(0 <= at && at <= len - first_end)) continue;
            const auto r = modem::read_header(z, at, OPENING);
            std::vector<cd> h(r.h_pre.size());
            for (std::size_t k = 0; k < h.size(); ++k) h[k] = (r.h_pre[k] + r.h_first[k]) / 2.0;
            auto [w1, score] = read_word(r.y, h, first_words());
            if (score < least || (r.valid && r.hdr.score > score)) continue;
            if (at > len - opening_samples()) {
                coming = std::max(coming, score);
                continue;
            }
            // the header's cells are known now: the channel from them too, for the second word
            const auto known = word_cells(first_words().word[w1]);
            for (std::size_t k = 0; k < h.size(); ++k) {
                cd s = r.h_pre[k] + r.h_first[k];
                for (std::size_t q = 0; q < r.y.rows; ++q) s += r.y[q][k] * std::conj(known[q][k]);
                h[k] = s / static_cast<double>(r.y.rows + 2);
            }
            Mat<cd> y(static_cast<std::size_t>(b.spec->header_syms), h.size());
            for (std::size_t q = 0; q < y.rows; ++q) {
                const auto row = b.demod_window(z, r.p0 + NSYM * static_cast<std::int64_t>(1 + q) + config::NCP, modem::HEADER_BACKOFF);
                std::copy(row.begin(), row.end(), y[q]);
            }
            const auto [w2, score2] = read_word(y, h, words);
            score = std::min(score, score2);
            if (score >= least && (!best || score > best->score)) {
                const int v = first_words().word[w1] >> 6;
                best = Best{score, at, v >> 6, (v & 63) + 1, words.word[w2] >> 6};
            }
        }
    if (!best || coming > best->score) {
        if (coming > 0) return std::nullopt;
        throw SyncError("no movable burst's header");
    }
    Lock l;
    l.n_cw = best->n_cw;
    l.start = best->at;
    l.at = l.end = best->at + opening_samples();
    l.score = best->score;
    if (const int c = best->v >> 6; c < static_cast<int>(CODES.size())) {
        const auto [low, top] = band_at(best->v & 63);
        l.layout = layout(low, top, best->sub == HEADER_FAST ? Symbol::fast : Symbol::slow, CODES[static_cast<std::size_t>(c)]);
        l.end = l.at + data_samples(*l.layout, l.n_cw);
    }
    return l;
}

std::pair<int, double> pilots_there(std::span<const double> x, const Lock& got) {
    const Layout& lay = *got.layout;
    const auto data = shape(lay, got.n_cw);
    const std::int64_t step = samples(lay.symbol) + CP;
    int n = 0;
    std::int64_t newest = 0;
    for (std::size_t r = 0; r < data.size(); ++r) {
        const std::int64_t at = got.at + static_cast<std::int64_t>(r) * step;
        if (!data[r] && at >= 0 && at + step <= static_cast<std::int64_t>(x.size())) ++n, newest = at;
    }
    if (!n) return {0, 0.0};
    const auto Y = symbols(x.data() + newest, lay, 1);
    const auto p = pilot(lay.nc());
    cd s{};
    double a = 0.0;
    for (std::size_t k = 1; k < Y.cols; ++k) {
        const cd d = Y[0][k] * std::conj(p[k]) * std::conj(Y[0][k - 1] * std::conj(p[k - 1]));
        s += d;
        a += std::abs(d);
    }
    return {n, std::abs(s) / std::max(a, 1e-30)};
}

Received soft(std::span<const double> x, const Lock& got, bool partial) {
    const Layout& lay = *got.layout;
    Received out;
    static_cast<Lock&>(out) = got;
    const std::int64_t len = static_cast<std::int64_t>(x.size()), step = samples(lay.symbol) + CP;
    auto data = shape(lay, got.n_cw);
    out.ready = got.n_cw;
    if (got.end > len) {
        std::pair<int, int> in{0, 0};
        if (partial)
            for (const auto& q : ready(lay, got.n_cw))
                if (got.at + q.second * step <= len) in = q;
        if (!in.second) throw SyncError("burst runs past the buffer");
        out.ready = in.first;
        data.resize(static_cast<std::size_t>(in.second));
    }
    const std::size_t n = data.size(), nc = static_cast<std::size_t>(lay.nc());
    const auto p = pilot(lay.nc());
    constexpr int margin = CP;
    std::vector<double> part(static_cast<std::size_t>(static_cast<std::int64_t>(n) * step + 2 * margin), 0.0);
    for (std::size_t i = 0; i < part.size(); ++i)
        if (const std::int64_t j = got.at - margin + static_cast<std::int64_t>(i); j >= 0 && j < len) part[i] = x[static_cast<std::size_t>(j)];
    const double off = clock_offset(symbols(part.data() + margin, lay, n), lay, data);
    const auto Y = symbols(resampled(part, margin, n * static_cast<std::size_t>(step), off).data(), lay, n);

    // each data symbol's row, and each dealt cell's place in (n, nc)
    std::vector<std::size_t> row;
    for (std::size_t r = 0; r < n; ++r)
        if (data[r]) row.push_back(r);
    const auto dealt = deal(lay, got.n_cw);
    const auto here = static_cast<std::int32_t>(row.size() * nc);
    std::vector<std::size_t> cell(dealt.size(), SIZE_MAX);
    Mat<cd> mean(n, nc);
    for (std::size_t r = 0; r < n; ++r) std::copy(p.begin(), p.end(), mean[r]);
    Mat<double> var(n, nc), w(n, nc, 1.0);
    std::vector<std::size_t> used;  // the dealt cells that are here
    for (std::size_t i = 0; i < dealt.size(); ++i)
        if (dealt[i] < here) {
            const auto c = static_cast<std::size_t>(dealt[i]);
            cell[i] = row[c / nc] * nc + c % nc;
            w.data[cell[i]] = 0.0;
            used.push_back(i);
        }
    const auto& con = points(lay);
    Points P{con.m, {}, {}, {}};
    for (const auto& c : con.points) {
        P.re.push_back(static_cast<float>(c.real()));
        P.im.push_back(static_cast<float>(c.imag()));
        P.sq.push_back(static_cast<float>(std::norm(c)));
    }
    const auto m = static_cast<std::size_t>(con.m);
    std::vector<cd> h(nc);
    std::vector<double> nk(nc), g(n, 1.0);
    out.llr = Mat<double>(static_cast<std::size_t>(got.n_cw), static_cast<std::size_t>(lay.spec->coded_bits));
    out.cells.resize(used.size());
    for (int it = 0; it < ROUNDS; ++it) {
        std::vector<cd> num(nc);
        std::vector<double> den(nc), count(nc), err(nc);
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t k = 0; k < nc; ++k) {
                const double W = w[r][k] / g[r];
                num[k] += W * (Y[r][k] * std::conj(mean[r][k]));
                den[k] += W * (std::norm(mean[r][k]) + var[r][k]);
                count[k] += w[r][k];
            }
        for (std::size_t k = 0; k < nc; ++k) h[k] = num[k] / std::max(den[k], 1e-12);
        if (it == 0) h = even(h);
        Mat<double> e(n, nc);
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t k = 0; k < nc; ++k) {
                e[r][k] = (std::norm(Y[r][k] - h[k] * mean[r][k]) + std::norm(h[k]) * var[r][k]) * w[r][k];
                err[k] += e[r][k] / g[r];
            }
        for (std::size_t k = 0; k < nc; ++k) err[k] /= std::max(std::max(count[k], 1.0) - 1, 0.5);
        nk = smooth(err, it == 0 ? 15 : 9);
        for (double& v : nk) v = std::max(v, 1e-20);
        for (std::size_t r = 0; r < n; ++r) {
            double on = 0.0, s = 0.0;
            for (std::size_t k = 0; k < nc; ++k) on += w[r][k], s += e[r][k] / nk[k];
            if (on > 0) g[r] = std::max(s / on, 0.3);
        }
        if (it == 0) {  // a few cells' worth says little of a symbol, and nothing of those with no pilot
            std::size_t a = 0;  // (the first symbol is a pilot, and so is the last)
            for (std::size_t r = 1; r < n; ++r)
                if (!data[r]) {
                    const double lo = std::min(g[a], 30.0), hi = std::min(g[r], 30.0);
                    for (std::size_t q = a; q < r; ++q) {
                        if (q == a) continue;
                        g[q] = lo + (hi - lo) * static_cast<double>(q - a) / static_cast<double>(r - a);
                    }
                    g[a] = lo;
                    a = r;
                }
            g[a] = std::min(g[a], 30.0);
        }
        constexpr std::size_t BLOCK = 2048;
        pool::parallel_for((used.size() + BLOCK - 1) / BLOCK, [&](std::size_t b) {
            const std::size_t lo = b * BLOCK, cnt = std::min(BLOCK, used.size() - lo);
            std::array<cd, BLOCK> z, a;
            std::array<double, BLOCK> v{}, s;
            std::vector<double> L(it == ROUNDS - 1 ? cnt * m : 0);
            for (std::size_t i = 0; i < cnt; ++i) {
                const std::size_t c = cell[used[lo + i]], k = c % nc;
                const double gain = std::max(std::norm(h[k]), 1e-20);
                z[i] = Y.data[c] * std::conj(h[k]) / gain;
                v[i] = std::max(nk[k] * g[c / nc] / gain, 1e-6);
            }
            if (it == ROUNDS - 1) std::copy_n(z.begin(), cnt, out.cells.begin() + static_cast<std::ptrdiff_t>(lo));
            demap(z.data(), v.data(), cnt, P, a.data(), s.data(), L.empty() ? nullptr : L.data());
            for (std::size_t i = 0; i < cnt; ++i) {
                const std::size_t j = used[lo + i], c = cell[j];
                mean.data[c] = a[i];
                var.data[c] = s[i];
                if (!L.empty()) std::copy_n(&L[i * m], m, &out.llr.data[j * m]);
            }
        });
        std::fill(w.data.begin(), w.data.end(), 1.0);
    }
    std::fill(out.llr.data.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(out.ready) * out.llr.cols), out.llr.data.end(), 0.0);
    out.snr.resize(nc);
    for (std::size_t k = 0; k < nc; ++k) out.snr[k] = std::norm(h[k]) / nk[k];
    out.symbol_noise = std::move(g);
    out.clock_ppm = off * 1e6;
    return out;
}

}  // namespace data2g::movable
