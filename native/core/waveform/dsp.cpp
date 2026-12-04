#include "waveform/dsp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>

#include "dsp/dsp.hpp"
#include "tables/predictor.hpp"

namespace data2g::waveform {
namespace {

using config::FS;

constexpr double TWO_PI = 2.0 * std::numbers::pi;
constexpr int HET_G = std::gcd(config::FCENTER, FS);
constexpr int HET_PERIOD = FS / HET_G;  // 16 at 8 kHz, 32 at 16
constexpr int HET_STEP = config::FCENTER / HET_G;  // 3

// k / period is exact for a power-of-two period: as accurate as exp() can be
const std::array<cdouble, HET_PERIOD>& het_table() {
    static const auto t = [] {
        std::array<cdouble, HET_PERIOD> out;
        for (int k = 0; k < HET_PERIOD; ++k) out[static_cast<std::size_t>(k)] = std::polar(1.0, -TWO_PI * k / HET_PERIOD);
        return out;
    }();
    return t;
}

double mean_square(std::span<const double> x) {
    std::vector<double> sq(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) sq[i] = x[i] * x[i];
    return dsp::pairwise_sum(sq) / static_cast<double>(x.size());
}

}  // namespace

std::vector<cdouble> to_baseband(std::span<const double> x, std::int64_t n0) {
    const auto& h = het_table();
    std::int64_t k = (HET_STEP * (n0 % HET_PERIOD)) % HET_PERIOD;
    if (k < 0) k += HET_PERIOD;
    std::vector<cdouble> out(x.size());
    for (std::size_t n = 0; n < x.size(); ++n) {
        out[n] = x[n] * h[static_cast<std::size_t>(k)];
        k += HET_STEP;
        if (k >= HET_PERIOD) k -= HET_PERIOD;
    }
    return out;
}

std::vector<cdouble> freq_correct(std::span<const cdouble> z, double f_hz) {
    std::vector<cdouble> out(z.size());
    for (std::size_t n = 0; n < z.size(); ++n) {
        const double c = f_hz * static_cast<double>(n) / FS;
        out[n] = z[n] * std::polar(1.0, -TWO_PI * (c - std::floor(c)));
    }
    return out;
}

std::vector<cdouble> analytic(std::span<const double> x) {
    const std::size_t n = x.size();
    if (n < static_cast<std::size_t>(config::ANALYTIC_MIN)) return dsp::hilbert(x);
    constexpr std::size_t SEG = config::ANALYTIC_SEG, M = config::ANALYTIC_MARGIN, KEEP = SEG - 2 * M;
    std::vector<double> p(M + n + M + KEEP, 0.0);  // zeros past either end
    std::copy(x.begin(), x.end(), p.begin() + M);
    std::vector<cdouble> out(n);
    for (std::size_t s = 0; s < n; s += KEEP) {
        const auto z = dsp::hilbert(std::span<const double>(p.data() + s, SEG));
        std::copy_n(z.begin() + M, std::min(KEEP, n - s), out.begin() + static_cast<std::ptrdiff_t>(s));
    }
    return out;
}

double envelope_peak(std::span<const double> x) {
    double m = 0.0;
    for (const cdouble& z : analytic(x)) m = std::max(m, std::abs(z));
    return m;
}

std::vector<double> tx_condition(std::span<const double> x, double clip_headroom_db, std::span<const double> overshoot,
                                 std::size_t active_lo, std::size_t active_hi, std::pair<double, double> bandpass,
                                 const Projector& project, std::span<const double> closing, bool by_input) {
    active_hi = std::min(active_hi, x.size());
    active_lo = std::min(active_lo, active_hi);
    const auto active = [&](std::span<const double> v) { return v.subspan(active_lo, active_hi - active_lo); };
    std::vector<double> out(x.begin(), x.end());
    const double power = mean_square(active(x));
    if (!(power > 0)) return out;  // silence, or (NaN) an empty active range
    // mean envelope power is 2x mean real power
    const double thresh = std::sqrt(2 * power) * std::pow(10.0, clip_headroom_db / 20);
    const std::vector<double> taps = dsp::firwin_bandpass(config::TX_FILTER_TAPS, bandpass.first, bandpass.second, FS);
    std::vector<double> ks(overshoot.begin(), overshoot.end());
    if (project) ks.insert(ks.end(), closing.begin(), closing.end());
    for (std::size_t i = 0; i < ks.size(); ++i) {
        const double k = ks[i];
        const std::vector<cdouble> z = analytic(out);
        // most samples are under the threshold: scale exactly 1, so skip abs and pow there (the
        // margin keeps a sample whose abs() rounds onto the threshold on the full path)
        const double below2 = thresh * thresh * (1 - 1e-12);
        for (std::size_t j = 0; j < out.size(); ++j) {
            if (std::norm(z[j]) < below2) {
                out[j] = z[j].real();
                continue;
            }
            double scale = std::min(1.0, thresh / std::max(std::abs(z[j]), 1e-12));
            // numpy computes `** 2.0` as a square, any other power with pow
            if (k == 2.0) scale = scale * scale;
            else if (k != 1.0) scale = std::pow(scale, k);
            out[j] = z[j].real() * scale;
        }
        out = dsp::convolve_same(out, taps);
        if (project && i < overshoot.size()) out = project(out);
    }
    const double rms = std::sqrt(by_input ? power : mean_square(active(out)));
    for (double& v : out) v /= rms;
    return out;
}

double clip_level(double clip_headroom_db) { return std::sqrt(2.0) * std::pow(10.0, clip_headroom_db / 20); }

std::optional<double> tx_regrowth_db(std::string_view mode, int cap) {
    if (cap < 0 || cap > 2) throw std::out_of_range("no bandwidth cap " + std::to_string(cap));
    for (const auto& r : tables::TX_REGROWTH_DB)
        if (r.mode == mode) return r.db[cap];
    return std::nullopt;
}

double tx_regrowth_db_of(std::string_view mode, int cap) {
    if (const auto r = tx_regrowth_db(mode, cap)) return *r;
    throw std::out_of_range("no TX regrowth for " + std::string(mode) + ": run scripts/tx_regrowth.py --write");
}

double papr_db(std::span<const double> x) {
    if (x.empty()) throw std::invalid_argument("papr_db of no samples");
    const std::vector<cdouble> z = dsp::hilbert(x);
    std::vector<double> env2(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) {
        const double a = std::abs(z[i]);
        env2[i] = a * a;
    }
    const double mean = dsp::pairwise_sum(env2) / static_cast<double>(env2.size());
    return 10 * std::log10(*std::max_element(env2.begin(), env2.end()) / mean);
}

}  // namespace data2g::waveform
