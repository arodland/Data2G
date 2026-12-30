// Python-free checks of the equalizer port. Parity with data2g/equalizer.py
// is tests/test_native_equalizer.py's job.

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <vector>

#include "check.hpp"
#include "equalizer/equalizer.hpp"
#include "util/linalg.hpp"

using namespace data2g;
using cd = std::complex<double>;

namespace {

// Braces, not cd(g(rng), g(rng)): the order a call's arguments are evaluated
// in is unspecified (GCC goes right to left on x86-64, left to right on
// aarch64), so the two platforms drew different noise. A braced list is
// evaluated left to right everywhere.
//
// A static two-path channel's frequency response on the band's carriers,
// plus complex Gaussian noise of variance n0, at every pilot.
Mat<cd> two_path(const std::vector<double>& bb, int n_p, int d_a, int d_b, double n0, std::mt19937_64& rng) {
    std::normal_distribution<double> g(0.0, std::sqrt(n0 / 2));
    Mat<cd> h(static_cast<std::size_t>(n_p), bb.size());
    for (int p = 0; p < n_p; ++p)
        for (std::size_t k = 0; k < bb.size(); ++k) {
            const double w = -2 * std::numbers::pi * bb[k] / config::FS;
            h[static_cast<std::size_t>(p)][k] =
                std::polar(1.0, w * d_a) + 0.7 * std::polar(1.0, w * d_b + 1.0) + cd{g(rng), g(rng)};
        }
    return h;
}

}  // namespace

int main() {
    check::report_crashes_instead_of_prompting();
    check::Watchdog dog(120, "test_equalizer");
    std::mt19937_64 rng(1);

    // LU against a known product, real and complex.
    {
        std::vector<double> a = {4, 1, 2, 1, 3, 0, 2, 0, 5}, x = {1, -2, 3};
        std::vector<double> b = {4 - 2 + 6, 1 - 6, 2 + 15};
        linalg::lu_solve(a.data(), 3, b.data(), 1);
        check::close(b, x, 1e-12, "real lu_solve");
        std::vector<cd> ac = {{0, 1}, {2, 0}, {1, -1}, {0, 0}}, bc = {{0, 1}, {1, -1}};  // x = (1, 0)
        linalg::lu_solve(ac.data(), 2, bc.data(), 1);
        check::close(bc, std::vector<cd>{{1, 0}, {0, 0}}, 1e-12, "complex lu_solve with pivoting");
    }

    // Hermitian Jacobi: A v = lambda v for every pair.
    {
        const int n = 6;
        std::normal_distribution<double> g;
        std::vector<cd> m(n * n);
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j) {
                m[i * n + j] = i == j ? cd(g(rng)) : cd{g(rng), g(rng)};
                m[j * n + i] = std::conj(m[i * n + j]);
            }
        auto a = m;
        std::vector<cd> v;
        const auto lam = linalg::hermitian_eigen(a, v, n);
        double worst = 0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                cd s = 0;
                for (int k = 0; k < n; ++k) s += m[i * n + k] * v[k * n + j];
                worst = std::max(worst, std::abs(s - lam[j] * v[i * n + j]));
            }
        check::is_true(worst < 1e-12, "hermitian_eigen residual");
    }

    const auto w = equalizer::bb(config::BANDS[0]);
    check::equal(w.front(), -550.0, "wide bb[0]");
    check::equal(w.back(), 600.0, "wide bb[-1]");

    // Two paths 24 samples apart are found, the window centred on them, and
    // the smoothed estimate is closer to the truth than the raw pilots.
    {
        const auto clean = two_path(w, 33, 3, 27, 0.0, rng);
        auto noisy = clean;
        std::normal_distribution<double> g(0.0, std::sqrt(0.01 / 2));
        for (auto& x : noisy.data) x += cd{g(rng), g(rng)};
        const auto sup = equalizer::delay_support(noisy, w);
        const bool hf = check::hf_only("two paths 24 samples apart: 3 ms on HF, a 1.5 ms echo under 2 profile bins at 16 kHz (FM's CP is M4's)");
        if (hf) check::is_true(std::abs(sup.first - 3) <= 1 && std::abs(sup.second - 27) <= 1, "two-path support");
        check::equal(equalizer::window_shift({0, 33}), 0, "window_shift rounds half to even (0.5 -> 0)");
        check::equal(equalizer::window_shift({0, 35}), 2, "window_shift rounds half to even (1.5 -> 2)");
        if (hf) {
            check::equal(equalizer::window_fold({16, 16}, config::NC), 28, "window_fold: one path, the prefix less its guard");
            check::equal(equalizer::window_fold({16, 16}, 10, 200.0), 0, "window_fold: a narrow band, loud");
            check::equal(equalizer::window_fold({16, 16}, 10), 12, "window_fold: a narrow band's unresolved spread");
        }
        check::equal(equalizer::window_fold({0, 32}, config::NC), 0, "window_fold: paths fill the prefix");
        const auto est = equalizer::estimate(noisy, sup, w);
        check::is_true(std::abs(est.n0 - 0.01) < 0.003, "noise from the pilot residual");
        check::is_true(est.p_sig > 1.3 && est.p_sig < 1.7, "signal power 1 + 0.49");
        // Noise alone moves a static channel's estimate: over 400 seeds of
        // this channel the median is 0.03 Hz, the max 0.11, and this draw
        // gives 0.12. 0.2 still tells static from fading (DEFAULT_SPREAD_HZ
        // is 2). C++-only: parity is test_native_equalizer.py's.
        check::is_true(est.spread_hz <= 0.2, "static channel: small spread");
        double err = 0;
        for (std::size_t r = 0; r < est.h.rows; ++r)
            for (std::size_t k = 0; k < w.size(); ++k) err += std::norm(est.h[r][k] - clean[0][k]);
        err /= static_cast<double>(est.h.data.size());
        check::is_true(err < 0.01 / 4, "interpolated estimate beats the raw pilots");

        // refine with every data cell known exactly (z = the channel, high
        // weight) lands on the channel.
        const std::size_t F = 32, S = 5;
        Mat<cd> z(F * S, w.size());
        Mat<double> wt(F * S, w.size(), 1e3), tr(F, S);
        std::vector<double> tp(33);
        for (std::size_t p = 0; p < 33; ++p) tp[p] = static_cast<double>(p) * equalizer::FRAME_S;
        for (std::size_t f = 0; f < F; ++f)
            for (std::size_t s = 0; s < S; ++s) {
                tr[f][s] = (static_cast<double>(f) * 6 + static_cast<double>(s) + 1) * config::NSYM / config::FS;
                for (std::size_t k = 0; k < w.size(); ++k) z[f * S + s][k] = clean[0][k];
            }
        const auto [h, mse] = equalizer::refine(noisy, tp, z, wt, tr, sup, est.p_sig, est.spread_hz, est.n0, w);
        double e2 = 0;
        for (std::size_t r = 0; r < h.rows; ++r)
            for (std::size_t k = 0; k < w.size(); ++k) e2 += std::norm(h[r][k] - clean[0][k]);
        if (hf) check::is_true(e2 / static_cast<double>(h.data.size()) < 1e-4, "refine on known cells");
    }

    // Narrow band: the residual has no room, so the preamble's noise is used.
    {
        const auto n4 = equalizer::bb(config::BANDS[2]);
        const int d = 10 * config::FS / 8000;  // 1.25 ms: wide enough to take the band's rank
        const auto h = two_path(n4, 9, 0, d, 0.01, rng);
        const auto sm = equalizer::freq_smooth(h, {0, d}, n4);
        check::is_true(std::isinf(sm.n0) && sm.r == 2, "n4: rank capped at nc - 2, no residual noise");
        bool threw = false;
        try {
            equalizer::estimate(h, {0, d}, n4);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check::is_true(threw, "n4 without n0_pre throws");
        const std::vector<double> pre = {0.01, 0.01, 0.01, 0.01};
        check::equal(equalizer::estimate(h, {0, d}, n4, 0.02, pre).n0, 0.02, "n4 takes n0_pre");
    }

    // support_slack: n10 can't resolve a path 3 ms late, so at 30 dB the
    // padded order is picked (and carried to refine by estimate); in noise
    // on a flat channel the padded dimensions hold only noise.
    {
        const auto n10 = equalizer::bb(config::BANDS[1]);
        const auto h = two_path(n10, 17, 0, 24, 1e-3, rng);
        const auto sup = equalizer::delay_support(h, n10);
        check::equal(equalizer::support_slack(h, sup, n10, 1e-3), equalizer::PADDED_SLACK, "n10 3 ms path: padded");
        check::equal(equalizer::estimate(h, sup, n10, 1e-3).slack, equalizer::PADDED_SLACK, "estimate carries it");
        const auto flat = two_path(n10, 17, 0, 0, 3.0, rng);
        check::equal(equalizer::support_slack(flat, equalizer::delay_support(flat, n10), n10, 3.0),
                     equalizer::SUPPORT_SLACK, "flat in noise: tight");
        if (check::hf_only("n10 notched-Hann sidelobe suppression (#596)")) {
            Mat<cd> h1(3, n10.size());
            for (std::size_t r = 0; r < 3; ++r)
                for (std::size_t k = 0; k < n10.size(); ++k)
                    h1[r][k] = std::polar(1.0, -2.0 * std::numbers::pi * n10[k] * 6.0 / config::FS);
            for (std::size_t r = 0; r < 3; ++r) h1[r][4] = cd(0.0);
            const auto s1 = equalizer::delay_support(h1, n10, -15.0, 0.004);
            check::is_true(s1.first == 6 && s1.second == 6, "n10 zeroed carrier: no false sidelobe");
            Mat<cd> h2(3, n10.size());
            for (std::size_t r = 0; r < 3; ++r)
                for (std::size_t k = 0; k < n10.size(); ++k)
                    h2[r][k] = std::polar(1.0, -2.0 * std::numbers::pi * n10[k] * 6.0 / config::FS)
                             + std::polar(0.5, -2.0 * std::numbers::pi * n10[k] * 46.0 / config::FS);
            for (std::size_t r = 0; r < 3; ++r) h2[r][4] = cd(0.0);
            const auto s2 = equalizer::delay_support(h2, n10, -15.0, 0.004);
            check::is_true(std::abs(s2.first - 6) <= 2 && std::abs(s2.second - 46) <= 2,
                           "n10 zeroed carrier: real second path kept");
        }
    }

    // hot_carriers / noisy_carriers / residual_cfo (issue #330).
    {
        Mat<cd> h(20, 48, cd(1.0, 0.0));
        for (std::size_t p = 0; p < 20; ++p)
            h[p][37] += std::polar(3.0, -2.0 * std::numbers::pi * 0.2 * static_cast<double>(p));
        const auto hot = equalizer::hot_carriers(h);
        for (std::size_t k = 0; k < 48; ++k) check::equal(hot[k], static_cast<char>(k == 37), "hot_carriers");
        check::is_true(std::abs(equalizer::residual_cfo(h)) < 1e-12, "residual_cfo drops hot carrier");
        std::vector<double> nk(48, 1.0);
        nk[8] = 16.0;
        nk[9] = 160.0;
        const auto noisy = equalizer::noisy_carriers(nk);
        for (std::size_t k = 0; k < 48; ++k)
            check::equal(noisy[k], static_cast<char>(k == 8 || k == 9), "noisy_carriers");
        for (std::size_t p = 0; p < 20; ++p)
            h[p][8] += std::polar(1.5, -2.0 * std::numbers::pi * 0.2 * static_cast<double>(p));
        check::is_true(std::abs(equalizer::residual_cfo(h, noisy)) < 1e-12, "residual_cfo drops excluded carrier");
        // Weaker on-carrier tone (below HOT_CARRIER x median power) caught by innovation check.
        Mat<cd> hw(20, 48, cd(1.0, 0.0));
        for (std::size_t p = 0; p < 20; ++p)
            hw[p][12] += std::polar(2.0, -2.0 * std::numbers::pi * 0.2 * static_cast<double>(p));
        check::is_true(std::abs(equalizer::residual_cfo(hw)) < 1e-12, "residual_cfo drops innovation outlier");
        std::vector<char> all(48, 1);
        check::is_true(std::isfinite(equalizer::residual_cfo(h, all)), "residual_cfo all-excluded fallback");
    }

    // per_carrier_noise: one hot carrier gets its own (shrunk) level.
    {
        std::vector<double> p(24, 1.0);
        p[5] = 10.0;
        const auto n = equalizer::per_carrier_noise(p, 33);
        check::equal(n[0], 1.0, "clean carrier keeps the band level");
        check::close(std::vector<double>{n[5]}, std::vector<double>{(33 * 10.0 + 8) / 41}, 1e-12, "hot carrier");
        bool threw = false;
        try {
            equalizer::per_carrier_noise(p, 0);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        check::is_true(threw, "samples outside the gamma table throws");
    }
    return check::report("test_equalizer");
}
