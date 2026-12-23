#include "rx_plot.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "arq/engine.hpp"
#include "arq/phy.hpp"
#include "constellation/constellation.hpp"
#include "dsp/fft.hpp"
#include "cpm/cpm.hpp"
#include "modem/modem.hpp"
#include "util/mat.hpp"

namespace data2g::app {

namespace {

RxConstellation iq_plot(const std::string& mode, std::span<const std::complex<double>> y, const modem::Spec& spec) {
    RxConstellation plot;
    plot.mode = mode;
    const std::size_t step = y.size() / RxConstellation::MAX_SYMBOLS + 1;
    for (std::size_t i = 0; i < y.size(); i += step) plot.symbols.emplace_back(y[i]);
    if (const auto* c = constellation::find(spec.constellation))
        for (const auto& p : c->points) plot.points.emplace_back(p);
    return plot;
}

// RxConstellation::weights, at iq_plot's step over the same symbols.
std::vector<float> channel_weights(const modem::Received& r) {
    const auto var = modem::data_var(r, r.est);
    std::vector<double> snr(var.data.size());
    for (std::size_t i = 0; i < snr.size(); ++i) snr[i] = var.data[i] > 0 ? std::norm(r.est.h.data[i]) / var.data[i] : 0.0;
    if (snr.empty()) return {};
    auto sorted = snr;
    const auto mid = sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2);
    std::nth_element(sorted.begin(), mid, sorted.end());
    std::vector<float> out;
    const std::size_t step = snr.size() / RxConstellation::MAX_SYMBOLS + 1;
    for (std::size_t i = 0; i < snr.size(); i += step)
        out.push_back(*mid > 0 ? static_cast<float>(std::min(1.0, snr[i] / (2 * *mid))) : 0.5f);
    return out;
}

RxConstellation ofdm_plot(const std::string& mode, const modem::Received& r) {
    auto plot = iq_plot(mode, modem::equalized(r), *r.spec);
    plot.weights = channel_weights(r);
    return plot;
}

// Above 1, the strongest tone's excess counts for more: 32 tones' clusters
// part at +3 dB, and still blur at -3 (runs/tone-wheel/compare-p.png; 1.5 and
// up pull a poor signal onto the rim).
constexpr double EXCESS_POWER = 1.25;

RxConstellation tone_plot(const std::string& mode, const Mat<double>& shares) {
    RxConstellation plot;
    plot.mode = mode;
    plot.tones = true;
    std::vector<std::complex<double>> wheel;
    for (std::size_t k = 0; k < shares.cols; ++k) wheel.push_back(std::polar(1.0, 2 * std::numbers::pi * k / shares.cols));
    for (const auto& w : wheel) plot.points.emplace_back(w);
    const std::size_t step = shares.rows / RxConstellation::MAX_SYMBOLS + 1;
    std::vector<double> row(shares.cols);
    for (std::size_t i = 0; i < shares.rows; i += step) {
        // the median tone is the symbol's noise floor: only the excess counts, or a
        // clean 32-tone symbol's noise in the other 31 pulls it halfway in
        row.assign(shares[i], shares[i] + shares.cols);
        const auto m = row.begin() + row.size() / 2;
        std::nth_element(row.begin(), m, row.end());
        const double floor = row.size() % 2 ? *m : (*m + *std::max_element(row.begin(), m)) / 2;
        std::complex<double> z = 0;
        double total = 0;
        for (std::size_t k = 0; k < shares.cols; ++k) {
            const double e = std::pow(std::max(shares[i][k] - floor, 0.0), EXCESS_POWER);
            z += e * wheel[k];
            total += e;
        }
        plot.symbols.emplace_back(total > 0 ? z / total : z);
    }
    return plot;
}

}  // namespace

bool plot_visible(const RxConstellation& c) {
    if (c.tones) return !c.symbols.empty();
    float reach = 0;
    for (const auto& q : c.points) reach = std::max({reach, std::abs(q.real()), std::abs(q.imag())});
    const float edge = 1.5f * (reach > 0 ? reach : 1.0f);
    return std::any_of(c.symbols.begin(), c.symbols.end(),
                       [&](const auto& z) { return std::abs(z.real()) <= edge && std::abs(z.imag()) <= edge; });
}

std::optional<RxConstellation> rx_constellation(const arq::BurstHeard& b) {
    if (b.heard.ofdm) return ofdm_plot(b.submode, *b.heard.ofdm);
    if (b.heard.cpm) return tone_plot(b.submode, cpm::shares(b.heard.cpm->E));
    return std::nullopt;
}

std::optional<RxConstellation> rx_constellation(const arq::ModemRx& rx) {
    if (!rx.heard().ofdm || !rx.n_decoded() || !rx.n_failed()) return std::nullopt;
    const auto& r = *rx.heard().ofdm;
    auto plot = ofdm_plot(rx.submode(), r);
    plot.n_failed = rx.n_failed();
    plot.n_cw = rx.n_cw();
    std::vector<std::uint8_t> failed(r.est.h.data.size(), 0);
    for (int s = 0; s < rx.n_cw(); ++s)
        if (rx.failed(s))
            for (const std::size_t j : modem::slot_cells(r, s)) failed[j] = 1;
    const std::size_t step = failed.size() / RxConstellation::MAX_SYMBOLS + 1;  // iq_plot's
    for (std::size_t i = 0; i < failed.size(); i += step) plot.failed.push_back(failed[i]);
    return plot;
}

RxConstellation rx_constellation(const arq::BurstPreview& p) {
    auto plot = p.ofdm ? iq_plot(p.submode, p.iq, *p.ofdm) : tone_plot(p.submode, p.shares);
    plot.live = true;
    return plot;
}

std::vector<double> spectrum_db(std::span<const double> block) {
    constexpr std::size_t N = SPECTRUM_N;
    static const std::vector<double> window = [] {
        std::vector<double> w(N);
        for (std::size_t i = 0; i < N; ++i) w[i] = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * double(i) / double(N - 1));
        return w;
    }();
    block = block.last(N);
    std::vector<dsp::cdouble> buf(N);
    for (std::size_t i = 0; i < N; ++i) buf[i] = block[i] * window[i];
    const auto spec = dsp::fft(buf, true);
    std::vector<double> out(N / 2);
    for (std::size_t i = 0; i < N / 2; ++i) out[i] = 20.0 * std::log10(std::abs(spec[i]) / double(N) + 1e-12);
    return out;
}

}  // namespace data2g::app
