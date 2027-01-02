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

template <class T>
RxConstellation iq_plot(const std::string& mode, std::span<const std::complex<T>> y, std::string_view points) {
    RxConstellation plot;
    plot.mode = mode;
    const std::size_t step = y.size() / RxConstellation::MAX_SYMBOLS + 1;
    for (std::size_t i = 0; i < y.size(); i += step) plot.symbols.emplace_back(y[i]);
    if (const auto* c = constellation::find(points))
        for (const auto& p : c->points) plot.points.emplace_back(p);
    return plot;
}

// RxConstellation::weights from each symbol's SNR, at iq_plot's step over the same symbols.
std::vector<float> weights_of(const std::vector<double>& snr) {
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
    const auto y = modem::equalized(r);
    auto plot = iq_plot(mode, std::span<const std::complex<double>>(y), r.spec->constellation);
    const auto var = modem::data_var(r, r.est);
    std::vector<double> snr(var.data.size());
    for (std::size_t i = 0; i < snr.size(); ++i) snr[i] = var.data[i] > 0 ? std::norm(r.est.h.data[i]) / var.data[i] : 0.0;
    plot.weights = weights_of(snr);
    return plot;
}

// The first look's symbols: the equalizer's estimates, at unit gain with a variance each.
RxConstellation single_plot(const std::string& mode, const singlecarrier::Turbo& t) {
    auto plot = iq_plot(mode, t.x(), t.mode().constellation);
    std::vector<double> snr;
    for (const float v : t.var()) snr.push_back(v > 0 ? 1.0 / v : 0.0);
    plot.weights = weights_of(snr);
    return plot;
}

// `plot` with rx's failed codewords marked: failed, one per symbol before iq_plot's step.
RxConstellation marked(RxConstellation plot, const arq::ModemRx& rx, const std::vector<std::uint8_t>& failed) {
    plot.n_failed = rx.n_failed();
    plot.n_cw = rx.n_cw();
    const std::size_t step = failed.size() / RxConstellation::MAX_SYMBOLS + 1;
    for (std::size_t i = 0; i < failed.size(); i += step) plot.failed.push_back(failed[i]);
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
    if (b.heard.single) return single_plot(b.submode, b.heard.single->turbo);
    if (b.heard.movable) return iq_plot<float>(b.submode, b.heard.movable->cells, b.heard.movable->layout->spec->constellation);
    if (b.heard.cpm) return tone_plot(b.submode, cpm::shares(b.heard.cpm->E));
    return std::nullopt;
}

std::optional<RxConstellation> rx_constellation(const arq::ModemRx& rx) {
    if (!rx.n_decoded() || !rx.n_failed()) return std::nullopt;
    if (const auto& single = rx.heard().single) {
        std::vector<std::uint8_t> failed(single->turbo.x().size());
        for (std::size_t j = 0; j < failed.size(); ++j) failed[j] = rx.failed(static_cast<int>(j % static_cast<std::size_t>(single->n_cw)));
        return marked(single_plot(rx.submode(), single->turbo), rx, failed);
    }
    if (const auto& m = rx.heard().movable) {  // (the cells are its codewords', one's after another's)
        std::vector<std::uint8_t> failed(m->cells.size());
        for (std::size_t j = 0; j < failed.size(); ++j) failed[j] = rx.failed(static_cast<int>(j * static_cast<std::size_t>(m->n_cw) / failed.size()));
        return marked(iq_plot<float>(rx.submode(), m->cells, m->layout->spec->constellation), rx, failed);
    }
    if (!rx.heard().ofdm) return std::nullopt;
    const auto& r = *rx.heard().ofdm;
    std::vector<std::uint8_t> failed(r.est.h.data.size(), 0);
    for (int s = 0; s < rx.n_cw(); ++s)
        if (rx.failed(s))
            for (const std::size_t j : modem::slot_cells(r, s)) failed[j] = 1;
    return marked(ofdm_plot(rx.submode(), r), rx, failed);
}

RxConstellation rx_constellation(const arq::BurstPreview& p) {
    const std::span<const std::complex<double>> iq(p.iq);
    auto plot = p.ofdm     ? iq_plot(p.submode, iq, p.ofdm->constellation)
                : p.single ? iq_plot(p.submode, iq, p.single->constellation)
                           : tone_plot(p.submode, p.shares);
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
