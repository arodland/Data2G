// The constellation plot's points (app/rx_plot.*), without the GUI: a clean
// CPM burst on the tone view, and which plots are worth showing.

#include <cmath>
#include <complex>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "app/rx_plot.hpp"
#include "arq/engine.hpp"
#include "arq/modes.hpp"
#include "arq/phy.hpp"
#include "check.hpp"
#include "generated/config.hpp"
#include "receiver/receiver.hpp"

using namespace data2g;

namespace {

// Most symbols' strongest tone holds nearly all the energy.
void test_cpm() {
    check::current_step = "constellation: CPM";
    const auto& m = arq::mode_at("fsk8r50-r1/2");
    arq::TxBurst b;
    b.submode = m.name;
    b.slots.push_back({{7, 0, 0}, 0, arq::Bytes(static_cast<std::size_t>(arq::payload_bytes(m)), 0x55)});
    b.slots.push_back({{7, 0, 1}, 0, arq::Bytes(static_cast<std::size_t>(arq::payload_bytes(m)), 0xa3)});
    std::vector<double> y(config::FS / 2, 0.0);
    const auto x = arq::tx_audio(b);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), config::FS / 2, 0.0);
    auto rx = receiver::receive_any(y, config::FS);
    check::is_true(rx.has_value(), "the CPM burst received");
    if (!rx) return;
    arq::BurstHeard heard;
    heard.submode = b.submode;
    heard.heard = arq::heard_of(std::move(*rx));
    const auto plot = app::rx_constellation(heard);
    check::is_true(plot && plot->tones && !plot->symbols.empty(), "a tone plot");
    if (!plot) return;
    check::equal(plot->points.size(), std::size_t{8}, "a wheel of the grid's 8 tones");
    std::size_t clean = 0;  // within a tenth of a tone
    for (const auto& z : plot->symbols)
        for (const auto& q : plot->points) clean += std::abs(z - q) < 0.1f;
    check::is_true(clean > plot->symbols.size() * 9 / 10, "symbols on their tones");
    std::size_t inside = 0;  // shares sum to 1: their centroid inside the wheel
    for (const auto& z : plot->symbols) inside += std::abs(z) <= 1 + 1e-6f;
    check::equal(inside, plot->symbols.size(), "every symbol inside the unit circle");
}

// Two equal static paths 1 ms apart: a notch every 1 kHz. The symbols on it weigh little and scatter the most.
void test_weights() {
    check::current_step = "constellation: weights";
    const auto& m = arq::mode_at("w48-qpsk-r1/2");
    arq::TxBurst b;
    b.submode = m.name;
    b.slots.push_back({{7, 0, 0}, 0, arq::Bytes(static_cast<std::size_t>(arq::payload_bytes(m)), 0x55)});
    const auto x = arq::tx_audio(b);
    constexpr std::size_t LEAD = config::FS / 2, DELAY = config::FS / 1000;
    std::vector<double> y(x.size() + 2 * LEAD, 0.0);
    std::mt19937 rng(1);
    std::normal_distribution<double> noise(0.0, 0.1);
    for (auto& v : y) v = noise(rng);
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[LEAD + i] += x[i] / 2;
        y[LEAD + DELAY + i] += x[i] / 2;
    }
    auto rx = receiver::receive_any(y, config::FS);
    check::is_true(rx.has_value(), "the OFDM burst received");
    if (!rx) return;
    arq::BurstHeard heard;
    heard.submode = b.submode;
    heard.heard = arq::heard_of(std::move(*rx));
    const auto plot = app::rx_constellation(heard);
    check::is_true(plot && !plot->tones, "an IQ plot");
    if (!plot) return;
    check::equal(plot->weights.size(), plot->symbols.size(), "a weight per symbol");
    if (plot->weights.size() != plot->symbols.size()) return;
    double err[2] = {0, 0};
    std::size_t n[2] = {0, 0};
    for (std::size_t i = 0; i < plot->weights.size(); ++i) {
        const float w = plot->weights[i];
        check::is_true(w >= 0 && w <= 1, "a weight in 0 .. 1");
        if (w >= 0.1f && w < 0.5f) continue;
        double d = 1e9;
        for (const auto& q : plot->points) d = std::min(d, double(std::norm(plot->symbols[i] - q)));
        const int strong = w >= 0.5f;
        err[strong] += d;
        ++n[strong];
    }
    check::is_true(n[0] > 0 && n[1] > plot->weights.size() / 3, "faded symbols and strong ones");
    if (n[0] && n[1]) check::is_true(err[0] / double(n[0]) > 3 * err[1] / double(n[1]), "the faded ones scatter more");
}

void test_visible() {
    check::current_step = "constellation: visible";
    app::RxConstellation c;
    c.points = {{1, 1}, {-1, -1}};
    check::is_true(!app::plot_visible(c), "no symbols: nothing to show");
    c.symbols = {{3e7f, -2e7f}, {std::nanf(""), 0}};
    check::is_true(!app::plot_visible(c), "a broken estimate's symbols, all off the plot");
    c.symbols.push_back({0.9f, -1.1f});
    check::is_true(app::plot_visible(c), "one on the plot is enough");
}

}  // namespace

int main() {
    test_cpm();
    test_weights();
    test_visible();
    return check::report("rx_plot");
}
