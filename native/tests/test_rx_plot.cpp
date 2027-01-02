// The constellation plot's points (app/rx_plot.*), without the GUI: a clean
// CPM burst on the tone view, and which plots are worth showing.

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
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
#include "modem/modem.hpp"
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

// FM: a burst on a movable band: its cells by its codewords, on their points.
void test_movable() {
    if (config::PROFILE != "fm") return;
    check::current_step = "constellation: movable band";
    const auto& m = arq::mode_at("fm-16qam-r41");
    arq::TxBurst b;
    b.submode = m.name;
    for (int i = 0; i < 4; ++i) b.slots.push_back({{7, 0, i}, 0, arq::Bytes(static_cast<std::size_t>(arq::payload_bytes(m)), 0x55)});
    std::vector<double> y(config::FS / 2, 0.0);
    const auto x = arq::tx_audio(b);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), config::FS / 2, 0.0);
    std::mt19937 rng(1);
    std::normal_distribution<double> noise(0.0, 0.02);
    for (double& v : y) v += noise(rng);
    auto rx = receiver::receive_any(y, config::FS);
    check::is_true(rx && std::holds_alternative<movable::Received>(*rx), "the movable burst received");
    if (!rx) return;
    arq::BurstHeard heard;
    heard.submode = b.submode;
    heard.heard = arq::heard_of(std::move(*rx));
    check::equal(heard.heard.movable->cells.size(), static_cast<std::size_t>(4 * m.ofdm->coded_bits / m.ofdm->bits_per_cu), "every cell");
    const auto plot = app::rx_constellation(heard);
    check::is_true(plot && plot->points.size() == 16 && !plot->symbols.empty(), "a 16-QAM plot");
    std::size_t clean = 0;
    for (const auto& z : plot->symbols)
        for (const auto& q : plot->points) clean += std::abs(z - q) < 0.2f;
    check::is_true(clean > plot->symbols.size() * 9 / 10, "symbols on their points");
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

// Two codewords, the second's cells overwritten with noise: its symbols marked, the first's not.
void test_failed() {
    check::current_step = "constellation: failed codewords";
    const auto& m = arq::mode_at("w48-qpsk-r1/2");
    arq::TxBurst b;
    b.submode = m.name;
    const auto n = static_cast<std::size_t>(arq::payload_bytes(m));
    b.slots.push_back({{7, 0, 0}, 0, arq::Bytes(n, 0x55)});
    b.slots.push_back({{7, 0, 1}, 0, arq::Bytes(n, 0xa3)});
    std::vector<double> y(config::FS / 2, 0.0);
    const auto x = arq::tx_audio(b);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), config::FS / 2, 0.0);
    auto rx = receiver::receive_any(y, config::FS);
    check::is_true(rx.has_value(), "the OFDM burst received");
    if (!rx) return;
    auto heard = arq::heard_of(std::move(*rx));
    const auto read = [&](int key1) {  // each slot's decode, then its plot
        arq::ModemRx r(heard);
        r.decode(0, {7, 0, 0}, 0, nullptr);
        r.decode(1, {key1, 0, 1}, 0, nullptr);
        return app::rx_constellation(r);
    };
    check::is_true(!read(7), "all decoded: nothing to mark");

    auto bad = std::make_shared<modem::Received>(*heard.ofdm);
    const auto cells = modem::slot_cells(*bad, 1);
    std::mt19937 rng(1);
    std::normal_distribution<double> noise;
    for (const std::size_t j : cells) {
        const std::size_t row = j / bad->raw.cols, frame = row / config::DATA_SYMS_PER_FRAME;
        bad->raw[frame * config::SYMS_PER_FRAME + 1 + row % config::DATA_SYMS_PER_FRAME][j % bad->raw.cols] = {noise(rng), noise(rng)};
    }
    heard.ofdm = bad;
    const auto plot = read(7);
    check::is_true(plot.has_value(), "one failed: marked");
    if (!plot) return;
    check::equal(plot->n_failed, 1, "one failed");
    check::equal(plot->n_cw, 2, "of two");
    check::equal(plot->failed.size(), plot->symbols.size(), "a mark per symbol");
    check::equal(plot->symbols.size(), bad->est.h.data.size(), "every symbol plotted, so the marks are the cells");
    std::vector<std::uint8_t> want(plot->failed.size(), 0);
    for (const std::size_t j : cells) want.at(j) = 1;
    check::is_true(plot->failed == want, "the second codeword's symbols, and only those");

    arq::ModemRx other(heard);
    other.decode(0, {8, 0, 0}, 0, nullptr);
    check::is_true(!app::rx_constellation(other), "none of it ours: not marked");
}

// A single-carrier burst: its first look's symbols on the mode's points, and a codeword that didn't decode marked.
void test_single() {
    check::current_step = "constellation: single carrier";
    if (config::PROFILE != "hf") return;
    const auto& m = arq::mode_at("sc24-16-r3/4");
    constexpr int CW = 6;
    arq::TxBurst b;
    b.submode = m.name;
    for (int i = 0; i < CW; ++i) b.slots.push_back({{7, 0, i}, 0, arq::Bytes(static_cast<std::size_t>(arq::payload_bytes(m)), static_cast<std::uint8_t>(0x35 + i))});
    std::vector<double> y(config::FS / 2, 0.0);
    const auto x = arq::tx_audio(b);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), config::FS / 2, 0.0);
    std::mt19937 rng(1);
    std::normal_distribution<double> noise(0.0, 0.01);
    for (auto& v : y) v += noise(rng);
    auto rx = receiver::receive_any(y, config::FS, std::nullopt, false, true);
    std::optional<arq::Heard> heard;
    if (rx) heard = arq::heard_of(std::move(*rx));
    check::is_true(heard && heard->single, "the single-carrier burst received");
    if (!heard || !heard->single) return;
    arq::BurstHeard h;
    h.submode = b.submode;
    h.heard = *heard;
    const auto plot = app::rx_constellation(h);
    check::is_true(plot && !plot->tones && app::plot_visible(*plot), "an IQ plot");
    if (!plot) return;
    check::equal(plot->points.size(), std::size_t{16}, "the mode's 16 points");
    check::equal(plot->weights.size(), plot->symbols.size(), "a weight per symbol");
    double err = 0;
    for (const auto& z : plot->symbols) {
        double d = 1e9;
        for (const auto& q : plot->points) d = std::min(d, double(std::norm(z - q)));
        err += d / double(plot->symbols.size());
    }
    check::is_true(err < 0.02, "symbols on the points: mean square " + std::to_string(err));

    arq::ModemRx r(*heard);
    for (int i = 0; i < CW; ++i) r.decode(i, {i == 2 ? 8 : 7, 0, i}, 0, nullptr);  // the third under another station's key
    const auto part = app::rx_constellation(r);
    check::is_true(part && part->n_failed == 1 && part->n_cw == CW, "one of six failed");
    if (!part) return;
    const auto n = heard->single->turbo.x().size(), step = n / app::RxConstellation::MAX_SYMBOLS + 1;
    bool right = part->failed.size() == part->symbols.size();
    for (std::size_t i = 0; i < part->failed.size(); ++i) right &= part->failed[i] == (i * step % CW == 2);
    check::is_true(right, "its symbols marked, and only those");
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
    test_movable();
    test_weights();
    test_failed();
    test_single();
    test_visible();
    return check::report("rx_plot");
}
