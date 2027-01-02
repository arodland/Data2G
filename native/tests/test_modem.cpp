// The burst modem with no Python: known answers from the reference (CRC-6,
// header bits, Accept caps), header round trips, and loopbacks through
// modulate -> find_burst / receive / demodulate, the header copy included.
// Parity: tests/test_native_modem.py.

#include <algorithm>
#include <random>
#include <string>

#include "check.hpp"
#include "codes/codes.hpp"
#include "front/front.hpp"
#include "modem/modem.hpp"
#include "waveform/dsp.hpp"
#include "waveform/ofdm.hpp"
#include "waveform/sync.hpp"

using namespace data2g;

namespace {

std::vector<std::vector<std::uint8_t>> payloads(const config::Submode& s, int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<std::vector<std::uint8_t>> out(static_cast<std::size_t>(n));
    for (auto& p : out)
        for (int i = 0; i < s.payload_bytes; ++i) p.push_back(static_cast<std::uint8_t>(rng() & 0xFF));
    return out;
}

// pad, burst, pad, plus white noise at `sigma` per sample
// The burst without HF's universal front: what a CAP_NOFRONT session sends, read by the modem's own search
// (the front's path: tests/test_front.py, test_native_front.py).
std::vector<double> bare(const std::vector<double>& x) {
    return {x.begin() + (front::enabled() ? front::ofdm_samples() : 0), x.end()};
}

std::vector<double> on_air(const std::vector<double>& x, std::size_t pad, double sigma, unsigned seed) {
    std::vector<double> y(pad, 0.0);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), pad, 0.0);
    std::mt19937 rng(seed);
    std::normal_distribution<double> n(0.0, sigma);
    for (double& v : y) v += n(rng);
    return y;
}

}  // namespace

int main() {
    check::report_crashes_instead_of_prompting();
    check::Watchdog watchdog(300, "test_modem");

    check::current_step = "header";
    // PROTOCOL_VERSION 16's seed (Python's modem.crc6 and header_bits)
    if (check::hf_only("crc6 goldens seeded with HF's version")) {
        check::equal(modem::crc6(0), 20, "crc6(0)");
        check::equal(modem::crc6(100), 62, "crc6(100)");
        check::equal(modem::crc6(1023), 37, "crc6(1023)");
    }
    const std::vector<std::uint8_t> want{0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0};
    const auto hb = modem::header_bits(7, 3, "w");
    if (check::hf_only("header_bits golden: its CRC-6 is seeded with HF's version"))
        check::is_true(std::vector<std::uint8_t>(hb.begin(), hb.begin() + 16) == want, "header_bits(7, 3) first 16");
    for (auto band : modem::SYNC_BANDS) {
        for (const auto& s : config::SUBMODES) {
            if (s.sync_band != band) continue;
            for (int n : {1, config::max_codewords(band)}) {
                std::vector<double> soft;
                for (auto b : modem::header_bits(s.index, n, band)) soft.push_back(1.0 - 2.0 * b);
                const auto h = modem::decode_header(soft, band);
                check::is_true(h.spec == &s && h.n_cw == n && h.score > 0.999, std::string(s.name) + " header roundtrip");
            }
        }
    }
    const auto acc = modem::Accept::of({}, 4.0);
    check::equal(acc.max_cw[0].second, 6, "Accept.of(None, 4): ack-4f cap");
    check::equal(acc.max_cw[1].second, 3, "Accept.of(None, 4): polar-k96-f8 cap");
    // every submode's sync band, sorted (HF: n10, w, w48), but FM's codes of none
    std::vector<std::string_view> sync_bands;
    for (const auto& s : config::SUBMODES)
        if (s.sync_band != "fm") sync_bands.push_back(s.sync_band);
    std::sort(sync_bands.begin(), sync_bands.end());
    sync_bands.erase(std::unique(sync_bands.begin(), sync_bands.end()), sync_bands.end());
    check::is_true(acc.bands() == sync_bands, "Accept bands sorted");

    check::current_step = "loopback";
    for (const char* name : {"ack-1f", "qpsk-r1/2", "n4-ack-2f", "n10-qpsk-r1/3", "w48-16qam-r1/2", "w48-64l-r1/2"}) {
        if (!config::submode(name)) continue;  // FM has no n4
        const auto& s = *config::submode(name);
        const auto sent = payloads(s, 2, 7);
        const auto y = on_air(bare(modem::modulate(sent, s)), 3000, 0.05, 3);
        const auto b = modem::demodulate(y);
        check::is_true(b.spec == &s && b.payloads == sent && b.crc_ok == std::vector<bool>{true, true},
                       std::string(name) + " loopback");
        // the streaming search: from a prefix holding the head
        const std::size_t head = 3000 + config::LEADIN_SAMPLES + modem::head_samples(s.sync_band) + 2 * config::NSYM;
        const auto lock = modem::find_burst(std::span(y).first(head));
        check::is_true(lock.spec == &s && lock.n_cw == 2, std::string(name) + " find_burst");
        check::equal(lock.end, modem::burst_end(lock.p0, s, 2), std::string(name) + " burst end");
        check::is_true(lock.start >= 3000 + config::LEADIN_SAMPLES - 40 && lock.start <= 3000 + config::LEADIN_SAMPLES + 40,
                       std::string(name) + " preamble start");
        const auto c = modem::pilot_coherence(y, lock, 8);
        check::is_true(c.size() >= 2 && c[0] > 0.9, std::string(name) + " pilots coherent");
    }

    check::current_step = "header copy";
    {
        const auto& s = *config::submode("qpsk-r1/5");
        const auto sent = payloads(s, 1, 9);
        auto x = bare(modem::modulate(sent, s));
        const int wipe = config::preamble_samples(config::band("w")) + modem::header_samples("w");
        std::fill(x.begin() + config::LEADIN_SAMPLES, x.begin() + config::LEADIN_SAMPLES + wipe, 0.0);
        const auto y = on_air(x, 2000, 0.05, 5);
        bool threw = false;
        try {
            modem::receive(y);
        } catch (const modem::SyncError&) {
            threw = true;
        }
        check::is_true(threw, "no preamble: receive fails");
        double peak = 0;
        const auto lock = modem::find_copy(y, "w", nullptr, nullptr, {}, &peak);
        check::is_true(lock.has_value() && lock->spec == &s && lock->copy.has_value() && peak > modem::COPY_DETECT,
                       "find_copy locks");
        if (lock) {
            const auto b = modem::decode_received(modem::receive(y, {}, nullptr, {}, &*lock));
            check::is_true(b.payloads == sent && b.crc_ok[0], "copy lock decodes");
        }
    }

    check::current_step = "noise";
    {
        const auto y = on_air(std::vector<double>(16000, 0.0), 0, 1.0, 11);
        bool threw = false;
        try {
            modem::find_burst(y);
        } catch (const modem::SyncError&) {
            threw = true;
        }
        check::is_true(threw, "noise: no burst");
        check::is_true(!modem::find_copy(y, "w48").has_value(), "noise: no copy lock");
    }

    // The live preview's frame (preview_frame): exactly one frame and its closing pilot, so it must
    // read at fixed timing. Free-running, its timing tracker stepped 2 samples on FM's audio past
    // the end, and the throw killed the engine thread ("burst truncated").
    check::current_step = "preview frame";
    {
        std::mt19937 rng(7);
        std::normal_distribution<double> g;
        int threw = 0, n = 0;
        for (const auto& s : config::SUBMODES) {
            if (s.sync_band == "fm") continue;  // (a movable band is shown by its groups)
            for (int i = 0; i < 40; ++i, ++n) {
                std::vector<double> x(modem::PREVIEW_SAMPLES);
                for (auto& v : x) v = g(rng);
                try {
                    const auto y = modem::preview_frame(x, 0.0, s, 1);
                    check::is_true(!y.empty(), "a preview frame has cells");
                } catch (const modem::SyncError&) {
                    ++threw;
                }
            }
        }
        check::equal(threw, 0, "preview_frame never throws on a whole frame (" + std::to_string(n) + " tried)");
    }

    check::current_step = "comb full reuse and fold_presence demean";
    if (check::hf_only("n10 scattered-pilot CombStream is HF-only")) {
        std::mt19937 rng(23);
        std::normal_distribution<double> g;
        std::vector<double> x(3 * config::FS);
        for (auto& v : x) v = g(rng);
        const auto z = waveform::to_baseband(x, 0);
        waveform::StreamDetector det(waveform::band("n10"));
        det.feed(z);
        modem::CombStream a("n10"), b("n10");
        check::is_true(a.can_use_full(), "n10 CombStream derives last comb from full StreamDetector");
        a.feed(z, &det);
        b.feed(z, nullptr);
        const auto pa = a.products_from(0), pb = b.products_from(0);
        check::equal(pa.start, pb.start, "n10 comb full start");
        check::equal(pa.cols, pb.cols, "n10 comb full cols");
        double max_diff = 0.0;
        for (std::size_t r = 0; r < pa.rows.size(); ++r)
            for (std::size_t c = 0; c < pa.cols; ++c) max_diff = std::max(max_diff, std::abs(pa.rows[r][c] - pb.rows[r][c]));
        check::is_true(max_diff < 1e-11, "n10 comb full matches standalone");
        // fold_presence(..., demean=true) matches explicit row-mean subtraction
        Mat<std::complex<double>> raw(12, 64), dm(12, 64);
        for (std::size_t r = 0; r < raw.rows; ++r) {
            std::complex<double> mu{0, 0};
            for (std::size_t c = 0; c < raw.cols; ++c) {
                raw[r][c] = {g(rng) + 2.5, g(rng) - 1.3};
                mu += raw[r][c];
            }
            mu /= static_cast<double>(raw.cols);
            for (std::size_t c = 0; c < raw.cols; ++c) dm[r][c] = raw[r][c] - mu;
        }
        const auto [pk1, ct1] = modem::fold_presence(raw, 1.5, 4, {}, true);
        const auto [pk2, ct2] = modem::fold_presence(dm, 1.5, 4, {}, false);
        check::is_true(std::abs(pk1 - pk2) < 1e-12 && std::abs(ct1 - ct2) < 1e-12, "fold_presence demean matches");
    }

    return check::report("test_modem");
}
