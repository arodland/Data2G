// A received burst as constellation-plot points: the engine's
// arq::BurstHeard (once received) or arq::BurstPreview (live, as it arrives)
// turned into what gui/constellation.hpp draws. OFDM through
// modem::equalized and single carrier through its first look (singlecarrier::Turbo::x),
// with the mode's constellation::find; CPM through cpm::shares. Called on the session stage (heard) and the receive thread
// (live); pure functions, no Qt.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace data2g::arq {
struct BurstHeard;
struct BurstPreview;
class ModemRx;
}  // namespace data2g::arq

namespace data2g::app {

// The newest burst's data symbols, for a constellation plot. OFDM and single carrier: equalized
// IQ. CPM (tones): a tone wheel, tone k at exp(2 pi i k / M) and each symbol
// its shares' centroid there, so a clean one sits on its tone and noise pulls
// it to the centre (the median tone, the noise floor, taken off first), a frequency offset turns it toward the next tone, a carrier
// drags every symbol toward its own.
// live: the burst is still arriving (--live-constellation), OFDM frames
// equalized one at a time (modem::preview_frame), single carrier's blocks as they are looked at; lost: it ended undecoded,
// the live view all there is.
// weights (a decoded OFDM or single-carrier burst's only, else empty): how well each symbol was
// received, its |h|^2 / noise over twice the burst's median, at most 1: 0.5
// is the median. Equalizing divides by h, so a faded carrier's symbols
// scatter widely though the decoder counts them for little: drawn dim
// (dot_alpha), they read as a fade.
// failed, n_failed, n_cw: an OFDM or single-carrier burst read only in part (the burst log's
// "Incomplete data"), the symbols of the codewords that did not decode.
struct RxConstellation {
    std::string mode;
    bool tones = false, live = false, lost = false;
    std::vector<std::complex<float>> symbols;  // at most MAX_SYMBOLS, spread over the burst
    std::vector<float> weights;                // one per symbol, 0 .. 1, or empty: all 0.5
    std::vector<std::uint8_t> failed;          // one per symbol, 1: its codeword did not decode; or empty: none
    int n_failed = 0, n_cw = 0;                // codewords; 0 with failed empty
    std::vector<std::complex<float>> points;   // the ideal: the mode's constellation, or the M tones
    static constexpr std::size_t MAX_SYMBOLS = 4000;
    // Symbol i's dot opacity, 0 .. 1 (web/index.html's too): a faint dot still shows, the median's is 0.55.
    float dot_alpha(std::size_t i) const { return 0.15f + 0.8f * (i < weights.size() ? weights[i] : 0.5f); }
};
// A heard burst's plot; nullopt when it was lost.
std::optional<RxConstellation> rx_constellation(const arq::BurstHeard& b);
// Once read: the same plot with the failed codewords marked. nullopt: nothing to mark (all decoded, CPM, or
// nothing did: most likely another station's burst, not a failure).
std::optional<RxConstellation> rx_constellation(const arq::ModemRx& rx);
RxConstellation rx_constellation(const arq::BurstPreview& p);  // live
// Any symbol inside the plot's square? A broken channel estimate puts
// every one far outside (recordings/20261013-234857 burst 0: a 10.7 ms
// gap mid-burst, |eq| ~3e7), a NaN nowhere: then the live view stays.
bool plot_visible(const RxConstellation& c);

// The waterfall's spectrum: the newest SPECTRUM_N samples (8 kHz input),
// Hann-windowed, as SPECTRUM_N / 2 bins (0 .. FS/2) in dB, scaled by
// 1/SPECTRUM_N (SSTVAE's dsp::spectrum_db).
inline constexpr std::size_t SPECTRUM_N = 1024;
std::vector<double> spectrum_db(std::span<const double> block);

}  // namespace data2g::app
