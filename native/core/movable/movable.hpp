// data2g/movable.py (FM): bursts whose data go on a band the receiver chose, behind an opening on w's carriers that every radio passes. The
// format, and the reasons, are there. find() and soft() are the receiver's two halves; modulate_coded() makes a burst whole and Stream a second of it
// at a time. Parity with Python: to a tolerance (tests/test_native_movable.py), as FFTs round differently and the demapper is in single precision.
// Reentrant: the shared state is const tables built once.
#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config/config.hpp"
#include "generated/movable.hpp"
#include "modem/modem.hpp"
#include "util/mat.hpp"
#include "waveform/tx_stream.hpp"

namespace data2g::movable {

inline constexpr std::string_view OPENING = "w";
inline constexpr std::array<int, 4> LOWS = {300, 450, 600, 900};  // Hz
inline constexpr std::array<int, 9> TOPS = {2000, 2400, 2750, 3150, 3700, 4300, 5000, 5650, 6400};
inline constexpr int N_BANDS = static_cast<int>(LOWS.size() * TOPS.size());
inline constexpr int N_RESERVED = 2;  // the second word's last codes: 1024 points, not sent yet (movable.RESERVED)
inline constexpr int CP = config::NCP;
inline constexpr double PILOTS_MIN = 0.45;

enum class Symbol { fast, slow };
inline constexpr int samples(Symbol s) { return s == Symbol::fast ? 320 : 640; }  // SYMBOLS: a symbol's, without its prefix
inline constexpr int every(Symbol s) { return s == Symbol::fast ? 6 : 24; }       // ... and from one pilot to the next
std::string_view name(Symbol s);
Symbol symbol(std::string_view name);  // throws std::invalid_argument

struct Layout {
    int low = 0, top = 0;
    Symbol symbol = Symbol::fast;
    const config::Submode* spec = nullptr;
    bool operator==(const Layout&) const = default;
    int first() const { return (low * samples(symbol) + config::FS - 1) / config::FS; }  // carriers, on its symbol's grid
    int nc() const { return top * samples(symbol) / config::FS - first() + 1; }
    std::string str() const;
};
Layout layout(int low, int top, Symbol s, std::string_view code);  // throws std::invalid_argument for one that is not
bool is_code(std::string_view mode);                                // of CODES
int band_index(int low, int top);                                  // in BANDS; throws
std::pair<int, int> band_at(int index);

int top_most(int cap);                                              // TOP_MOST
Layout plain(int cap, std::string_view code);

std::vector<bool> shape(const Layout& lay, int n_cw);  // true: a data symbol
std::int64_t data_samples(const Layout& lay, int n_cw);
int opening_samples();
double burst_seconds(const Layout& lay, int n_cw);
std::vector<int> groups(const Layout& lay, int n_cw);
std::vector<std::int32_t> deal(const Layout& lay, int n_cw);
std::vector<std::pair<int, int>> ready(const Layout& lay, int n_cw);  // per group (codewords, symbols)
std::vector<double> tilt(const Layout& lay, double db_oct);

// --- transmit -------------------------------------------------------------------------

// codeword i's coded bits
using Encode = std::function<std::vector<std::uint8_t>(int)>;
std::vector<double> modulate_coded(const Encode& encode, int n_cw, const Layout& lay, double tilt_db_oct = 0.0, double level_db = 0.0);

// The same times `gain`, clipped at full scale, then `tail` (at full scale already), a group of codewords at a time: each is encoded when it is
// asked for. Nothing in such a burst depends on what follows it.
class Stream : public waveform::BurstStream {
public:
    Stream(Encode encode, int n_cw, const Layout& lay, double tilt_db_oct, double level_db, double gain, std::vector<double> tail = {});
    std::size_t size() const override { return out_.size(); }
    std::size_t ready() const override { return ready_; }
    std::size_t produce(std::size_t want) override;
    std::span<const double> output() const override { return out_; }

private:
    void group();
    Encode encode_;
    int n_cw_;
    Layout lay_;
    double scale_, gain_;
    std::vector<bool> shape_;
    std::vector<int> groups_;
    std::vector<std::int32_t> deal_;
    std::vector<double> tilt_;
    std::vector<std::complex<double>> cells_;  // the data symbols', filled as groups come
    std::vector<double> out_;
    std::size_t at_ = 0, g_ = 0, row_ = 0, data_row_ = 0, ready_ = 0;  // the section's start in out_; groups, symbols and data symbols done
};

// --- receive --------------------------------------------------------------------------

struct Lock {
    std::optional<Layout> layout;  // nullopt: a later version's code (RESERVED)
    int n_cw = 0;
    std::int64_t start = 0, at = 0, end = 0;  // the preamble's first sample; the data section's; the burst's end
    double score = 0.0, cfo = 0.0;            // (cfo: FM's audio has none)
};
// The first such burst in x. Throws modem::SyncError: none. nullopt: there is one and its opening is still arriving.
std::optional<Lock> find(std::span<const double> x, std::span<const modem::BandStat> stats = {});

// (pilot symbols of the section that x holds, how alike the newest's neighbouring carriers are, 0..1)
std::pair<int, double> pilots_there(std::span<const double> x, const Lock& got);

struct Received : Lock {
    Mat<double> llr;  // (n_cw, coded_bits)
    int ready = 0;    // codewords read; the others' are 0
    std::vector<double> snr;           // each carrier's, over noise and distortion
    std::vector<double> symbol_noise;  // each symbol's over the burst's
    std::vector<std::complex<float>> cells;  // the data cells read, equalized, a codeword's after another's: for a front end to show
    double clock_ppm = 0.0;
};
// partial: x holds the burst only so far. Throws modem::SyncError: not all in, or no group yet.
Received soft(std::span<const double> x, const Lock& got, bool partial = false);

}  // namespace data2g::movable
