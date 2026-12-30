// data2g/singlecarrier.py: the single-carrier modes (#555, #609): the transmitter, the lock and the turbo decoder's
// passes. A prototype: receiver:: takes these bursts only where Accept::single_s asks, and the ARQ knows the modes
// (arq::Mode::single) only where enabled().
//
// Turbo is what modem's demodulator is to an OFDM burst: first() looks at the symbols as they arrive, soft() gives
// arq::ModemRx the codewords' LLRs, again() makes another pass from what the decoder made of them. Stream runs first()
// for receiver::Receiver, on whatever thread its StreamFeeds are run. Samples are
// complex floats at two a symbol; solves and sums are in double. Parity with Python: to a tolerance
// (tests/test_native_singlecarrier.py), as FFTs and floats round differently.
//
// Threads: a Turbo is used by one thread at a time and spreads its blocks over util/pool, results the same for any
// pool size.
#pragma once

#include <atomic>
#include <complex>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "front/front.hpp"
#include "tables/singlecarrier.hpp"
#include "util/mat.hpp"

namespace data2g::singlecarrier {

using cf = std::complex<float>;
using Band = tables::ScBand;
using Mode = tables::ScMode;

inline constexpr int OS = 2;              // receiver samples a symbol
inline constexpr int NU = 32, ND = 224;   // known word, data block: symbols
inline constexpr int FRAME = NU + ND;
inline constexpr int HDR = 96, HDR_BITS = 13, COUNT_BITS = 6, MODE_BITS = 5;
inline constexpr int COPY_AT = 8, SPAN = 24;
inline constexpr int MAX_CODEWORDS = 1 << COUNT_BITS;
inline constexpr int TURBO = 10;          // passes at most
inline constexpr double LLR_SURE = 30.0;  // a decoded codeword's LLRs, again()'s
inline constexpr double HDR_MIN = 0.12, HDR_SURE = 0.3;

bool default_on();  // singlecarrier.py DEFAULT_ON: HF, and DATA2G_SINGLE_CARRIER=1 (studies; read once)
const Mode* mode(std::string_view name);  // nullptr if none
const Band& band(const Mode& m);
const Band* band_of_front(int family_index);  // nullptr: not a single-carrier front
inline constexpr int S24_FRONT = 5;           // the 2400 Hz modes' (singlecarrier.BANDS["s24"].front)
double rate(const Band& b);                   // symbols/s
std::int64_t samples(const Band& b, double symbols);  // at FS

int n_data(const Mode& m, int n_cw);  // data symbols
struct Layout {
    std::vector<std::uint8_t> is_data;     // (n_sym,)
    std::vector<int> starts, lens, heads;  // the data blocks; the header's copies
};
Layout layout(int n_data);
bool frontless(const Mode& m);  // singlecarrier.py FRONTLESS: it goes without its front toward a CAP_NOFRONT peer in session
double burst_seconds(const Mode& m, int n_cw, bool with_front = true);
int header_value(const Mode& m, int n_cw);
std::vector<cf> known_symbols(const Mode& m, int n_cw);  // words and headers, 0 where data go

// (n_cw, coded_bits) -> the burst's audio, front (if with_front) and head included: its envelope reaches full_level.
std::vector<double> modulate_coded(const Mat<std::uint8_t>& coded, const Mode& m, bool with_front = true);
double full_level(const Mode& m);  // the envelope level that goes out at full scale

struct Header {
    const Mode* mode;
    int n_cw;
    std::int64_t at;  // the first symbol's sample
    double score;
};
// The header of a burst whose first symbol is near sample `at` of y.
std::optional<Header> read_header(std::span<const double> y, std::int64_t at, double cfo, const Band& b);

// A burst that is arriving, as receiver::Pending holds it (singlecarrier.lock's dict).
struct Lock {
    const Mode* mode;
    int n_cw;
    std::int64_t start, end;  // the front's first sample (its audio's, without); after the last symbol
    std::int64_t at;          // the first symbol's
    double cfo, score;
    bool with_front = true;
};
// The audio read_header takes for a burst behind `hit` (a band_of_front's): to its first header, or (copies 2) the second.
std::int64_t header_end(const front::Hit& hit, int copies);
// The burst behind `hit` in y; nullopt: no header there, or more than max_s of it.
std::optional<Lock> lock(std::span<const double> y, const front::Hit& hit, double max_s);
// The burst that starts in y[lo, hi) without its front, found by its opening words, its CFO within 8 Hz of `cfo`; it takes
// words_end of audio past a start (singlecarrier.py find_words).
std::optional<Lock> find_words(std::span<const double> y, std::int64_t lo, std::int64_t hi, double cfo, const Band& b, double max_s);
std::int64_t words_end(const Band& b);

// What a burst's first look says of the channel (singlecarrier.measure).
struct Reading {
    double snr_est;            // dB in SNR_REF_BW_HZ, average power of the burst's body
    double spread_hz, delay_ms;
    std::vector<double> snr;   // linear, over the times and frequencies the channel is read at: over noise and estimation error
};

class Rx;  // one section of a burst (singlecarrier.Rx)
// What Rx.after and the next chunk take from a chunk's receiver.
struct Seen {
    int lag0;                  // its delays: consecutive receiver samples from here
    std::vector<double> gam;   // ... and their powers
    double scale, n0, spread, cfo;
    double psd;               // the signal's over the noise's
    std::vector<double> snr;  // Reading's, of the chunk
};

class Turbo {
public:
    Turbo(const Mode& m, int n_cw, double cfo);
    ~Turbo();
    // A copy goes on from the same symbols but sets its own sections up again.
    Turbo(const Turbo&);
    Turbo& operator=(const Turbo&);
    Turbo(Turbo&&) noexcept;
    Turbo& operator=(Turbo&&) noexcept;

    // The first look at every chunk not looked at that audio y holds, the burst's first symbol at its sample `at`.
    // over: there is no more to come.
    void first(std::span<const double> y, std::int64_t at, bool over = true);
    // Another pass. post: (n_cw, coded_bits) the decoder's posterior LLRs from soft() (0: not tried), or where ok a
    // decoded codeword's bits as LLR_SURE.
    void again(std::span<const double> y, std::int64_t at, const Mat<double>& post, std::span<const std::uint8_t> ok);
    Mat<double> soft() const;  // (n_cw, coded_bits) LLRs, mapping order

    const Mode& mode() const { return *mode_; }
    int n_cw() const { return n_cw_; }
    int looked() const { return looked_; }
    int blocks() const { return static_cast<int>(lay_.starts.size()); }
    double dark_s() const { return dark_s_; }  // the latest first looks in which the known words are not there
    double cfo() const { return cfo_; }
    double spread_hz() const { return seen_.empty() ? 0.0 : seen_.back().spread; }
    Reading measure() const;  // needs a first look
    double n0() const { return seen_.empty() ? 0.0 : seen_.back().n0; }
    std::span<const cf> x() const { return x_; }  // a data symbol each, in time order: symbol j is codeword j % n_cw's
    std::size_t x_looked() const;                 // how many of them looked() covers
    std::span<const float> var() const { return var_; }

private:
    struct Part {
        std::unique_ptr<Rx> rx;
        int live0, live1;  // the blocks of rx to look at
    };
    void look(std::span<Part> parts, const std::vector<float>& L);

    const Mode* mode_;
    int n_cw_;
    double cfo_;
    Layout lay_;
    std::vector<int> ends_;          // of the blocks, with the word after (and the header's copy)
    std::vector<cf> a_;              // symbols: mean, variance
    std::vector<float> v_;
    std::vector<float> ext_;         // (n_data * bits) LLRs from the channel
    std::vector<cf> x_;              // (n_data) the estimates they are from
    std::vector<float> var_;
    int looked_ = 0;
    double dark_s_ = 0.0;
    std::vector<Seen> seen_;                 // the chunks'
    std::vector<Part> parts_;                // again's sections
};

// A burst received, every symbol looked at once: singlecarrier.receive's dict, or a receiver::Receiver's.
struct Received {
    const Mode* mode;
    int n_cw;
    double cfo, score;            // the lock's
    std::int64_t preamble_start;  // the front's first sample in audio
    std::int64_t at;              // the first symbol's
    std::vector<double> audio;
    Turbo turbo;  // after first(); whoever decodes makes the later passes on a copy (arq::ModemRx)
};
// The burst behind `hit` in y, which holds all of it; nullopt: none there.
std::optional<Received> receive(std::span<const double> y, const front::Hit& hit);

// A burst's first look while it arrives (receiver.Receiver._partial). feed() and finish() from one thread at a time;
// dark_s() from any.
class Stream {
public:
    Stream(const Lock& l, std::vector<double> audio);  // l's positions in audio, which starts before the burst
    void feed(std::span<const double> x);              // the audio since
    Received finish(std::size_t n);  // the burst is in audio[:n]
    double dark_s() const { return dark_s_.load(std::memory_order_relaxed); }  // Turbo::dark_s, as of the latest feed
    std::vector<cf> symbols(std::size_t from) const;  // Turbo::x from there on, as of the latest feed; from any thread

private:
    Received r_;
    std::atomic<double> dark_s_{0.0};
    mutable std::mutex seen_mu_;
    std::vector<cf> seen_;  // symbols()'s
};

}  // namespace data2g::singlecarrier
