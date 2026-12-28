// data2g/singlecarrier.py: the single-carrier modes (#555, #609): the transmitter, the header's read and the turbo
// decoder's passes. A prototype that no station uses: only the tests' binding calls it so far. Still Python's alone: a
// codec for its modes (codes::Spec), and their place in receiver:: and arq::ModemRx.
//
// Turbo is what modem's demodulator is to an OFDM burst: first() looks at the symbols as they arrive, soft() gives
// arq::ModemRx the codewords' LLRs, again() makes another pass from what the decoder made of them. Samples are
// complex floats at two a symbol; solves and sums are in double. Parity with Python: to a tolerance
// (tests/test_native_singlecarrier.py), as FFTs and floats round differently.
//
// Threads: a Turbo is used by one thread at a time and spreads its blocks over util/pool, results the same for any
// pool size.
#pragma once

#include <complex>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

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

const Mode* mode(std::string_view name);  // nullptr if none
const Band& band(const Mode& m);
const Band* band_of_front(int family_index);  // nullptr: not a single-carrier front
double rate(const Band& b);                   // symbols/s
std::int64_t samples(const Band& b, double symbols);  // at FS

int n_data(const Mode& m, int n_cw);  // data symbols
struct Layout {
    std::vector<std::uint8_t> is_data;     // (n_sym,)
    std::vector<int> starts, lens, heads;  // the data blocks; the header's copies
};
Layout layout(int n_data);
double burst_seconds(const Mode& m, int n_cw);
int header_value(const Mode& m, int n_cw);
std::vector<cf> known_symbols(const Mode& m, int n_cw);  // words and headers, 0 where data go

// (n_cw, coded_bits) -> the burst's audio, front and head included: its envelope reaches full_level.
std::vector<double> modulate_coded(const Mat<std::uint8_t>& coded, const Mode& m);
double full_level(const Mode& m);  // the envelope level that goes out at full scale

struct Header {
    const Mode* mode;
    int n_cw;
    std::int64_t at;  // the first symbol's sample
    double score;
};
// The header of a burst whose first symbol is near sample `at` of y.
std::optional<Header> read_header(std::span<const double> y, std::int64_t at, double cfo, const Band& b);

class Rx;  // one section of a burst (singlecarrier.Rx)
// What Rx.after and the next chunk take from a chunk's receiver.
struct Seen {
    int lag0;                  // its delays: consecutive receiver samples from here
    std::vector<double> gam;   // ... and their powers
    double scale, n0, spread, cfo;
};

class Turbo {
public:
    Turbo(const Mode& m, int n_cw, double cfo);
    ~Turbo();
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
    double n0() const { return seen_.empty() ? 0.0 : seen_.back().n0; }
    std::span<const cf> x() const { return x_; }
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

}  // namespace data2g::singlecarrier
