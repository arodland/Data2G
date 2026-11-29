// data2g/front.py: the universal front (#375, docs/universal-front.md). A short
// FSK pattern ahead of every HF burst that names its start, CFO and kind, so
// idle listening scores a few templates instead of every band's preamble and
// every CPM grid. Constants and patterns: generated/front.hpp.
//
// Here: detection (scan's two stages and refine), the floor header (CRC-8 and
// its exhaustive ML read, the codewords built on the fly instead of Python's
// 2^20-word book) and the primed floor score. The locks a hit leads to
// (floor_lock, light_lock, prime_any) need the front layouts in cpm.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "cpm/cpm.hpp"
#include "generated/front.hpp"

namespace data2g::front {

enum class Kind { ofdm, floor, mid };

struct Hit {
    Kind kind;
    int index;           // FAMILY index (ofdm), else 0
    std::int64_t start;  // the front's first sample
    double cfo, score, lam;
    // The OFDM sync band / LIGHT_GRIDS grid it names, empty if none.
    std::string_view band() const;
    std::string_view light() const;
};

const cpm::Grid& floor_grid();
// FAMILY index of an OFDM sync band's front (n4 opens with n10's).
int band_front(std::string_view sync_band);
int ofdm_samples();
int floor_head_samples();

// The second stage: the pattern's tone LLRs summed over its rows at a placement.
double lam(const cpm::Grid& g, std::span<const std::uint8_t> pat, std::span<const double> x, std::int64_t s0,
           double cfo);
// cpm.detect's fine stage for known tones `pat`: T / 32, R / 16.
std::pair<std::int64_t, double> refine(const cpm::Grid& g, std::span<const std::uint8_t> pat,
                                       std::span<const double> x, std::int64_t s0, double cfo);
// Every front starting in [lo, hi) (hi < 0: len(x)) over both stages, refined; per template the best
// within each front's length. x must hold each front whole.
std::vector<Hit> scan(std::span<const double> x, std::int64_t lo = 0, std::int64_t hi = -1);

struct FloorHeader {
    int mode = 0;    // FLOOR_MODES index, or MODE_CONNECT
    int n_data = 0;  // 0..15; the callee hash under MODE_CONNECT
    bool dup = false;
    int version = VERSION, reserved = 0;
    int value() const;  // the 12 info bits, MSB first
    static FloorHeader of(int v);
    bool operator==(const FloorHeader&) const = default;
};
// CRC-8 (CRC8_POLY, CRC8_INIT) of `n` bits of v, MSB first.
int crc8(int v, int n = HDR_K);
// The header's FLOOR_HDR_SYMS tones on the floor grid.
std::array<std::uint8_t, FLOOR_HDR_SYMS> floor_header_tones(const FloorHeader& h);
struct HeaderRead {
    std::optional<FloorHeader> header;  // nullopt: the ML word fails its CRC
    double margin;                      // the ML word's score over the runner-up's
};
// (FLOOR_HDR_SYMS, 16) tone log-likelihoods (cpm::tone_metric; two copies' summed) -> exhaustive ML.
HeaderRead read_floor_header(const Mat<double>& metric);
// spec: a FLOOR_MODES name (or connect_hash's CONNECT_GRIDS grid's spec).
FloorHeader floor_header_for(const cpm::Spec& spec, int n_data, bool dup, std::optional<int> connect_hash = {});
// FLOOR then the header (the head); FLOOR_MID then the header (a dup burst's second copy).
std::vector<std::uint8_t> floor_head_symbols(const FloorHeader& h);
std::vector<std::uint8_t> floor_copy_symbols(const FloorHeader& h);

// The best primed score for a floor head starting in [lo, hi] near `cfo` and its FLOOR hit;
// (-inf, nullopt) if no candidate's header passes its CRC.
std::pair<double, std::optional<Hit>> prime_score(std::span<const double> x, std::int64_t lo, std::int64_t hi,
                                                  double cfo);

}  // namespace data2g::front
