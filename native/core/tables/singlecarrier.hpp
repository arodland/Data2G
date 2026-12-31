// The single-carrier modes' bands, modes and known symbols (data2g/singlecarrier.py), compiled in:
// generated/singlecarrier.cpp. Other areas read them through singlecarrier::.
#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace data2g::tables {

struct ScBand {
    std::string_view name;
    int front;                // its front::FAMILY pattern
    double rolloff, fc;       // Hz
    int up, down;             // samples a symbol at FS: up / down
    int rs_up, rs_down;       // FS -> 2 samples a symbol
    // singlecarrier.py Band's, where they are explained
    int nu, nd, copy_at, span, clip_taps, seg, early, late, look0, look1, pad, chunk, guard, around;
    double margin;            // Hz
    bool skirts, pair_whole;
    int pair_near0, pair_near1, pair_tries;
    double pair_min, pair_hdr, pair_like, pair_wide;
    std::span<const double> word;               // the known word's phases, turns
    std::span<const double> hdr_cfo, pair_cfo;  // Hz
};

struct ScMode {
    std::string_view name, constellation, code;
    int band, index;  // SC_BANDS row; in the header
    int k, coded_bits, bits_per_cu, copies;
    double headroom, regrowth;    // dB
    double clip_gain, clip_var;   // singlecarrier.clipper
    std::span<const std::uint16_t> perm;  // interleaver
};

extern const std::span<const ScBand> SC_BANDS;
extern const std::span<const ScMode> SC_MODES;
// Which bits of a header's value each of its symbols' I and Q are the parity of (singlecarrier._header_columns).
extern const std::span<const std::uint16_t> SC_HDR_I, SC_HDR_Q;

}  // namespace data2g::tables
