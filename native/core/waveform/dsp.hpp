// data2g/waveform/dsp.py: heterodyne, frequency correction, the TX clipper.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "generated/config.hpp"

namespace data2g::waveform {

using cdouble = std::complex<double>;

// Real passband -> complex baseband, a pure heterodyne by FCENTER (16
// exact phasors). `n0`: x[0]'s index in a stream, so chunks share a phase.
std::vector<cdouble> to_baseband(std::span<const double> x, std::int64_t n0 = 0);

// z * exp(-2j pi f n / FS), the phase reduced to [0, 1) turn first.
std::vector<cdouble> freq_correct(std::span<const cdouble> z, double f_hz);

// modem.ace_projector's hook: the data cells back into their regions.
using Projector = std::function<std::vector<double>(std::span<const double>)>;

// The TX side's analytic signal (dsp.analytic): scipy's whole-signal hilbert below
// config::ANALYTIC_MIN samples, else overlap-save blocks of ANALYTIC_SEG on a grid from
// sample 0, each keeping its middle ANALYTIC_SEG - 2 * ANALYTIC_MARGIN.
std::vector<std::complex<double>> analytic(std::span<const double> x);

// Its envelope's peak, max |analytic(x)| (a burst's PEP level: arq::full_scale, front).
double envelope_peak(std::span<const double> x);

// Envelope clip-and-filter for PEP control (dsp.tx_condition): one pass
// per `overshoot` factor, each a clip of the analytic signal's magnitude
// (scale ** k) and the firwin(TX_FILTER_TAPS, bandpass) filter; with `project`, it
// runs after each of those passes, then the `closing` passes. Power, and
// the final unit-RMS level, over x[active_lo, active_hi) only; with
// `by_input`, scaled by the input's RMS instead, the clip threshold then at
// clip_level(clip_headroom_db) whatever the burst (HF, streaming TX #412).
std::vector<double> tx_condition(std::span<const double> x, double clip_headroom_db,
                                 std::span<const double> overshoot = config::CLIP_OVERSHOOT,
                                 std::size_t active_lo = 0,
                                 std::size_t active_hi = std::numeric_limits<std::size_t>::max(),
                                 std::pair<double, double> bandpass = {config::TX_BANDPASS[0], config::TX_BANDPASS[1]},
                                 const Projector& project = {}, std::span<const double> closing = {},
                                 bool by_input = false);

// dsp.clip_level: tx_condition(by_input)'s clip threshold, an envelope level in its output's units.
double clip_level(double clip_headroom_db);

// config.tx_regrowth_db: the mode's TX envelope regrowth past its clip threshold at this bandwidth
// cap (codes_data/tx_regrowth.json); nullopt for a mode not measured. tx_regrowth_db_of: required.
std::optional<double> tx_regrowth_db(std::string_view mode, int cap = 0);
double tx_regrowth_db_of(std::string_view mode, int cap = 0);
// config.tx_front_db: a front's envelope peak over its burst's clip threshold, the median regrowth
// (a typical burst's peak); throws for a mode not measured.
double tx_front_db(std::string_view mode, int cap = 0);

// Envelope (PEP) peak-to-average power ratio, dB.
double papr_db(std::span<const double> x);

}  // namespace data2g::waveform
