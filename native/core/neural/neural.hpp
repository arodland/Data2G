// data2g/neural.py: the neural channel estimator (issue #543). A small convolutional net corrects the LMMSE's
// channel estimate of an HF scattered-pilot burst; the codes, the demapper and the gear shifter stay as they are.
// Single precision: h within about 1e-5 of Python's, relative (tests/test_native_neural.py).
#pragma once

#include <memory>
#include <span>
#include <string_view>
#include <utility>

#include "modem/modem.hpp"

namespace data2g::neural {

inline constexpr std::string_view SETTINGS[] = {"off", "lite", "full"};  // neural.SETTINGS
bool valid(std::string_view setting);

// Whether the nets cover this burst: whole, scattered pilots, an LDPC mode (neural.refine's conditions).
bool covers(const modem::Received& r);
// neural.estimate: the net's (h, mse), as est.h and est.mse. `audio`: what receive() was given. setting: lite or full.
std::pair<Mat<modem::cd>, Mat<double>> estimate(const modem::Received& r, std::span<const double> audio, std::string_view setting);
// neural.refine: r with the net's estimate, or nullptr: setting off, or a burst the nets don't cover.
std::shared_ptr<const modem::Received> refine(const modem::Received& r, std::span<const double> audio, std::string_view setting);

}  // namespace data2g::neural
