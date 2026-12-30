// The neural channel estimator's weights, compiled in: generated/neural.cpp.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace data2g::tables {

struct NeuralTensor {
    std::string_view name;     // codes_data/neural_*.npz's
    std::array<int, 4> shape;  // (rows, carriers, in, out), numpy's order; a bias is (1, 1, 1, out)
    std::size_t at;            // its first weight
};
struct NeuralNet {
    std::span<const NeuralTensor> tensors;
    std::span<const std::uint64_t> halves;  // IEEE half floats, four to a word, the first in the low bits
};
extern const NeuralNet NEURAL_LITE, NEURAL_FULL;

}  // namespace data2g::tables
