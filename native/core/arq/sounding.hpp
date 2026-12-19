// scripts/sounding.py's sequence (docs/sounding.md), built to be sent live: a CW ID, then every mode of the
// chosen bands, rounds over, each burst numbered and masked with KEY so that listening stations ignore it, then
// the ID again with SK. Sample for sample what the script's `make` writes at 8 kHz with its defaults (seed 0,
// 2 rounds) and --bands, so its `decode` reads a recording. HF only for now: bands() has no FM set.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "arq/burst.hpp"
#include "arq/tx_buffer.hpp"

namespace data2g::arq::sounding {

inline constexpr int KEY = 0x50DA;            // SOUND_KEY: every slot's CRC mask key
inline constexpr std::uint8_t MAGIC = 0xD2;   // a payload's first byte; then the burst number (2) and the slot
inline constexpr double GAP_S = 1.0, PTT_S = 0.1;  // silence after and ahead of each burst
inline constexpr double DATA_S = 2.0;         // about what an OFDM burst carries
inline constexpr int ROUNDS = 2;              // the script's --reps
inline const std::string NAME = "sounding";   // Engine::Tx's submode while one is on air

// The bands a front end offers by name: "narrow", "wide", "all". Throws std::invalid_argument for another.
std::vector<std::string_view> bands(std::string_view set);
// The whole sequence's bursts, in order (order(), n_codewords(), tx_burst()).
std::vector<TxBurst> bursts(std::string_view set);
// bytes(np.random.default_rng([seed, n, slot]).integers(0, 256, count, dtype=uint8)): a payload past its head.
Bytes random_bytes(std::uint32_t seed, std::uint32_t n, std::uint32_t slot, std::size_t count);

// The sequence's length, known without building it.
std::size_t samples(const std::string& call, std::string_view set);
// `lead` samples of silence (the PTT delay), then the sequence, peak 1.0: the ID ready, the bursts built by the
// buffer's thread as it plays.
std::shared_ptr<TxBuffer> audio(const std::string& call, std::string_view set, std::size_t lead = 0);

}  // namespace data2g::arq::sounding
