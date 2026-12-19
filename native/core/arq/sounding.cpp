#include "arq/sounding.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "arq/modes.hpp"
#include "arq/phy.hpp"
#include "config/config.hpp"
#include "cwid/cwid.hpp"
#include "tables/cpm.hpp"
#include "tables/predictor.hpp"

namespace data2g::arq::sounding {

namespace {

constexpr std::array<std::string_view, 5> NARROW = {"n4", "n10", "c8r50", "c16r25", "c8w50"};
constexpr std::array<std::string_view, 3> WIDE = {"w", "w48", "c32r62"};
constexpr std::size_t GAP = static_cast<std::size_t>(GAP_S * config::FS), LEAD = static_cast<std::size_t>(PTT_S * config::FS);

// numpy's SeedSequence and PCG64 (XSL-RR 128/64): the payloads must be the script's. 128-bit arithmetic by
// halves: MSVC has no __int128.
struct U128 {
    std::uint64_t hi = 0, lo = 0;
};
U128 add(U128 a, U128 b) {
    const std::uint64_t lo = a.lo + b.lo;
    return {a.hi + b.hi + (lo < a.lo), lo};
}
U128 mul(U128 a, U128 b) {  // mod 2^128
    const std::uint64_t a0 = a.lo & 0xFFFFFFFFu, a1 = a.lo >> 32, b0 = b.lo & 0xFFFFFFFFu, b1 = b.lo >> 32;
    const std::uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0;
    const std::uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    const std::uint64_t carry = a1 * b1 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return {carry + a.hi * b.lo + a.lo * b.hi, a.lo * b.lo};
}

class Pcg64 {
public:
    explicit Pcg64(const std::array<std::uint32_t, 3>& entropy) {
        std::array<std::uint32_t, 4> pool{};
        std::uint32_t h = 0x43b0d7e5u;
        const auto hashmix = [&h](std::uint32_t v) {
            v ^= h;
            h *= 0x931e8875u;
            v *= h;
            return v ^ (v >> 16);
        };
        for (std::size_t i = 0; i < pool.size(); ++i) pool[i] = hashmix(i < entropy.size() ? entropy[i] : 0u);
        for (std::size_t src = 0; src < pool.size(); ++src)
            for (std::size_t dst = 0; dst < pool.size(); ++dst)
                if (src != dst) {
                    const std::uint32_t r = 0xca01f9ddu * pool[dst] - 0x4973f715u * hashmix(pool[src]);
                    pool[dst] = r ^ (r >> 16);
                }
        std::array<std::uint64_t, 4> s{};  // generate_state(4, uint64)
        h = 0x8b51f9ddu;
        for (std::size_t i = 0; i < 8; ++i) {
            std::uint32_t v = pool[i % 4] ^ h;
            h *= 0x58f38dedu;
            v *= h;
            v ^= v >> 16;
            s[i / 2] |= static_cast<std::uint64_t>(v) << (i % 2 ? 32 : 0);
        }
        inc_ = {s[2] << 1 | s[3] >> 63, s[3] << 1 | 1};
        step();
        state_ = add(state_, {s[0], s[1]});
        step();
    }
    std::uint64_t next() {
        step();
        const std::uint64_t x = state_.hi ^ state_.lo;
        const int r = static_cast<int>(state_.hi >> 58);
        return x >> r | x << (-r & 63);
    }

private:
    void step() { state_ = add(mul(state_, {2549297995355413924u, 4865540595714422341u}), inc_); }
    U128 state_, inc_;
};

double awgn_threshold(std::string_view name) {
    for (const auto& t : tables::MODE_THRESHOLDS)
        if (t.name == name) return t.db[0];
    return NAN;  // no row: not a mode the ARQ may name
}

// One round: each band's modes floor first (the CPM grids are one family), the families interleaved by their
// modes' fractional position.
std::vector<const Mode*> order(std::string_view set) {
    static constexpr std::array<std::string_view, 5> FAMILIES = {"n10", "w", "cpm", "w48", "n4"};
    const auto on = bands(set);
    std::vector<std::tuple<double, std::size_t, const Mode*>> key;
    for (std::size_t f = 0; f < FAMILIES.size(); ++f) {
        std::vector<std::pair<double, const Mode*>> v;
        for (const Mode& m : modes())
            if (const double thr = awgn_threshold(m.name); (m.is_cpm() ? "cpm" : m.band) == FAMILIES[f] && !std::isnan(thr) &&
                                                           std::find(on.begin(), on.end(), m.band) != on.end())
                v.emplace_back(thr, &m);
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (std::size_t i = 0; i < v.size(); ++i)
            key.emplace_back((static_cast<double>(i) + 0.5) / static_cast<double>(v.size()), f, v[i].second);
    }
    std::stable_sort(key.begin(), key.end(), [](const auto& a, const auto& b) {
        return std::tie(std::get<0>(a), std::get<1>(a)) < std::tie(std::get<0>(b), std::get<1>(b));
    });
    std::vector<const Mode*> out;
    for (const auto& k : key) out.push_back(std::get<2>(k));
    return out;
}

int n_codewords(const Mode& m) {
    if (m.is_cpm()) return 2;  // its control and one data codeword
    const double cw_s = static_cast<double>(m.ofdm->frames_per_cw * config::SYMS_PER_FRAME * config::NSYM) / config::FS;
    return std::min(config::max_codewords(m.ofdm->sync_band), std::max(1, static_cast<int>(std::nearbyint(DATA_S / cw_s))));
}

int cap_of(const Mode& m) {  // the narrowest cap the mode fits (its TX filter, for CPM)
    if (m.is_cpm()) return m.band == "c32r62" ? 2 : 0;
    for (int c = 0; c < 2; ++c)
        if (width_hz(m) <= cap_hz(c)) return c;
    return 2;
}

// tx_audio's length. cpm::burst_seconds allows for the keying ramps at each end, which lie inside the audio.
std::size_t burst_samples(const Mode& m) {
    const double s = burst_seconds(m, n_codewords(m)) - (m.is_cpm() ? 2 * tables::CPM.ramp_s : 0.0);
    return static_cast<std::size_t>(std::llround(s * config::FS));
}

}  // namespace

std::vector<std::string_view> bands(std::string_view set) {
    std::vector<std::string_view> out;
    if (set == "narrow" || set == "all") out.insert(out.end(), NARROW.begin(), NARROW.end());
    if (set == "wide" || set == "all") out.insert(out.end(), WIDE.begin(), WIDE.end());
    if (out.empty()) throw std::invalid_argument("no sounding \"" + std::string(set) + "\"");
    return out;
}

Bytes random_bytes(std::uint32_t seed, std::uint32_t n, std::uint32_t slot, std::size_t count) {
    Pcg64 g({seed, n, slot});
    Bytes out(count);
    std::uint64_t w = 0;
    for (std::size_t i = 0; i < count; ++i, w >>= 8) {
        if (i % 8 == 0) w = g.next();
        out[i] = static_cast<std::uint8_t>(w);
    }
    return out;
}

std::vector<TxBurst> bursts(std::string_view set) {
    std::vector<TxBurst> out;
    const auto round = order(set);
    for (int r = 0; r < ROUNDS; ++r)
        for (const Mode* m : round) {
            const auto n = static_cast<std::uint32_t>(out.size());
            TxBurst b;
            b.submode = m->name;
            b.burst_seq = n;
            b.cap = cap_of(*m);
            for (int i = 0; i < n_codewords(*m); ++i) {
                const bool ctl = m->is_cpm() && i == 0;
                const auto bytes = static_cast<std::size_t>(ctl ? ctl_payload_bytes(*m) : payload_bytes(*m));
                Bytes p = {MAGIC, static_cast<std::uint8_t>(n >> 8), static_cast<std::uint8_t>(n), static_cast<std::uint8_t>(i)};
                const Bytes rest = random_bytes(0, n, static_cast<std::uint32_t>(i), bytes > p.size() ? bytes - p.size() : 0);
                p.insert(p.end(), rest.begin(), rest.end());
                p.resize(bytes);
                b.slots.push_back({ctl ? ctl_mask(0, 0, KEY) : data_mask(0, i, KEY), 0, std::move(p)});
            }
            out.push_back(std::move(b));
        }
    return out;
}

std::size_t samples(const std::string& call, std::string_view set) {
    std::size_t n = 0;
    for (const Mode* m : order(set)) n += LEAD + burst_samples(*m) + GAP;
    const std::string id = cwid::id_text(call);
    return cwid::audio(id).size() + GAP + static_cast<std::size_t>(ROUNDS) * n + cwid::audio(id + " SK").size();
}

std::shared_ptr<TxBuffer> audio(const std::string& call, std::string_view set, std::size_t lead) {
    const std::string id = cwid::id_text(call);
    std::vector<double> head(lead, 0.0);
    const auto first = cwid::audio(id);
    head.insert(head.end(), first.begin(), first.end());
    head.resize(head.size() + GAP, 0.0);
    const std::size_t start = head.size();
    return std::make_shared<TxBuffer>(std::move(head), lead + samples(call, set),
                                      [start, id, seq = bursts(set)](TxBuffer& buf) {
        const auto out = buf.fill();
        std::size_t at = start;
        const auto put = [&](const std::vector<double>& x) {
            if (x.size() > out.size() - at) throw std::logic_error("sounding: longer than samples()");
            std::copy(x.begin(), x.end(), out.begin() + static_cast<std::ptrdiff_t>(at));
            at += x.size();
        };
        for (const TxBurst& b : seq) {
            if (buf.cancelled()) return;
            at += LEAD;
            put(full_scale(tx_audio(b)));  // at its own peak, as the script's
            at += GAP;
            buf.publish(at);
        }
        put(cwid::audio(id + " SK"));
    });
}

}  // namespace data2g::arq::sounding
