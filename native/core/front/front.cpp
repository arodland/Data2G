#include "front/front.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <tuple>

#include "dsp/dsp.hpp"

namespace data2g::front {

namespace {

constexpr int FRONT_LEN = static_cast<int>(FLOOR.size());
constexpr int K = HDR_K + HDR_CRC;

struct Template {
    Kind kind;
    int index;
    const cpm::Grid* g;
    std::span<const std::uint8_t> pat;
    double thr;
};

std::vector<Template> templates() {
    std::vector<Template> t;
    for (std::size_t i = 0; i < FAMILY.size(); ++i)
        t.push_back({Kind::ofdm, static_cast<int>(i), &OFDM_GRID, FAMILY[i], THRESHOLD_OFDM});
    t.push_back({Kind::floor, 0, &floor_grid(), FLOOR, THRESHOLD_FLOOR});
    t.push_back({Kind::mid, 0, &floor_grid(), FLOOR_MID, THRESHOLD_MID});
    return t;
}

// np.sum over a fancy-indexed row: numpy's pairwise order (dsp::pairwise_sum)
double picked_sum(const Mat<double>& M, std::span<const std::uint8_t> pat, std::size_t row0 = 0) {
    std::vector<double> v(pat.size());
    for (std::size_t r = 0; r < pat.size(); ++r) v[r] = M[row0 + r][pat[r]];
    return dsp::pairwise_sum(v);
}

int gray(int v) { return v ^ (v >> 1); }

}  // namespace

std::string_view Hit::band() const {
    return kind == Kind::ofdm && index < static_cast<int>(FAMILY_BAND.size()) ? FAMILY_BAND[index]
                                                                               : std::string_view{};
}

std::string_view Hit::light() const {
    const int i = index - static_cast<int>(FAMILY_BAND.size());
    return kind == Kind::ofdm && i >= 0 && i < static_cast<int>(LIGHT_GRIDS.size()) ? LIGHT_GRIDS[i]
                                                                                     : std::string_view{};
}

const cpm::Grid& floor_grid() {
    static const cpm::Grid& g = *cpm::grid("c16r25");
    return g;
}

int band_front(std::string_view sync_band) {
    const std::string_view b = sync_band == "n4" ? "n10" : sync_band;
    for (std::size_t i = 0; i < FAMILY_BAND.size(); ++i)
        if (FAMILY_BAND[i] == b) return static_cast<int>(i);
    throw std::invalid_argument("no front for sync band");
}

int ofdm_samples() { return static_cast<int>(FAMILY[0].size()) * OFDM_GRID.T; }
int floor_head_samples() { return (FRONT_LEN + FLOOR_HDR_SYMS) * floor_grid().T; }

double lam(const cpm::Grid& g, std::span<const std::uint8_t> pat, std::span<const double> x, std::int64_t s0,
           double cfo) {
    const Mat<double> E = cpm::energies(g, x, s0, static_cast<int>(pat.size()), cfo);
    return picked_sum(cpm::tone_llr(g, E), pat);
}

std::pair<std::int64_t, double> refine(const cpm::Grid& g, std::span<const std::uint8_t> pat,
                                       std::span<const double> x, std::int64_t s0, double cfo) {
    const int T = g.T, n = static_cast<int>(pat.size());
    std::tuple<double, std::int64_t, double> best{-std::numeric_limits<double>::infinity(), 0, 0.0};
    for (int dt = -T / 8; dt <= T / 8; dt += std::max(1, T / 32))
        for (int i = 0; i < 5; ++i) {
            const double f = cfo + (-0.125 + i * 0.0625) * g.rate;
            const Mat<double> E = cpm::energies(g, x, s0 + dt, n, f);
            const double sc = picked_sum(E, pat) / (dsp::pairwise_sum(E.data) + 1e-30);
            best = std::max(best, std::tuple{sc, s0 + dt, f});  // Python's max over (score, s, f)
        }
    return {std::get<1>(best), std::get<2>(best)};
}

std::vector<Hit> scan(std::span<const double> x, std::int64_t lo, std::int64_t hi) {
    const std::int64_t len = static_cast<std::int64_t>(x.size());
    if (hi < 0) hi = len;
    std::vector<Hit> out;
    const auto tpl = templates();
    for (const cpm::Grid* g : {&OFDM_GRID, &floor_grid()}) {
        const int extra = static_cast<int>(std::ceil(REACH_HZ / g->rate)), T = g->T;
        const std::size_t nb = static_cast<std::size_t>(g->m + 2 * extra);
        const std::int64_t a = std::max<std::int64_t>(0, lo - T);
        const std::int64_t b = std::min(len, hi + (FRONT_LEN + 1) * static_cast<std::int64_t>(T));
        const auto seg = x.subspan(static_cast<std::size_t>(a), static_cast<std::size_t>(std::max<std::int64_t>(0, b - a)));
        std::vector<std::pair<int, Mat<double>>> rows;  // per timing phase: its offset in seg, coarse_rows
        for (int ph = 0; ph < 4; ++ph) {
            const std::size_t off = static_cast<std::size_t>(ph * T / 4);
            rows.emplace_back(static_cast<int>(off), off < seg.size() ? cpm::coarse_rows(*g, seg.subspan(off), extra)
                                                                      : Mat<double>(0, 4 * nb));
        }
        for (const auto& t : tpl) {
            if (t.g != g) continue;
            const int n = static_cast<int>(t.pat.size());
            std::vector<std::tuple<double, std::int64_t, double>> cands;
            for (const auto& [off, E4] : rows) {
                const int J = static_cast<int>(E4.rows) - n + 1;
                for (int q = 0; q < 4; ++q)
                    for (int j = 0; j < J; ++j) {
                        double best = -std::numeric_limits<double>::infinity();
                        int dk = 0;
                        for (int d = 0; d <= 2 * extra; ++d) {
                            double s = 0.0;  // numpy's axis-0 sum: row by row
                            for (int r = 0; r < n; ++r) s += E4[j + r][q * nb + t.pat[r] + d];
                            s /= n;
                            if (s > best) best = s, dk = d;
                        }
                        if (!(best > t.thr)) continue;
                        const std::int64_t s0 = a + off + static_cast<std::int64_t>(j) * T;
                        if (lo <= s0 && s0 < hi) cands.emplace_back(best, s0, (dk - extra + q / 4.0) * g->rate);
                    }
            }
            std::sort(cands.begin(), cands.end(), std::greater<>());
            std::vector<std::int64_t> taken;
            for (const auto& [score, s0, f] : cands) {  // the best per front length, then the second stage
                if (std::any_of(taken.begin(), taken.end(),
                                [&](std::int64_t u) { return std::llabs(s0 - u) < static_cast<std::int64_t>(n) * T; }))
                    continue;
                taken.push_back(s0);
                const double v = lam(*g, t.pat, x, s0, f);
                if (v > LAMBDA_THR * n / 16) {
                    const auto [s, fr] = refine(*g, t.pat, x, s0, f);
                    out.push_back({t.kind, t.index, s, fr, score, v});
                }
            }
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const Hit& p, const Hit& q) { return p.start < q.start; });
    return out;
}

// --- the floor header ---

int FloorHeader::value() const { return (version << 10) | (mode << 6) | (n_data << 2) | (int(dup) << 1) | reserved; }

FloorHeader FloorHeader::of(int v) {
    return {(v >> 6) & 15, (v >> 2) & 15, bool((v >> 1) & 1), v >> 10, v & 1};
}

int crc8(int v, int n) {
    int reg = CRC8_INIT;
    for (int i = n - 1; i >= 0; --i) {
        const int fb = ((reg >> 7) & 1) ^ ((v >> i) & 1);
        reg = ((reg << 1) & 0xFF) ^ (fb ? CRC8_POLY : 0);
    }
    return reg;
}

std::array<std::uint8_t, FLOOR_HDR_SYMS> floor_header_tones(const FloorHeader& h) {
    const int w = (h.value() << HDR_CRC) | crc8(h.value());
    std::array<std::uint8_t, FLOOR_HDR_SYMS> v{};
    for (int i = 0; i < K; ++i)
        if ((w >> (K - 1 - i)) & 1)
            for (int j = 0; j < FLOOR_HDR_SYMS; ++j) v[j] ^= GEN[i][j];
    for (auto& s : v) s = static_cast<std::uint8_t>(gray(s));
    return v;
}

HeaderRead read_floor_header(const Mat<double>& metric) {
    const int m = floor_grid().m;
    if (m != 16 || metric.rows != FLOOR_HDR_SYMS || static_cast<int>(metric.cols) != m)
        throw std::invalid_argument("read_floor_header: (FLOOR_HDR_SYMS, m) metric expected");
    // every word in Gray order, one generator row toggled a step; the score summed in numpy's pairwise
    // order for 24 terms (8 accumulators of 3, then a tree), as Python's book sum
    static_assert(FLOOR_HDR_SYMS == 24);
    std::array<std::array<double, 16>, FLOOR_HDR_SYMS> gm{};
    for (int j = 0; j < FLOOR_HDR_SYMS; ++j)
        for (int v = 0; v < m; ++v) gm[j][v] = metric[j][gray(v)];
    std::array<std::uint8_t, FLOOR_HDR_SYMS> v{};
    const auto score = [&] {
        double r[8];
        for (int k = 0; k < 8; ++k) r[k] = gm[k][v[k]] + gm[k + 8][v[k + 8]] + gm[k + 16][v[k + 16]];
        return ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    };
    double s1 = score(), s2 = -std::numeric_limits<double>::infinity();
    int w = 0, w1 = 0;
    for (int t = 1; t < (1 << K); ++t) {
        const int p = std::countr_zero(static_cast<unsigned>(t));
        w ^= 1 << p;
        const auto& row = GEN[K - 1 - p];
        for (int j = 0; j < FLOOR_HDR_SYMS; ++j) v[j] ^= row[j];
        const double s = score();
        if (s > s1) s2 = s1, s1 = s, w1 = w;
        else if (s > s2) s2 = s;
    }
    const int info = w1 >> HDR_CRC;
    HeaderRead out{std::nullopt, s1 - s2};
    if (crc8(info) == (w1 & 0xFF)) out.header = FloorHeader::of(info);
    return out;
}

FloorHeader floor_header_for(const cpm::Spec& spec, int n_data, bool dup, std::optional<int> connect_hash) {
    if (connect_hash) {
        if (*connect_hash < 0 || *connect_hash >= 1 << cpm::CONNECT_HASH_BITS)
            throw std::invalid_argument("connect hash out of range");
        const auto it = std::find(CONNECT_GRIDS.begin(), CONNECT_GRIDS.end(), spec.grid);
        if (it == CONNECT_GRIDS.end()) throw std::invalid_argument("no CONNECT header on this grid");
        const int gi = static_cast<int>(it - CONNECT_GRIDS.begin());
        return {MODE_CONNECT, (gi << cpm::CONNECT_HASH_BITS) | *connect_hash, false};
    }
    const auto it = std::find(FLOOR_MODES.begin(), FLOOR_MODES.end(), spec.name);
    if (it == FLOOR_MODES.end()) throw std::invalid_argument("not a floor header mode");
    return {static_cast<int>(it - FLOOR_MODES.begin()), n_data, dup};
}

namespace {
std::vector<std::uint8_t> with_header(std::span<const std::uint8_t> front, const FloorHeader& h) {
    std::vector<std::uint8_t> s(front.begin(), front.end());
    const auto t = floor_header_tones(h);
    s.insert(s.end(), t.begin(), t.end());
    return s;
}

Mat<double> hdr_metric(std::span<const double> x, std::int64_t s, double cfo) {
    const cpm::Grid& g = floor_grid();
    return cpm::tone_metric(g, cpm::energies(g, x, s, FLOOR_HDR_SYMS, cfo), cpm::Use::lock);
}
}  // namespace

std::vector<std::uint8_t> floor_head_symbols(const FloorHeader& h) { return with_header(FLOOR, h); }
std::vector<std::uint8_t> floor_copy_symbols(const FloorHeader& h) { return with_header(FLOOR_MID, h); }

std::pair<double, std::optional<Hit>> prime_score(std::span<const double> x, std::int64_t lo, std::int64_t hi,
                                                  double cfo) {
    const cpm::Grid& g = floor_grid();
    const int T = g.T, n = FRONT_LEN + FLOOR_HDR_SYMS;
    struct Cand {
        double fl;
        std::int64_t s0;
        double f;
        Mat<double> L;
    };
    std::vector<Cand> cands;
    const std::int64_t last = std::min<std::int64_t>(hi, static_cast<std::int64_t>(x.size()) - n * T);
    for (std::int64_t s0 = std::max<std::int64_t>(0, lo); s0 <= last; s0 += T / 4)
        for (const double df : PRIME_CFO) {
            const double f = cfo + df * g.rate;
            Mat<double> L = cpm::tone_llr(g, cpm::energies(g, x, s0, n, f));
            const double fl = picked_sum(L, FLOOR);
            cands.push_back({fl, s0, f, std::move(L)});
        }
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& p, const Cand& q) { return p.fl > q.fl; });
    std::pair<double, std::optional<Hit>> best{-std::numeric_limits<double>::infinity(), std::nullopt};
    for (std::size_t i = 0; i < cands.size() && i < static_cast<std::size_t>(PRIME_TOP); ++i) {
        const auto& c = cands[i];
        const auto r = read_floor_header(hdr_metric(x, c.s0 + FRONT_LEN * T, c.f));
        if (!r.header) continue;
        const auto t = floor_header_tones(*r.header);
        const double sc = c.fl + picked_sum(c.L, t, FRONT_LEN);
        if (sc > best.first) best = {sc, Hit{Kind::floor, 0, c.s0, c.f, 0.0, c.fl}};
    }
    return best;
}

}  // namespace data2g::front
