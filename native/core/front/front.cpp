#include "front/front.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <tuple>

#include "config/config.hpp"
#include "dsp/dsp.hpp"
#include "waveform/dsp.hpp"
#include "util/pool.hpp"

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

std::vector<Template> templates(bool narrow) {
    if (narrow) return {{Kind::narrow, 0, &floor_grid(), NARROW, THRESHOLD_NARROW}};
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

bool enabled() { return config::PROFILE == "hf"; }

bool is_light(std::string_view grid) {
    return std::find(LIGHT_GRIDS.begin(), LIGHT_GRIDS.end(), grid) != LIGHT_GRIDS.end();
}

std::pair<int, int> floor_copy_rows(const cpm::Grid& g) {
    const int n = floor_head_samples(), first = FLOOR_MID_AT - n;
    if (n % g.T || first % g.T) throw std::logic_error("floor copy not on the grid's rows");
    return {first / g.T, n / g.T};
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

std::vector<double> tones_audio(const cpm::Grid& g, std::span<const std::uint8_t> sym, double peak) {
    const std::vector<int> t(sym.begin(), sym.end());
    auto x = cpm::tones(g, t);
    for (auto& v : x) v *= peak / std::numbers::sqrt2;
    return x;
}

std::vector<double> tones_ahead(const cpm::Grid& g, std::span<const std::uint8_t> sym, double peak) {
    auto a = tones_audio(g, sym, 1.0);
    const double k = peak / waveform::envelope_peak(a);
    for (auto& v : a) v *= k;
    return a;
}

std::span<const std::uint8_t> light_front(std::string_view grid) {
    const auto it = std::find(LIGHT_GRIDS.begin(), LIGHT_GRIDS.end(), grid);
    if (it == LIGHT_GRIDS.end()) throw std::invalid_argument("not a light grid");
    return FAMILY[FAMILY_BAND.size() + static_cast<std::size_t>(it - LIGHT_GRIDS.begin())];
}

std::int64_t ofdm_end(const Hit& h) { return h.start + ofdm_samples(); }

int ofdm_samples() { return static_cast<int>(FAMILY[0].size()) * OFDM_GRID.T; }
int front_tail() { return (FRONT_LEN + 1) * floor_grid().T; }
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

std::vector<Hit> scan(std::span<const double> x, std::int64_t lo, std::int64_t hi,
                      const std::array<const cpm::CoarseTrack*, 2>* tracks, std::int64_t x0, bool narrow) {
    const std::int64_t len = static_cast<std::int64_t>(x.size());
    if (hi < 0) hi = len;
    std::vector<Hit> out;
    const auto tpl = templates(narrow);
    const cpm::Grid* const grids[2] = {&OFDM_GRID, &floor_grid()};
    for (int gi = 0; gi < 2; ++gi) {
        const cpm::Grid* g = grids[gi];
        std::size_t longest = 0;  // its templates' rows
        for (const auto& t : tpl)
            if (t.g == g) longest = std::max(longest, t.pat.size());
        if (!longest) continue;
        const int extra = static_cast<int>(std::ceil(REACH_HZ / g->rate)), T = g->T;
        const std::size_t nb = static_cast<std::size_t>(g->m + 2 * extra);
        const std::int64_t a = std::max<std::int64_t>(0, lo - T);
        const std::int64_t b = std::min(len, hi + static_cast<std::int64_t>(longest + 1) * T);
        std::vector<std::pair<std::int64_t, Mat<double>>> rows;  // per timing phase: its offset in seg, coarse_rows
        if (tracks && (*tracks)[static_cast<std::size_t>(gi)] && ((x0 + a) % (T / 4)) == 0) {
            rows = (*tracks)[static_cast<std::size_t>(gi)]->rows(x0 + a, x0 + b);
        } else {
            const auto seg =
                x.subspan(static_cast<std::size_t>(a), static_cast<std::size_t>(std::max<std::int64_t>(0, b - a)));
            rows.resize(4);
            pool::parallel_for(4, [&](std::size_t ph) {
                const std::size_t off = static_cast<std::size_t>(static_cast<int>(ph) * T / 4);
                rows[ph] = {static_cast<std::int64_t>(off),
                            off < seg.size() ? cpm::coarse_rows(*g, seg.subspan(off), extra) : Mat<double>(0, 4 * nb)};
            });
        }
        const int nd = 2 * extra + 1;
        std::vector<double> acc(static_cast<std::size_t>(nd));
        for (const auto& t : tpl) {
            if (t.g != g) continue;
            const int n = static_cast<int>(t.pat.size());
            const double inv_n = 1.0 / static_cast<double>(n);
            std::vector<std::tuple<double, std::int64_t, double>> cands;
            for (const auto& [off, E4] : rows) {
                const int J = static_cast<int>(E4.rows) - n + 1;
                for (int q = 0; q < 4; ++q) {
                    const std::size_t qoff = static_cast<std::size_t>(q) * nb;
                    for (int j = 0; j < J; ++j) {
                        // Accumulate across d contiguously per row r (exact same r = 0..n-1 order -> bit-exact).
                        const double* r0 = E4[static_cast<std::size_t>(j)] + qoff + t.pat[0];
                        for (int d = 0; d < nd; ++d) acc[static_cast<std::size_t>(d)] = r0[d];
                        for (int r = 1; r < n; ++r) {
                            const double* rp = E4[static_cast<std::size_t>(j + r)] + qoff + t.pat[r];
                            for (int d = 0; d < nd; ++d) acc[static_cast<std::size_t>(d)] += rp[d];
                        }
                        double best = -std::numeric_limits<double>::infinity();
                        int dk = 0;
                        for (int d = 0; d < nd; ++d) {
                            const double s = acc[static_cast<std::size_t>(d)] * inv_n;
                            if (s > best) best = s, dk = d;
                        }
                        if (!(best > t.thr)) continue;
                        const std::int64_t s0 = a + off + static_cast<std::int64_t>(j) * T;
                        if (lo <= s0 && s0 < hi) cands.emplace_back(best, s0, (dk - extra + q / 4.0) * g->rate);
                    }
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
                if (v > (t.kind == Kind::narrow ? NARROW_LAMBDA_THR : LAMBDA_THR) * n / 16) {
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

namespace {
// Exhaustive ML over the 2^K words of an N-symbol header code, in Gray order: apply(v, i, set) sets or clears word
// bit i (0: MSB) in the codeword v, whose symbol j scores gm[j][v[j]]. The score is summed in numpy's pairwise
// order (8 accumulators, then a tree), as Python's book sum.
template <std::size_t N, class Apply>
HeaderRead ml_read(const std::array<std::array<double, 16>, N>& gm, const Apply& apply) {
    static_assert(N % 8 == 0 && N <= 128);  // (past 128 terms numpy splits the sum)
    // Split the 2^K Gray-code sweep into 8 contiguous chunks across the thread pool, reducing
    // in chunk order so tie-breaking is bit-exact with the single-threaded walk.
    constexpr int N_CHUNKS = 8;
    constexpr int CHUNK_SIZE = (1 << K) / N_CHUNKS;
    struct Best {
        double s1, s2;
        int w1;
    };
    std::array<Best, N_CHUNKS> part{};
    pool::parallel_for(N_CHUNKS, [&](std::size_t ci) {
        const int t0 = static_cast<int>(ci) * CHUNK_SIZE;
        const int t1 = t0 + CHUNK_SIZE;
        int w = t0 ^ (t0 >> 1);
        std::array<std::uint8_t, N> v{};
        for (int bit = 0; bit < K; ++bit)
            if ((w >> bit) & 1) apply(v, K - 1 - bit, true);
        const auto score = [&] {
            double r[8];
            for (std::size_t k = 0; k < 8; ++k) {
                r[k] = gm[k][v[k]];
                for (std::size_t j = k + 8; j < N; j += 8) r[k] += gm[j][v[j]];
            }
            return ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        };
        double s1 = score(), s2 = -std::numeric_limits<double>::infinity();
        int w1 = w;
        for (int t = t0 + 1; t < t1; ++t) {
            const int p = std::countr_zero(static_cast<unsigned>(t));
            w ^= 1 << p;
            apply(v, K - 1 - p, (w >> p) & 1);
            const double s = score();
            if (s > s1) s2 = s1, s1 = s, w1 = w;
            else if (s > s2) s2 = s;
        }
        part[ci] = {s1, s2, w1};
    });
    double s1 = part[0].s1, s2 = part[0].s2;
    int w1 = part[0].w1;
    for (int ci = 1; ci < N_CHUNKS; ++ci) {
        if (part[ci].s1 > s1) {
            s2 = std::max(s1, part[ci].s2);
            s1 = part[ci].s1;
            w1 = part[ci].w1;
        } else if (part[ci].s1 > s2) {
            s2 = part[ci].s1;
        }
    }
    const int info = w1 >> HDR_CRC;
    HeaderRead out{std::nullopt, s1 - s2};
    if (crc8(info) == (w1 & 0xFF)) out.header = FloorHeader::of(info);
    return out;
}

// v += row, mod NARROW_M
void add_mod(std::array<std::uint8_t, NARROW_HDR_SYMS>& v, const std::array<std::uint8_t, NARROW_HDR_SYMS>& row) {
    for (std::size_t j = 0; j < v.size(); ++j) {
        const auto s = static_cast<std::uint8_t>(v[j] + row[j]);
        v[j] = static_cast<std::uint8_t>(s >= NARROW_M ? s - NARROW_M : s);
    }
}
}  // namespace

HeaderRead read_floor_header(const Mat<double>& metric) {
    const int m = floor_grid().m;
    if (m != 16 || metric.rows != FLOOR_HDR_SYMS || static_cast<int>(metric.cols) != m)
        throw std::invalid_argument("read_floor_header: (FLOOR_HDR_SYMS, m) metric expected");
    std::array<std::array<double, 16>, FLOOR_HDR_SYMS> gm{};
    for (int j = 0; j < FLOOR_HDR_SYMS; ++j)
        for (int v = 0; v < m; ++v) gm[j][v] = metric[j][gray(v)];
    return ml_read(gm, [](auto& v, int i, bool) {
        for (int j = 0; j < FLOOR_HDR_SYMS; ++j) v[j] ^= GEN[i][j];
    });
}

// --- the 200 Hz head (#508) ---

std::array<std::uint8_t, NARROW_HDR_SYMS> narrow_header_tones(const FloorHeader& h) {
    const int w = (h.value() << HDR_CRC) | crc8(h.value());
    std::array<std::uint8_t, NARROW_HDR_SYMS> v{};
    for (int i = 0; i < K; ++i)
        if ((w >> (K - 1 - i)) & 1) add_mod(v, NARROW_GEN[i]);
    for (auto& s : v) s = static_cast<std::uint8_t>(s + NARROW_LO);
    return v;
}

HeaderRead read_narrow_header(const Mat<double>& metric) {
    if (metric.rows != NARROW_HDR_SYMS || static_cast<int>(metric.cols) != floor_grid().m)
        throw std::invalid_argument("read_narrow_header: (NARROW_HDR_SYMS, m) metric expected");
    std::array<std::array<double, 16>, NARROW_HDR_SYMS> gm{};
    for (int j = 0; j < NARROW_HDR_SYMS; ++j)
        for (int v = 0; v < NARROW_M; ++v) gm[j][v] = metric[j][NARROW_LO + v];
    auto neg = NARROW_GEN;  // clearing a bit adds its row's negative
    for (auto& row : neg)
        for (auto& s : row) s = static_cast<std::uint8_t>((NARROW_M - s) % NARROW_M);
    return ml_read(gm, [&](auto& v, int i, bool set) { add_mod(v, set ? NARROW_GEN[i] : neg[i]); });
}

std::vector<std::uint8_t> narrow_head_symbols(const FloorHeader& h) {
    std::vector<std::uint8_t> s(NARROW.begin(), NARROW.end());
    const auto t = narrow_header_tones(h);
    s.insert(s.end(), t.begin(), t.end());
    return s;
}

int narrow_head_samples() { return (static_cast<int>(NARROW.size()) + NARROW_HDR_SYMS) * floor_grid().T; }
int narrow_tail() { return (static_cast<int>(NARROW.size()) + 1) * floor_grid().T; }

std::optional<NarrowHead> narrow_head(std::span<const double> x, const Hit& hit) {
    const cpm::Grid& g = floor_grid();
    const std::int64_t s = hit.start + static_cast<std::int64_t>(NARROW.size()) * g.T;
    if (hit.start < 0 || s + NARROW_HDR_SYMS * g.T > static_cast<std::int64_t>(x.size())) return std::nullopt;
    const Mat<double> E = cpm::energies(g, x, s, NARROW_HDR_SYMS, hit.cfo);
    const auto r = read_narrow_header(cpm::tone_metric(g, E, cpm::Use::lock));
    if (!r.header) return std::nullopt;
    const double score = hit.lam + picked_sum(cpm::tone_llr(g, E), narrow_header_tones(*r.header));
    if (!(score > NARROW_THR)) return std::nullopt;
    return NarrowHead{*r.header, hit.start, hit.cfo - NARROW_OFFSET_HZ, score};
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

namespace {
Mat<double> plus(Mat<double> a, const Mat<double>& b) {
    for (std::size_t i = 0; i < a.data.size(); ++i) a.data[i] += b.data[i];
    return a;
}

std::optional<FloorHeader> dup_only(const std::optional<FloorHeader>& h) {
    return h && h->dup ? h : std::nullopt;
}

bool has(std::span<const std::string_view> grids, std::string_view g) {
    return std::find(grids.begin(), grids.end(), g) != grids.end();
}
}  // namespace

std::optional<cpm::Lock> floor_lock(std::span<const double> x, const Hit& hit) {
    const cpm::Grid& g = floor_grid();
    const int T = g.T;
    std::int64_t s0;
    double f = hit.cfo;
    if (hit.kind == Kind::floor) s0 = hit.start;
    else if (hit.kind == Kind::mid) s0 = hit.start - FLOOR_MID_AT;
    else throw std::invalid_argument("floor_lock: not a floor hit");
    const std::int64_t c2 = s0 + FLOOR_MID_AT + FRONT_LEN * T;  // copy 2's header, if the burst has one
    const bool have2 = c2 + FLOOR_HDR_SYMS * T <= static_cast<std::int64_t>(x.size());
    std::optional<Mat<double>> m1;
    if (s0 >= 0) m1 = hdr_metric(x, s0 + FRONT_LEN * T, f);
    std::optional<FloorHeader> h;
    bool both = hit.kind != Kind::floor;  // the header read from copies 1 and 2 combined
    if (hit.kind == Kind::floor) {
        if (!m1) return std::nullopt;  // its head starts before x
        h = read_floor_header(*m1).header;
        if (!h && have2) {
            h = dup_only(read_floor_header(plus(*m1, hdr_metric(x, c2, f))).header);
            both = h.has_value();
        }
    } else if (have2) {
        const Mat<double> m2 = hdr_metric(x, c2, f);
        h = dup_only(read_floor_header(m1 ? plus(*m1, m2) : m2).header);
    }
    if (!h || h->version != VERSION || h->reserved) return std::nullopt;
    const bool connect = h->mode == MODE_CONNECT;
    const cpm::Spec* spec = nullptr;
    if (connect) {
        const int gi = h->n_data >> cpm::CONNECT_HASH_BITS;
        if (gi >= static_cast<int>(CONNECT_GRIDS.size())) return std::nullopt;
        spec = cpm::connect_spec_for(CONNECT_GRIDS[gi]);
    } else if (h->mode < static_cast<int>(FLOOR_MODES.size()) && h->n_data <= tables::CPM.max_data) {
        spec = cpm::spec(FLOOR_MODES[h->mode]);
    }
    if (!spec) return std::nullopt;  // a reserved mode (a newer station's) or length
    const int n_data = connect ? 0 : h->n_data;
    const bool dup = connect ? false : h->dup;
    if (hit.kind == Kind::floor) {
        std::tie(s0, f) = refine(g, floor_head_symbols(*h), x, s0, f);
    } else {  // the copy's 40 known symbols: the head may be the part that faded
        std::int64_t sc;
        std::tie(sc, f) = refine(g, floor_copy_symbols(*h), x, hit.start, f);
        s0 = sc - FLOOR_MID_AT;
    }
    const std::int64_t start = s0 + floor_head_samples();
    const cpm::Grid& gr = cpm::grid_of(*spec);
    const cpm::Layout lay = cpm::layout(gr, cpm::stream_symbols(gr, n_data, dup));
    cpm::Lock l{spec, n_data, dup, start, f, hit.score, hit.lam, 0.0, start + static_cast<std::int64_t>(lay.n) * gr.T,
                both ? c2 + FLOOR_HDR_SYMS * T : start};
    l.copies = both ? 2 : 1;
    l.head = s0;
    if (connect) l.connect_hash = h->n_data & ((1 << cpm::CONNECT_HASH_BITS) - 1);
    return l;
}

std::optional<cpm::Lock> light_lock(std::span<const double> x, const Hit& hit, int copies) {
    const cpm::Grid& g = *cpm::grid(hit.light());
    const std::int64_t s0 = ofdm_end(hit);
    if (s0 + cpm::hdr_span(g, copies) > static_cast<std::int64_t>(x.size())) return std::nullopt;
    auto l = cpm::lock_at(g, x, s0, hit.cfo, hit.score, copies);
    if (l) l->head = hit.start;
    return l;
}

std::optional<cpm::Lock> prime_lock(std::span<const double> x, std::int64_t lo, std::int64_t hi, double cfo) {
    const auto [sc, hit] = prime_score(x, lo, hi, cfo);
    if (!hit || sc < PRIME_THR) return std::nullopt;
    return floor_lock(x, *hit);
}

std::int64_t prime_need(std::span<const std::string_view> grids) {
    std::int64_t n = std::any_of(grids.begin(), grids.end(), [](std::string_view g) { return !is_light(g); })
                         ? floor_head_samples() : 0;
    for (const auto g : grids)
        if (is_light(g)) n = std::max<std::int64_t>(n, ofdm_samples() + cpm::hdr_span(*cpm::grid(g), 2));
    return n + floor_grid().T;
}

std::optional<cpm::Lock> prime_any(std::span<const double> x, std::int64_t lo, std::int64_t hi, double cfo,
                                   std::span<const std::string_view> grids) {
    if (std::any_of(grids.begin(), grids.end(), [](std::string_view g) { return !is_light(g); }))
        if (auto l = prime_lock(x, lo, hi, cfo); l && has(grids, l->spec->grid)) return l;
    for (const auto g : grids)
        if (is_light(g)) {
            const int n = ofdm_samples();
            if (auto l = cpm::prime_lock(*cpm::grid(g), x, lo + n, hi + n, cfo)) {
                l->head = l->start - n;
                return l;
            }
        }
    return std::nullopt;
}

}  // namespace data2g::front
