#include "neural/neural.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "codes/codes.hpp"
#include "constellation/constellation.hpp"
#include "tables/neural.hpp"
#include "util/pool.hpp"
#include "util/simd.hpp"
#include "waveform/dsp.hpp"
#include "waveform/ofdm.hpp"
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace data2g::neural {
namespace {

using config::DATA_SYMS_PER_FRAME;
using config::SYMS_PER_FRAME;
using modem::cd;
using cf = std::complex<float>;
using std::size_t;

// neural.py's constants
constexpr int DILATION[6][2] = {{1, 1}, {1, 4}, {2, 8}, {1, 2}, {4, 4}, {1, 1}};
constexpr size_t PATCH = 2;
constexpr int CONTEXT = 12;
constexpr size_t GROUPS = 8;
constexpr double LIMIT = 4.0, LOG_VAR = 8.0;

constexpr size_t PX = 4, LANES = 8;  // the kernel's cells and output channels at a time

struct Grid {  // (rows, cols, channels)
    size_t rows, cols, ch;
    std::vector<float> v;
    Grid(size_t r, size_t c, size_t n) : rows(r), cols(c), ch(n), v(r * c * n) {}
    float* row(size_t r) { return v.data() + r * cols * ch; }
    const float* row(size_t r) const { return v.data() + r * cols * ch; }
};

struct Layer {  // a convolution, or a norm's scale (k 0: `w` by channel) and shift
    size_t k = 0, ci = 0, co = 0;
    std::vector<float> w;  // [panel of LANES outputs][tap][in][LANES]
    std::vector<float> b;  // padded to LANES
};

float half(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) return std::bit_cast<float>(sign | 0x3f800000u) * std::ldexp(static_cast<float>(m), -24);
    return std::bit_cast<float>(sign | ((e + 112u) << 23) | (m << 13));  // (the generator's are all finite)
}

using Net = std::map<std::string, Layer, std::less<>>;

Net load(const tables::NeuralNet& t) {
    Net net;
    for (const auto& x : t.tensors) {
        const auto [k, k2, ci, co] = x.shape;
        const size_t n = static_cast<size_t>(k) * static_cast<size_t>(k2) * static_cast<size_t>(ci) * static_cast<size_t>(co);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = half(static_cast<std::uint16_t>(t.halves[(x.at + i) / 4] >> (16 * ((x.at + i) % 4))));
        const auto dot = x.name.rfind('.');
        Layer& l = net[std::string(x.name.substr(0, dot))];
        l.co = static_cast<size_t>(co);
        const size_t padded = (l.co + LANES - 1) / LANES * LANES;
        if (x.name.substr(dot) == ".bias") {
            l.b = std::move(v);
            l.b.resize(padded);
        } else if (k2 == 1 && ci == 1) {
            l.w = std::move(v);  // a norm's scale
        } else {
            l.k = static_cast<size_t>(k);
            l.ci = static_cast<size_t>(ci);
            if (l.ci % 4) throw std::logic_error("neural: input channels not a multiple of 4");
            const size_t taps = l.k * l.k;
            l.w.assign(padded * taps * l.ci, 0.0f);
            for (size_t tap = 0; tap < taps; ++tap)
                for (size_t i = 0; i < l.ci; ++i)
                    for (size_t o = 0; o < l.co; ++o)
                        l.w[((o / LANES * taps + tap) * l.ci + i) * LANES + o % LANES] = v[(tap * l.ci + i) * l.co + o];
        }
    }
    return net;
}

const Net& net_of(std::string_view setting) {
    if (setting == "lite") {
        static const Net lite = load(tables::NEURAL_LITE);
        return lite;
    }
    static const Net full = load(tables::NEURAL_FULL);
    return full;
}

const Layer& at(const Net& n, const std::string& name) { return n.at(name); }

// LANES outputs of a convolution at PX cells: in[tap * PX + cell] each input cell's channels.
#ifdef __aarch64__
void panel(const float* const* in, size_t taps, size_t ci, const float* w, const float* b, float* out) {
    float32x4_t a0 = vld1q_f32(b), b0 = vld1q_f32(b + 4), a1 = a0, b1 = b0, a2 = a0, b2 = b0, a3 = a0, b3 = b0;
    for (size_t t = 0; t < taps; ++t, in += PX)
        for (size_t i = 0; i < ci; i += 4) {
            const float32x4_t x0 = vld1q_f32(in[0] + i), x1 = vld1q_f32(in[1] + i), x2 = vld1q_f32(in[2] + i),
                              x3 = vld1q_f32(in[3] + i);
#define DATA2G_LANE(l)                                                                  \
    {                                                                                   \
        const float32x4_t u = vld1q_f32(w), v = vld1q_f32(w + 4);                       \
        w += LANES;                                                                     \
        a0 = vfmaq_laneq_f32(a0, u, x0, l), b0 = vfmaq_laneq_f32(b0, v, x0, l);         \
        a1 = vfmaq_laneq_f32(a1, u, x1, l), b1 = vfmaq_laneq_f32(b1, v, x1, l);         \
        a2 = vfmaq_laneq_f32(a2, u, x2, l), b2 = vfmaq_laneq_f32(b2, v, x2, l);         \
        a3 = vfmaq_laneq_f32(a3, u, x3, l), b3 = vfmaq_laneq_f32(b3, v, x3, l);         \
    }
            DATA2G_LANE(0) DATA2G_LANE(1) DATA2G_LANE(2) DATA2G_LANE(3)
#undef DATA2G_LANE
        }
    vst1q_f32(out, a0), vst1q_f32(out + 4, b0), vst1q_f32(out + 8, a1), vst1q_f32(out + 12, b1);
    vst1q_f32(out + 16, a2), vst1q_f32(out + 20, b2), vst1q_f32(out + 24, a3), vst1q_f32(out + 28, b3);
}
#elif defined(__GNUC__)
DATA2G_SIMD_CLONES void panel(const float* const* in, size_t taps, size_t ci, const float* w, const float* b, float* out) {
    typedef float v8 __attribute__((vector_size(32)));
    v8 a0, u;
    std::memcpy(&a0, b, sizeof a0);
    v8 a1 = a0, a2 = a0, a3 = a0;
    for (size_t t = 0; t < taps; ++t, in += PX)
        for (size_t i = 0; i < ci; ++i, w += LANES) {
            std::memcpy(&u, w, sizeof u);
            a0 += u * in[0][i], a1 += u * in[1][i], a2 += u * in[2][i], a3 += u * in[3][i];
        }
    std::memcpy(out, &a0, sizeof a0), std::memcpy(out + 8, &a1, sizeof a1);
    std::memcpy(out + 16, &a2, sizeof a2), std::memcpy(out + 24, &a3, sizeof a3);
}
#else
void panel(const float* const* in, size_t taps, size_t ci, const float* w, const float* b, float* out) {
    for (size_t q = 0; q < PX; ++q) std::copy(b, b + LANES, out + q * LANES);
    for (size_t t = 0; t < taps; ++t, in += PX)
        for (size_t i = 0; i < ci; ++i, w += LANES)
            for (size_t q = 0; q < PX; ++q) {
                const float x = in[q][i];
                for (size_t j = 0; j < LANES; ++j) out[q * LANES + j] += w[j] * x;
            }
}
#endif

// f(row) for every row, on the pool a few rows at a time.
template <typename F>
void each_row(size_t rows, const F& f) {
    constexpr size_t STEP = 16;
    pool::parallel_for((rows + STEP - 1) / STEP, [&](size_t c) {
        for (size_t r = c * STEP; r < std::min(rows, (c + 1) * STEP); ++r) f(r);
    });
}

// neural._conv: zeros past the edges.
Grid conv(const Grid& x, const Layer& l, int dr = 1, int dk = 1) {
    if (x.ch != l.ci) throw std::logic_error("neural: a layer's input channels");
    Grid y(x.rows, x.cols, l.co);
    const std::vector<float> zero(l.ci);
    const size_t taps = l.k * l.k;
    const auto mid = static_cast<std::ptrdiff_t>(l.k / 2);
    const auto rows = static_cast<std::ptrdiff_t>(x.rows), cols = static_cast<std::ptrdiff_t>(x.cols);
    each_row(x.rows, [&](size_t r) {
        std::vector<const float*> in(taps * PX);
        alignas(32) float got[PX * LANES];
        for (size_t c = 0; c < x.cols; c += PX) {
            const size_t n = std::min(PX, x.cols - c);
            for (size_t q = 0; q < PX; ++q)
                for (size_t t = 0; t < taps; ++t) {
                    const auto rr = static_cast<std::ptrdiff_t>(r) + (static_cast<std::ptrdiff_t>(t / l.k) - mid) * dr;
                    const auto cc = static_cast<std::ptrdiff_t>(c + std::min(q, n - 1)) + (static_cast<std::ptrdiff_t>(t % l.k) - mid) * dk;
                    in[t * PX + q] = rr < 0 || rr >= rows || cc < 0 || cc >= cols
                                         ? zero.data()
                                         : x.row(static_cast<size_t>(rr)) + static_cast<size_t>(cc) * x.ch;
                }
            float* out = y.row(r) + c * l.co;
            for (size_t o = 0; o < l.co; o += LANES) {
                panel(in.data(), taps, l.ci, l.w.data() + o * taps * l.ci, l.b.data() + o, got);
                const size_t m = std::min(LANES, l.co - o);
                for (size_t q = 0; q < n; ++q) std::copy(got + q * LANES, got + q * LANES + m, out + q * l.co + o);
            }
        }
    });
    return y;
}

template <typename F>
Grid& map(Grid& x, const F& f) {
    each_row(x.rows, [&](size_t r) {
        float* p = x.row(r);
        for (size_t i = 0; i < x.cols * x.ch; ++i) p[i] = f(p[i]);
    });
    return x;
}
Grid relu(Grid x) { return std::move(map(x, [](float v) { return v > 0.0f ? v : 0.0f; })); }
Grid gelu(Grid x) { return std::move(map(x, [](float v) { return 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f)); })); }

void add(Grid& x, const Grid& y) {
    for (size_t i = 0; i < x.v.size(); ++i) x.v[i] += y.v[i];
}

Grid norm(Grid x, const Layer& l) {  // neural._norm
    const size_t per = x.ch / GROUPS, cells = x.rows * x.cols;
    for (size_t g = 0; g < GROUPS; ++g) {
        double sum = 0, sq = 0;
        for (size_t i = 0; i < cells; ++i)
            for (size_t j = g * per; j < (g + 1) * per; ++j) sum += static_cast<double>(x.v[i * x.ch + j]);
        const double mean = sum / static_cast<double>(cells * per);
        for (size_t i = 0; i < cells; ++i)
            for (size_t j = g * per; j < (g + 1) * per; ++j) {
                const double d = static_cast<double>(x.v[i * x.ch + j]) - mean;
                sq += d * d;
            }
        const double inv = 1.0 / std::sqrt(sq / static_cast<double>(cells * per) + 1e-5);
        for (size_t j = g * per; j < (g + 1) * per; ++j) {
            const auto scale = static_cast<float>(inv * static_cast<double>(l.w[j]));
            const auto m = static_cast<float>(mean);
            for (size_t i = 0; i < cells; ++i) x.v[i * x.ch + j] = (x.v[i * x.ch + j] - m) * scale + l.b[j];
        }
    }
    return x;
}

Grid net_full(const Grid& f, const Net& w) {
    Grid x = conv(f, at(w, "inp"));
    for (int i = 0;; ++i) {
        const std::string b = "blocks." + std::to_string(i) + ".";
        if (!w.contains(b + "c1")) break;
        Grid y = conv(gelu(norm(x, at(w, b + "n1"))), at(w, b + "c1"));
        add(x, conv(gelu(norm(std::move(y), at(w, b + "n2"))), at(w, b + "c2")));
    }
    return conv(x, at(w, "out"));
}

// neural._context, added to x.
void context(Grid& x, const Net& w, const std::string& name) {
    std::vector<double> c((x.rows + 1) * x.ch);  // running sums of each row's mean over the carriers
    for (size_t r = 0; r < x.rows; ++r)
        for (size_t j = 0; j < x.ch; ++j) {
            double s = 0;
            for (size_t k = 0; k < x.cols; ++k) s += static_cast<double>(x.row(r)[k * x.ch + j]);
            c[(r + 1) * x.ch + j] = c[r * x.ch + j] + s / static_cast<double>(x.cols);
        }
    Grid m(x.rows, 1, x.ch);
    for (size_t r = 0; r < x.rows; ++r) {
        const size_t a = r > CONTEXT ? r - CONTEXT : 0, b = std::min(r + CONTEXT + 1, x.rows);
        for (size_t j = 0; j < x.ch; ++j)
            m.row(r)[j] = static_cast<float>((c[b * x.ch + j] - c[a * x.ch + j]) / static_cast<double>(b - a));
    }
    m = conv(relu(conv(m, at(w, name + ".0"))), at(w, name + ".2"));
    for (size_t r = 0; r < x.rows; ++r)
        for (size_t k = 0; k < x.cols; ++k)
            for (size_t j = 0; j < x.ch; ++j) x.row(r)[k * x.ch + j] += m.row(r)[j];
}

Grid net_lite(const Grid& f, const Net& w) {
    const size_t rows = (f.rows + PATCH - 1) / PATCH, cols = (f.cols + PATCH - 1) / PATCH;
    Grid x(rows, cols, f.ch * PATCH * PATCH);  // channel: (feature, row, carrier) of the patch
    for (size_t r = 0; r < f.rows; ++r)
        for (size_t k = 0; k < f.cols; ++k)
            for (size_t j = 0; j < f.ch; ++j)
                x.row(r / PATCH)[k / PATCH * x.ch + (j * PATCH + r % PATCH) * PATCH + k % PATCH] = f.row(r)[k * f.ch + j];
    x = conv(x, at(w, "inp"));
    for (int i = 0; i < static_cast<int>(std::size(DILATION)); ++i) {
        const std::string n = std::to_string(i);
        if (w.contains("p." + n + ".0")) context(x, w, "p." + n);
        add(x, conv(relu(conv(relu(x), at(w, "a." + n), DILATION[i][0], DILATION[i][1])), at(w, "b." + n)));
    }
    const Grid o = conv(x, at(w, "out"));
    Grid y(f.rows, f.cols, 3);
    for (size_t r = 0; r < y.rows; ++r)
        for (size_t k = 0; k < y.cols; ++k)
            for (size_t j = 0; j < 3; ++j)
                y.row(r)[k * 3 + j] = o.row(r / PATCH)[k / PATCH * o.ch + (j * PATCH + r % PATCH) * PATCH + k % PATCH];
    return y;
}

struct Cells {  // neural.grids: a burst on its natural grid
    Mat<cf> y, x, h;
    Mat<std::uint8_t> kind;  // 0 data, 1 pilot, 2 header copy
    Mat<float> mse, var;
};

Cells grids(const modem::Received& r, std::span<const double> audio) {
    const auto& b = config::band(r.spec->band);
    const auto nc = static_cast<size_t>(b.nc), S = static_cast<size_t>(SYMS_PER_FRAME);
    const int n_air = static_cast<int>(r.hp.rows) - 1;
    const auto pilot = waveform::band(r.spec->band).pilot;
    Mat<int> pil, pil_k;
    if (modem::sc_intra_spec(b.nc))
        std::tie(pil, pil_k) = modem::sc_pil_intra(r.spec->band, n_air, r.kc);
    else
        pil = modem::sc_pil(r.spec->band, n_air, r.kc);
    const auto z = waveform::freq_correct(waveform::to_baseband(audio), r.cfo);
    const auto fr = modem::demod_frames(z, r.p0, n_air, r.shift, r.phi_ref, r.steps, r.spec->band, r.slips, &pil, r.kc,
                                        pil_k.rows ? &pil_k : nullptr);
    const size_t rows = static_cast<size_t>(n_air) * S + 1;
    Cells g{Mat<cf>(rows, nc), Mat<cf>(rows, nc), Mat<cf>(rows, nc), Mat<std::uint8_t>(rows, nc), Mat<float>(rows, nc), Mat<float>(rows, nc)};
    for (size_t i = 0; i < fr.raw.data.size(); ++i) g.y.data[i] = cf(fr.raw.data[i]);
    const auto noise = modem::noise_var(r.est.h, r.est);
    size_t j = 0;
    for (int f = 0; f < n_air; ++f) {
        if (r.kc && f == *r.kc) continue;
        const auto& c = modem::sc_frame_cells(b.nc, f);
        const size_t at = static_cast<size_t>(f) * S * nc, from = j++ * static_cast<size_t>(DATA_SYMS_PER_FRAME) * nc;
        for (size_t i = 0; i < c.P.size(); ++i) {
            g.kind.data[at + static_cast<size_t>(c.P[i])] = 1;
            g.x.data[at + static_cast<size_t>(c.P[i])] = cf(pilot[static_cast<size_t>(c.PK[i])]);
        }
        for (size_t i = 0; i < c.Dc.size(); ++i) {
            const size_t to = at + static_cast<size_t>(c.Dc[i]);
            g.h.data[to] = cf(r.est.h.data[from + i]);
            g.mse.data[to] = static_cast<float>(r.est.mse.data[from + i]);
            g.var.data[to] = static_cast<float>(noise.data[from + i]);
        }
    }
    const auto pilots = [&](size_t row, std::span<const cd> p) {
        for (size_t k = 0; k < nc; ++k) g.kind[row][k] = 1, g.x[row][k] = cf(p[k]);
    };
    if (r.kc) {
        const size_t a = static_cast<size_t>(*r.kc) * S, e = a + S - 1;
        std::fill(g.kind[a], g.kind[a] + S * nc, std::uint8_t{2});
        const auto mark = modem::copy_open(waveform::band(r.spec->band));  // (copy_close is the same symbol)
        pilots(a, mark);
        pilots(e, mark);
    }
    for (size_t k = 0; k < nc; ++k) g.y[rows - 1][k] = cf(fr.hp[static_cast<size_t>(n_air)][k] * pilot[k]);
    pilots(rows - 1, pilot);
    return g;
}

cf limited(cf z) { return z * (static_cast<float>(LIMIT) / std::max(std::abs(z), static_cast<float>(LIMIT))); }

// neural.features, and soft_features with `c` -> the inputs, and the scale they are in.
std::pair<Grid, float> features(const Cells& g, double n0, const constellation::Constellation* c) {
    const size_t rows = g.y.rows, nc = g.y.cols;
    std::vector<double> p(nc), n(nc);
    double p_all = 0, n_all = 0;
    const auto ls = [&](size_t i) { return g.kind.data[i] == 1 ? g.y.data[i] / g.x.data[i] : cf{}; };
    for (size_t i = 0; i < g.y.data.size(); ++i)
        if (g.kind.data[i] == 1) {
            const double v = std::norm(std::complex<double>(ls(i)));
            p[i % nc] += v, n[i % nc] += 1, p_all += v, n_all += 1;
        }
    for (size_t k = 0; k < nc; ++k) p[k] = n[k] > 0 ? p[k] / n[k] : p_all / n_all;
    std::nth_element(p.begin(), p.begin() + static_cast<std::ptrdiff_t>((nc - 1) / 2), p.end());
    const double s = 1.0 / std::sqrt(std::max(p[(nc - 1) / 2], 1e-12));
    const auto sf = static_cast<float>(s), s2 = static_cast<float>(s * s);
    const auto lg = [&](float v) { return std::log(std::max(v * s2, 1e-6f)); };
    const float ln0 = static_cast<float>(std::log(std::max(n0 * s * s, 1e-6)));
    std::vector<cf> pts;
    if (c) pts.assign(c->points.begin(), c->points.end());
    Grid f(rows, nc, c ? 16 : 12);
    each_row(rows, [&](size_t r) {
        std::vector<float> d(pts.size());
        for (size_t k = 0; k < nc; ++k) {
            const size_t i = r * nc + k;
            const int kind = g.kind.data[i];
            const cf y = limited(g.y.data[i] * sf), l = limited(ls(i) * sf), h = limited(g.h.data[i] * sf);
            float* o = f.row(r) + k * f.ch;
            const float base[] = {y.real(), y.imag(), l.real(), l.imag(), h.real(), h.imag(), kind ? 0.0f : lg(g.mse.data[i]),
                                  kind ? 0.0f : lg(g.var.data[i]), kind == 1 ? 1.0f : 0.0f, kind ? 0.0f : 1.0f,
                                  kind == 2 ? 1.0f : 0.0f, ln0};
            std::copy(std::begin(base), std::end(base), o);
            if (!c) continue;
            cf m{};  // E[x | y, h]
            float e = 0;  // E|x|^2
            if (kind == 1) {
                m = g.x.data[i];
                e = std::norm(m);
            } else if (kind == 0) {
                const cf yy = g.y.data[i], hh = g.h.data[i];
                const float inv = 1.0f / std::max(g.var.data[i] + g.mse.data[i], 1e-9f);
                for (size_t q = 0; q < pts.size(); ++q) d[q] = std::norm(yy - hh * pts[q]) * inv;
                const float lo = *std::min_element(d.begin(), d.end());
                float sum = 0;
                for (size_t q = 0; q < pts.size(); ++q) {
                    const float w = std::exp(lo - d[q]);
                    sum += w, m += w * pts[q], e += w * std::norm(pts[q]);
                }
                m /= sum, e /= sum;
            }
            const cf pull = limited((std::conj(m) * g.y.data[i] - e * g.h.data[i]) * sf);
            o[12] = pull.real(), o[13] = pull.imag(), o[14] = e, o[15] = std::norm(m) / std::max(e, 1e-6f);
        }
    });
    return {std::move(f), sf};
}

}  // namespace

bool valid(std::string_view setting) { return std::find(std::begin(SETTINGS), std::end(SETTINGS), setting) != std::end(SETTINGS); }

bool covers(const modem::Received& r) { return r.sc && r.spec && r.spec->code == "ldpc" && !r.partial(); }

std::pair<Mat<cd>, Mat<double>> estimate(const modem::Received& r, std::span<const double> audio, std::string_view setting) {
    const bool lite = setting == "lite";
    if (!lite && setting != "full") throw std::invalid_argument("channel estimator '" + std::string(setting) + "'");
    const Cells g = grids(r, audio);
    const auto [f, s] = features(g, r.est.n0, lite ? constellation::find(r.spec->constellation) : nullptr);
    const Grid o = lite ? net_lite(f, net_of(setting)) : net_full(f, net_of(setting));
    Mat<cd> h(r.est.h.rows, r.est.h.cols);
    Mat<double> mse(h.rows, h.cols);
    const size_t nc = h.cols, S = static_cast<size_t>(SYMS_PER_FRAME);
    const double floor = 1e-9 / (static_cast<double>(s) * static_cast<double>(s));
    size_t j = 0;
    for (int fa = 0; fa < static_cast<int>(r.hp.rows) - 1; ++fa) {
        if (r.kc && fa == *r.kc) continue;
        const auto& c = modem::sc_frame_cells(static_cast<int>(nc), fa);
        for (size_t i = 0; i < c.Dc.size(); ++i, ++j) {
            const size_t at = static_cast<size_t>(fa) * S * nc + static_cast<size_t>(c.Dc[i]);
            const float* p = o.v.data() + at * 3;
            h.data[j] = cd(g.h.data[at]) + cd(p[0], p[1]) / static_cast<double>(s);
            mse.data[j] = std::max(static_cast<double>(g.var.data[at] + g.mse.data[at]) *
                                       std::exp(std::clamp(static_cast<double>(p[2]), -LOG_VAR, LOG_VAR)),
                                   floor);
        }
    }
    const auto noise = modem::noise_var(h, r.est);
    for (size_t i = 0; i < mse.data.size(); ++i) mse.data[i] = std::max(mse.data[i] - noise.data[i], 0.0);
    return {std::move(h), std::move(mse)};
}

std::shared_ptr<const modem::Received> refine(const modem::Received& r, std::span<const double> audio, std::string_view setting) {
    if (setting == "off" || !covers(r)) return nullptr;
    auto out = std::make_shared<modem::Received>(r);
    std::tie(out->est.h, out->est.mse) = estimate(r, audio, setting);
    return out;
}

}  // namespace data2g::neural
