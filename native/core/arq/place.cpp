#include "arq/place.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <tuple>

#include "arq/predictor.hpp"
#include "arq/probe.hpp"

namespace data2g::arq::place {

namespace {

constexpr int GUESSED_LOW_HZ = 450, GUESSED_TOP_HZ = 2750;
constexpr double GUESSED_DISTORTION = 0.01;
constexpr double NEED = 0.03, LATE_DB = 0.6;
constexpr int SHORT_SYMBOLS = 20;
constexpr double SLOPE_STEADY = 1.5, SLOPE_FADING = 0.51, FADING_DB = 3.17, FADING_TAKE = 0.5;
constexpr double BACK_DB = 1.0, STAY = 1.05, MISSED = 0.9, W_MOST_DB = 20.0;
constexpr double RATE_MIN = 0.2, RATE_MAX = 0.875;
constexpr std::size_t SHORTLIST = 12;

double db(double v) { return 10 * std::log10(v); }
double ratio(double v) { return std::pow(10.0, v / 10); }

// np.interp, xp rising
double interp(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
    if (x <= xp.front()) return fp.front();
    if (x >= xp.back()) return fp.back();
    const auto i = static_cast<std::size_t>(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin());
    return fp[i - 1] + (fp[i] - fp[i - 1]) / (xp[i] - xp[i - 1]) * (x - xp[i - 1]);
}

const std::vector<double>& tone_hz() {
    static const auto f = [] {
        std::vector<double> v;
        for (const int k : probe::tones()) v.push_back(k * probe::bin_hz());
        return v;
    }();
    return f;
}

double apart(movable::Symbol s) { return static_cast<double>(config::FS) / movable::samples(s); }

std::array<double, 4> mi_of(const std::vector<double>& snr, double scale = 1.0) {
    return effective_mi_all(snr, std::vector<double>(snr.size(), 1 / scale));
}

// place.reach: kbit/s of a code of any rate over these carriers
double reach(const std::vector<double>& snr, const Place& p) {
    constexpr int BITS[] = {2, 4, 6, 8};
    const auto mi = mi_of(snr, ratio(-BACK_DB));
    double best = 0.0;
    for (std::size_t c = 0; c < mi.size(); ++c)
        if (const double r = std::min(mi[c] - NEED, RATE_MAX); r >= RATE_MIN) best = std::max(best, r * BITS[c]);
    const double size = movable::samples(p.symbol);
    return best * static_cast<double>(snr.size()) * apart(p.symbol) * size / (size + movable::CP) * (1 - 1.0 / movable::every(p.symbol)) / 1000;
}

}  // namespace

double Place::level_db() const {
    const auto t = static_cast<std::size_t>(std::find(TILTS.begin(), TILTS.end(), tilt) - TILTS.begin());
    return movable::OFFSETS_DB.at(static_cast<std::size_t>(movable::band_index(low, top)) * TILTS.size() + t) - back;
}

std::string Place::str() const {
    char b[96];
    std::snprintf(b, sizeof b, "%d-%d Hz %s, tilt %+.0f dB/oct, %.1f dB back", low, top, std::string(movable::name(symbol)).c_str(), tilt, back);
    return b;
}

Place plain(int cap) {
    return cap == 2 ? Place{300, 5650, movable::Symbol::fast, 3.0, 0.0} : Place{450, 3150, movable::Symbol::fast, 0.0, 0.0};
}

Bytes pack(const std::optional<Place>& p, bool sound, bool late, bool known) {
    int v = BANDS_NONE << 6;
    if (p)
        v = movable::band_index(p->low, p->top) << 6 | (p->symbol == movable::Symbol::slow) << 5 |
            static_cast<int>(std::find(TILTS.begin(), TILTS.end(), p->tilt) - TILTS.begin()) << 3 |
            static_cast<int>(std::find(BACKOFFS.begin(), BACKOFFS.end(), p->back) - BACKOFFS.begin());
    v = v << 4 | sound << 3 | late << 2 | known << 1;
    return {static_cast<std::uint8_t>(v >> 8), static_cast<std::uint8_t>(v & 255)};
}

Request unpack(ByteView b) {
    if (b.size() < 2) throw std::invalid_argument("T_PLACE of " + std::to_string(b.size()) + " B");
    const int v = b[0] << 8 | b[1], band = v >> 10, tilt = v >> 7 & 3, back = v >> 4 & 7;
    Request r{std::nullopt, (v >> 3 & 1) != 0, (v >> 2 & 1) != 0, (v >> 1 & 1) != 0};
    if (band < movable::N_BANDS && tilt < static_cast<int>(TILTS.size()) && back < static_cast<int>(BACKOFFS.size())) {
        const auto [low, top] = movable::band_at(band);
        r.place = Place{low, top, v >> 9 & 1 ? movable::Symbol::slow : movable::Symbol::fast, TILTS[static_cast<std::size_t>(tilt)],
                        BACKOFFS[static_cast<std::size_t>(back)]};
    }
    return r;
}

double seconds(const std::optional<Place>& p, std::string_view code, int n_cw) {
    return movable::burst_seconds(p.value_or(Place{}).layout(code), n_cw);
}

std::string_view short_step(const Place& p, std::string_view code, int n_cw) {
    const auto i = std::find(movable::CODES.begin(), movable::CODES.end(), code);
    if (i == movable::CODES.begin() || i == movable::CODES.end()) return code;
    return static_cast<int>(movable::shape(p.layout(code), n_cw).size()) < SHORT_SYMBOLS ? *(i - 1) : code;
}

Path Path::guess(double snr_est) {
    Path p;
    p.density.assign(tone_hz().size(), snr_est - W_OVER_DB + db(config::SNR_REF_BW_HZ));
    p.levels = {-30.0, 0.0};
    p.distortion = {GUESSED_DISTORTION, GUESSED_DISTORTION};
    return p;
}

Path Path::heard(const probe::Analysis& a) {
    const auto& tones = probe::tones();
    const auto& sd = a.sound;
    const auto& st = a.steps[probe::REF];
    const auto loud = probe::stair_shares();  // of the staircase's power, by its tones
    const double level2 = probe::LEVEL * probe::LEVEL;
    const double sent = level2 * ratio(probe::SOUND_DB) / static_cast<double>(tones.size());  // (the sounding's tones are as loud as each other)
    Path p;
    std::size_t j = 0;  // in the staircase's tones, which are tones' own in order
    for (std::size_t i = 0; i < tones.size(); ++i) {
        const bool mine = j < loud.size() && probe::stair_tones()[j] == tones[i];
        double gain = 1e-12;
        if (sd.sig[i] > 4 * sd.noise[i] / probe::SOUND_MEAS) gain = sd.sig[i] / sent;
        else if (mine && st.sig[j] > 4 * st.noise[j] / probe::MEAS) gain = st.sig[j] / (loud[j] * level2);  // 12 dB louder there
        j += mine;
        p.density.push_back(db(std::max(gain / std::max(sd.noise[i], 1e-30) * probe::bin_hz(), 1e-6)));
    }
    std::vector<std::pair<double, double>> steps;
    for (std::size_t i = 0; i + 1 < a.steps.size(); ++i) {  // (the last repeats the reference)
        const auto& s = a.steps[i];
        const auto mean = [](const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size()); };
        const double sig = std::accumulate(s.sig.begin(), s.sig.end(), 0.0);
        steps.emplace_back(probe::STEPS_DB[i] + 2 * db(probe::LEVEL),
                           std::max(std::max(mean(s.hole) - mean(s.noise), 0.0) * static_cast<double>(s.sig.size()) / std::max(sig, 1e-30), 1e-5));
    }
    std::sort(steps.begin(), steps.end());
    for (const auto& [l, d] : steps) p.levels.push_back(l), p.distortion.push_back(d);
    p.sounded = true;
    return p;
}

std::vector<double> Path::snr(const Place& p) const {
    const auto lay = p.layout(movable::CODES[0]);
    const auto g = movable::tilt(lay, p.tilt);  // unit power on the mean
    const double lv = p.level_db(), hz = apart(p.symbol), nc = static_cast<double>(g.size());
    std::vector<double> ld;
    for (const double d : distortion) ld.push_back(std::log10(d));
    const double d = std::pow(10.0, interp(lv, levels, ld)) * worse, flat = ratio(lv + shift) / (hz * nc);
    std::vector<double> out(g.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double s = ratio(interp((lay.first() + static_cast<double>(i)) * hz, tone_hz(), density)) * g[i] * g[i] * flat;
        out[i] = 1 / (1 / s + d);
    }
    return out;
}

std::vector<double> Path::snr_db(const Place& p) const {
    auto v = snr(p);
    for (double& x : v) x = db(x);
    return v;
}

double Path::snr_w() const {
    double s = 0.0;
    int n = 0;
    for (std::size_t i = 0; i < density.size(); ++i)
        if (tone_hz()[i] >= 950 && tone_hz()[i] <= 2100) s += ratio(density[i]), ++n;
    return db(s / n) + shift - db(config::SNR_REF_BW_HZ);
}

std::optional<Place> Path::choose(bool fading, double most_hz) const {
    const auto symbol = fading ? movable::Symbol::fast : movable::Symbol::slow;
    std::vector<std::tuple<double, int, int, double, double>> ranked;
    for (int b = 0; b < movable::N_BANDS; ++b) {
        const auto [lo, hi] = movable::band_at(b);
        if (hi >= roof || hi > most_hz || (!sounded && !(lo >= GUESSED_LOW_HZ && hi <= GUESSED_TOP_HZ))) continue;
        for (const double t : TILTS)
            for (const double back : BACKOFFS) {
                if (!sounded && (t != 0.0 || back != 0.0)) continue;
                const Place p{lo, hi, symbol, t, back};
                ranked.emplace_back(reach(snr(p), p), lo, hi, t, back);
            }
    }
    if (ranked.empty()) return std::nullopt;
    std::sort(ranked.begin(), ranked.end(), std::greater<>());
    ranked.resize(std::min(ranked.size(), SHORTLIST));
    double most = -1.0;
    Place best;
    for (const auto& [worth, lo, hi, t, back] : ranked) {
        const Place p{lo, hi, symbol, t, back};
        if (const double r = rate(p, fading); r > most) most = r, best = p;
    }
    if (used && used->top < roof && used->top <= most_hz) {
        Place u = *used;
        u.symbol = symbol;
        if (most < STAY * rate(u, fading)) return u;
    }
    return best;
}

double Path::rate(const Place& p, bool fading) const {
    const double size = movable::samples(p.symbol);
    const double cells = p.layout(movable::CODES[0]).nc() * config::FS / (size + movable::CP) * (1 - 1.0 / movable::every(p.symbol)) / 1000;
    double best = 0.0;
    for (std::size_t i = movable::CODES.size(); i-- > 0;) {  // fastest first: none under a good one is better
        const auto& s = *config::submode(movable::CODES[i]);
        const double full = cells * s.bits_per_cu * s.k / s.coded_bits;
        if (full <= best) break;
        best = std::max(best, full * odds(s.name, p, fading));
    }
    return best;
}

void Path::burst(const Place& p, std::span<const double> got, bool steady) {
    const auto said = snr_db(p);
    if (sounded && steady && p.top > GUESSED_TOP_HZ && (!used || used->low != p.low || used->top != p.top)) {
        std::vector<double> lin(got.begin(), got.end()), lin_said = said;
        for (double& v : lin) v = ratio(v);
        for (double& v : lin_said) v = ratio(v);
        const double want = reach(lin, p);
        if (want < MISSED * reach(lin_said, p)) {
            roof = p.top;
            double lo = worse, hi = 1000.0 * worse;
            for (int i = 0; i < 12; ++i) {
                worse = std::sqrt(lo * hi);
                (reach(snr(p), p) < want ? hi : lo) = worse;
            }
            used = p;
            return;
        }
    }
    std::vector<double> d(said.size());
    for (std::size_t i = 0; i < d.size(); ++i) d[i] = got[i] - said[i];
    std::sort(d.begin(), d.end());
    move(d.size() % 2 ? d[d.size() / 2] : 0.5 * (d[d.size() / 2 - 1] + d[d.size() / 2]), steady);
    used = p;
}

void Path::move(double by, bool steady) { shift = std::clamp(shift + by * (steady ? 1.0 : FADING_TAKE), -40.0, 20.0); }

void Path::ordinary(double snr_est, bool steady) {
    if (!sounded) snr_est -= W_OVER_DB;
    if (const double w = snr_w(); snr_est < W_MOST_DB || w < snr_est) move(snr_est - w, steady);
}

double Path::odds(std::string_view code, const Place& p, bool fading, double boost_db) const {
    const auto& s = *config::submode(code);
    const double need = static_cast<double>(s.k) / s.coded_bits + NEED;
    const auto at = snr(p);
    const auto cst = std::find(CONSTS.begin(), CONSTS.end(), const_family(s.constellation)) - CONSTS.begin();
    // place.py's table of the information with every carrier -20..30 dB down, 0.5 apart: it falls, so only the step that holds `need` is made
    constexpr int STEPS = 101;
    const auto down = [](int i) { return -20.0 + 0.5 * i; };
    const auto mi_at = [&](int i) { return mi_of(at, ratio(-down(i)))[static_cast<std::size_t>(cst)]; };
    double margin;
    int lo = 0, hi = STEPS - 1;
    double a = mi_at(lo), b = mi_at(hi);
    if (need >= a) margin = down(0);
    else if (need <= b) margin = down(hi);
    else {
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            const double v = mi_at(m);
            (v > need ? lo : hi) = m;
            (v > need ? a : b) = v;
        }
        margin = down(lo) + 0.5 * (a - need) / (a - b);
    }
    const double z = std::log(9.0) + (fading ? SLOPE_FADING : SLOPE_STEADY) * (margin - LATE_DB + boost_db - (fading ? FADING_DB : 0.0));
    return 1 / (1 + std::exp(-std::clamp(z, -40.0, 40.0)));
}

std::array<double, 4> Path::mi(const Place& p) const { return mi_of(snr(p)); }

std::string Path::str() const {
    char b[128];
    std::snprintf(b, sizeof b, "%s, S/N %.1f dB in w, distortion %.1f dB at full level", sounded ? "sounded" : "guessed", snr_w(),
                  db(distortion.back() * worse));
    return b;
}

}  // namespace data2g::arq::place
