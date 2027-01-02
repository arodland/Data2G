#include "arq/policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>

#include "cpm/cpm.hpp"
#include "dsp/dsp.hpp"
#include "waveform/dsp.hpp"

namespace data2g::arq {

namespace {

// Python's round(x, 2): the correctly rounded decimal, ties to even.
double round2(double x) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2f", x);
    return std::strtod(buf, nullptr);
}

double quantize_boost(double b) {
    return b > 0.0 ? std::floor(b / HARQ_BOOST_STEP_DB + 0.5) * HARQ_BOOST_STEP_DB : 0.0;
}

double np_median(std::vector<double> v) {  // the middle one, or the mean of the middle two
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

double logit_shift(double q, double b) {
    q = std::clamp(q, 1e-6, 1 - 1e-6);
    return 1 / (1 + std::exp(-(std::log(q / (1 - q)) + b)));
}

double get(const GearShifter::Map& m, std::string_view k) {
    const auto it = m.find(k);
    return it == m.end() ? 0.0 : it->second;
}

int cdiv(std::int64_t a, std::int64_t b) { return static_cast<int>((a + b - 1) / b); }  // a >= 0, b > 0

}  // namespace

const std::array<double, 4>& mode_thresholds(std::string_view submode) {
    for (const auto& t : tables::MODE_THRESHOLDS)
        if (t.name == submode) return t.db;
    throw std::out_of_range("no ladder thresholds for " + std::string(submode));
}

std::string_view fallback(int cap) {
    cap_hz(cap);
    return cap == 0 ? "n10-ack-4f" : "ack-4f";
}

const Robust& robust() {
    static const Robust r = [] {
        Robust out{
            ROBUST_CONNECT,
            ROBUST_FAST,
            {ROBUST_CONNECT, ROBUST_CONNECT, ROBUST_CONNECT, ROBUST_WIDE, ROBUST_WIDE},
            {},
        };
        for (auto m : {ROBUST_CONNECT, ROBUST_FAST, ROBUST_WIDE})
            if (std::find(out.modes.begin(), out.modes.end(), m) == out.modes.end()) out.modes.push_back(m);
        return out;
    }();
    return r;
}

bool is_robust(std::string_view submode) {
    const auto& m = robust().modes;
    return std::find(m.begin(), m.end(), submode) != m.end();
}

std::string_view connect_mode(int cap, int tries, bool last, bool const_env) {
    cap_hz(cap);
    // policy.py connect_mode: the retries in CONNECT_SEQ's modes in turn, its last past its end; `last`, the
    // host's last try, in its last letter's once one retry went ahead (master's: ROBUST_FAST)
    if (const_env && config::PROFILE != "fm") {
        const auto& c = robust().connects;
        if (last && tries >= 2) return c.back();
        return c[static_cast<std::size_t>(std::min<int>(tries, static_cast<int>(c.size()) - 1))];
    }
    if (tries) {
        const auto& c = robust().connects;
        if (last && tries >= 2) return c.back();
        return c[static_cast<std::size_t>(std::min<int>(tries, static_cast<int>(c.size())) - 1)];
    }
    return cap == 0 ? "n10-qpsk-r1/3" : "qpsk-r1/5";
}

int ctl_slots(const Mode& m) { return std::min(max_ctl(m), cdiv(CTL_BYTES, ctl_payload_bytes(m))); }

double pep_db(std::string_view submode, int cap) {
    const Mode& m = mode_at(submode);
    if (!m.ofdm) return peak_db(submode, cap);
    return m.ofdm->headroom + waveform::tx_regrowth_db(submode, cap).value_or(0.0);
}

int slots_for(const Mode& m, double seconds, bool data, bool dup, bool front, const std::optional<place::Place>& place) {
    if (m.is_cpm()) seconds = std::min(seconds * CPM_SIZE_SCALE, CPM_MAX_S);
    const int lim = max_slots(m);
    int n = 1;
    if (is_movable(m))
        while (n < lim && place::seconds(place, m.name, n + 1) <= seconds) ++n;
    else
        while (n < lim && burst_seconds(m, n + 1, false, front) <= seconds) ++n;
    const int copies = dup && data && !m.is_cpm() ? 2 : 1;  // room for data after both copies of the control
    n = std::max({n, min_cw(m, data), copies * ctl_slots(m) + data});
    if (m.is_cpm()) n = std::min(n + (dup && data), 1 + dup + tables::CPM.max_data);
    return n;
}

std::pair<std::string_view, int> GearShifter::choose(const StationView& st, int escalation) const {
    const auto rec = st.pending ? st.peer_recommend : st.peer_reply_recommend;
    const auto ok = allowed(st.cap);
    const bool ce = tx_const_env && config::PROFILE != "fm";
    // escalation 1 and 3: the peer's reply mode; 2: ALT_POLL; 4 on, answering
    // the peer's robust poll, or my floor there with no data: control only in
    // ROBUST_CONNECT (policy.py)
    const bool robust_floor = st.esc_floor >= ROBUST_ESCALATION && !st.pending;
    if (escalation && heard && is_robust(*heard))  // the peer's robust poll: answered in its mode
        return {mode_at(*heard).name, 1};
    if (escalation >= ROBUST_ESCALATION || robust_floor) return {robust_mode(), 1};
    if (escalation == 2) return ce ? std::pair{robust_mode(), 1} : std::pair{ALT_POLL, 2};
    if (escalation) {
        const Mode* r = st.peer_reply_recommend ? decode(*st.peer_reply_recommend) : nullptr;
        if (ce) return {r && r->is_cpm() && std::find(ok.begin(), ok.end(), r) != ok.end() ? r->name : robust_mode(), 1};
        return {r && std::find(ok.begin(), ok.end(), r) != ok.end() ? r->name : fallback(st.cap), 2};
    }
    if (!rec) {
        // nothing recommended yet and my floor is the robust mode (session._robust_start), or TX is const-env only
        if (st.esc_floor >= ROBUST_ESCALATION || ce) return {robust_mode(), 1};
        return {fallback(st.cap), 2};
    }
    const Mode* m = decode(*rec);
    if (!m || std::find(ok.begin(), ok.end(), m) == ok.end() || (ce && !m->is_cpm()) || (is_movable(*m) && !mine))
        return ce ? std::pair{robust_mode(), 1} : std::pair{fallback(st.cap), 2};
    return {m->name, slots_for(*m, SIZE_S.at(st.peer_size_hint), st.pending, st.peer_wants_dup, front, mine)};
}

int GearShifter::next_capacity(const StationView& st) const {
    const Mode* m = st.peer_recommend ? decode(*st.peer_recommend) : nullptr;
    const auto ok = allowed(st.cap);
    const bool ce = tx_const_env && config::PROFILE != "fm";
    if (!m || std::find(ok.begin(), ok.end(), m) == ok.end() || (ce && !m->is_cpm()) || (is_movable(*m) && !mine))
        m = &mode_at(ce ? robust_mode() : fallback(st.cap));
    const int n = slots_for(*m, SIZE_S.at(st.peer_size_hint), true, false, front, mine);
    return (n - ctl_slots(*m)) * payload_bytes(*m);
}

bool GearShifter::fading() const { return !n0_spreads.empty() && np_median(n0_spreads) >= place::FADING_SPREAD_DB; }

double GearShifter::seconds(const Mode& m, int n_cw, bool dup, bool front_) const {
    return is_movable(m) ? place::seconds(want, m.name, n_cw) : burst_seconds(m, n_cw, dup, front_);
}

std::pair<std::string_view, int> GearShifter::shorten(std::string_view submode, int max_cw, std::int64_t queued) const {
    const Mode& m = mode_at(submode);
    if (!is_movable(m) || queued <= 0 || !mine) return {m.name, max_cw};
    const std::int64_t n = ctl_slots(m) + cdiv(queued, payload_bytes(m));
    return {n < max_cw ? place::short_step(*mine, m.name, static_cast<int>(n)) : m.name, max_cw};
}

std::optional<std::pair<Bytes, bool>> GearShifter::place_request() const {
    if (config::PROFILE != "fm" || !path) return std::nullopt;
    const bool sound = !path->sounded && sound_first >= SOUND_AFTER, late = cut >= CUTS;
    return std::pair{place::pack(want, sound, late, path->sounded), sound || late};
}

bool GearShifter::sound_now(std::int64_t queued) {
    if (config::PROFILE != "fm" || !(sound_asked || (!sounded_once && queued >= SOUND_BYTES))) return false;
    sound_asked = false, sounded_once = true;
    return true;
}

void GearShifter::take_place(ByteView b) {
    if (config::PROFILE != "fm") return;
    const auto r = place::unpack(b);
    if (r.place) mine = r.place;
    sound_asked |= r.sound;
    key_earlier |= r.late;
    sounded_once |= r.known;
}

void GearShifter::keep_path(place::Path p) {
    if (path) p.ordinary(path->snr_w());
    path_kept = p.sounded;
    path = std::move(p);
}

void GearShifter::sounded(const probe::Analysis& a) { path = place::Path::heard(a), path_kept = false, sound_first = 0; }

Measured GearShifter::observe_moved(const Measured& m_in, std::string_view submode) {
    Measured m = m_in;
    if (!m.movable) {
        if (mode_at(submode).band == "w") {
            if (path) path->ordinary(m.snr_est, !fading());
            else path = place::Path::guess(m.snr_est);
        }
        return m;
    }
    const auto& lay = m.movable->lay;
    if (!path) path = place::Path::guess(m.snr_est);
    place::Place at{lay.low, lay.top, lay.symbol, 0.0, 0.0};
    for (const auto& p : {want, path->used})  // its tilt and back-off are what I last asked for with that band
        if (p && p->low == lay.low && p->top == lay.top && p->symbol == lay.symbol) {
            at = *p;
            break;
        }
    path->burst(at, m.movable->snr_db, !fading() && m.n0_spread_db < place::FADING_SPREAD_DB);
    sound_first += !path->sounded;
    m.movable.reset();
    m.snr_est = path->snr_w();
    for (std::size_t c = 0; c < CONSTS.size(); ++c) m.mi[c] = capacity(m.snr_est - band_bw_db("w"), CONSTS[c]);
    return m;
}

void GearShifter::observe(const Measured& m_in, std::string_view submode, double now) {
    // a burst too short or weak for a Doppler estimate reports the 2.0 Hz
    // default (what MPD measures): it takes the peer's last measured spread
    Measured m = m_in;
    if (mode_at(submode).is_single()) {
        m = shifted(m, pep_db(SINGLE_AS) - pep_db(submode));  // what SINGLE_AS, as strong at its peak, would read less
        m.headroom = mode_at(SINGLE_AS).ofdm->headroom;
    }
    if (config::PROFILE == "fm") m = observe_moved(m, submode);
    heard_spread = m.spread_est != UNMEASURED_SPREAD_HZ ? std::optional<double>(m.spread_est) : std::nullopt;
    if (m.spread_est != UNMEASURED_SPREAD_HZ)
        last_spread = m.spread_est;
    else if (last_spread)
        m.spread_est = *last_spread;
    if (measured) prev = Heard{*measured, measured_band, measured_at};
    measured = m;
    measured_band = is_movable(mode_at(submode)) ? "w" : std::string(mode_at(submode).band);
    measured_at = now;
    heard = std::string(submode);
    nod_run = 0, probe_next = NOD_PROBE_AFTER;
    spreads.push_back(m.spread_est);
    // FM's regime input (predictor fm_outcome): the median over the peer's last bursts (policy.py)
    n0_spreads.push_back(m.n0_spread_db);
    if (n0_spreads.size() > static_cast<std::size_t>(tables::OUTCOME_GATE_HIST))
        n0_spreads.erase(n0_spreads.begin(), n0_spreads.end() - tables::OUTCOME_GATE_HIST);
    std::vector<double> v = n0_spreads;  // np.median: the middle one, or the mean of the middle two
    std::sort(v.begin(), v.end());
    const std::size_t h = v.size() / 2;
    measured->n0_spread_db = v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
    floor_spreads.push_back(mode_at(submode).is_cpm() ? FLOOR_CPM_SPREAD_HZ : m.spread_est);
    if (floor_spreads.size() > CPM_FLOOR_HIST)
        floor_spreads.erase(floor_spreads.begin(), floor_spreads.end() - CPM_FLOOR_HIST);
    snrs.push_back(m.snr_est);
    if (snrs.size() > CPM_FLOOR_HIST) snrs.erase(snrs.begin(), snrs.end() - CPM_FLOOR_HIST);
    if (spreads.size() > static_cast<std::size_t>(tables::OUTCOME_GATE_HIST))
        spreads.erase(spreads.begin(), spreads.end() - tables::OUTCOME_GATE_HIST);
}

void GearShifter::update_measured(const Measured& m_in) {
    if (!measured) return;
    Measured m = m_in;
    m.n0_spread_db = measured->n0_spread_db;
    if (!m.noise && measured->noise) m.noise = measured->noise;
    measured = m;
    if (!snrs.empty()) snrs.back() = m.snr_est;
}

void GearShifter::observe_nod(double) {
    if (nod_run >= probe_next) probe_next *= 2;  // I asked for a measured reply, and a nod came: the probe failed
    ++nod_run;
}

void GearShifter::observe_energy(double snr_db, double) {
    energies.push_back(snr_db);
    if (energies.size() > ENERGY_HIST) energies.erase(energies.begin(), energies.end() - ENERGY_HIST);
}

std::optional<std::array<double, 3>> GearShifter::energy_features() const {
    if (energies.empty()) return std::nullopt;
    std::vector<double> lin;
    for (const double e : energies) lin.push_back(std::pow(10.0, e / 10));
    const double mean = dsp::pairwise_sum(lin) / static_cast<double>(lin.size());
    return std::array<double, 3>{10 * std::log10(mean), static_cast<double>(energies.size()) / ENERGY_HIST, 1.0};
}

std::optional<std::pair<std::string, double>> GearShifter::expected_reply() const {
    if (log.empty()) return std::nullopt;
    const auto& e = log.back();
    if (peer_had_data) {
        const Mode& m = mode_at(e.data);
        return std::pair{e.data, seconds(m, slots_for(m, SIZE_S.at(static_cast<std::size_t>(e.hint)), true, false, true, want))};
    }
    const Mode& m = mode_at(e.reply);
    return std::pair{e.reply, burst_seconds(m, ctl_slots(m))};
}

bool GearShifter::cpm_floor() const {
    if (!cpm_floor_on || snrs.empty() || floor_spreads.empty()) return false;
    const auto median = [](std::vector<double> v) {  // np.median
        std::sort(v.begin(), v.end());
        const std::size_t n = v.size();
        return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
    };
    if (median(floor_spreads) < CPM_FLOOR_SPREAD_HZ)
        return false;
    return median(snrs) < CPM_FLOOR_SNR_DB;
}

int GearShifter::gate() const {
    if (spreads.empty() || !measured) return 0;
    std::vector<double> v = spreads;  // np.median: the middle one, or the mean of the middle two
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    const double med = n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
    const double snr = measured->snr_est;
    if (!tables::OUTCOME_GATE_MEMBERS.empty() && med < tables::OUTCOME_GATE_SPREAD_HZ &&
        snr < tables::OUTCOME_GATE_SNR_DB)
        return 1;
    if ((!tables::OUTCOME_FAST_MEMBERS.empty() || tables::OUTCOME_FAST_IS_CNP) && med >= tables::OUTCOME_FAST_SPREAD_HZ && snr >= tables::OUTCOME_FAST_SNR_LO_DB &&
        snr < tables::OUTCOME_FAST_SNR_HI_DB)
        return 2;
    return 0;
}

double GearShifter::reply_hold(const StationView& st, std::string_view submode) const {
    const bool pce = peer_const_env && config::PROFILE != "fm";
    const std::string_view fb = pce ? robust_mode() : fallback(st.cap);
    std::vector<std::string_view> ms = {log.empty() ? fb : std::string_view(log.back().reply)};
    if (st.misses) {
        if (pce)
            for (auto m : arq::robust().modes) ms.push_back(m);
        else
            ms.insert(ms.end(), {fallback(st.cap), ALT_POLL});
    }
    if (is_robust(submode) || st.esc_floor >= ROBUST_ESCALATION)
        for (auto m : arq::robust().modes) ms.push_back(m);  // one on FM (policy.py ROBUST_MODES)
    double t = 0.0;
    for (auto m : ms) {
        const Mode& md = mode_at(m);
        t = std::max(t, burst_seconds(md, ctl_slots(md)));
    }
    return t + REPLY_HOLD_MARGIN_S;
}

void GearShifter::outcome(std::string_view submode, int decoded, int sent, std::optional<bool> usable) {
    if (usable && *usable && sent) {
        start_bound = path_kept = false;
        data_lost = 0;
        ladder_left = false;
        if (ceiling) {  // climb a step; back at the mode whose losses started it, it's off
            bool off = true;
            for (std::size_t i = 0; i < 4; ++i) {
                (*ceiling)[i] += LADDER_STEP_DB;
                off = off && (*ceiling)[i] >= (*ladder_top)[i];
            }
            if (off) ceiling.reset(), ladder_top.reset(), ladder_left = true;
        }
    } else if (usable && !*usable && !log.empty() && submode == log.back().data) {
        if (++data_lost >= LADDER_AFTER || ladder_left) {  // step down from the mode that failed
            ladder_left = false;
            std::array<double, 4> down = mode_thresholds(submode);
            for (std::size_t i = 0; i < 4; ++i) {
                down[i] -= LADDER_STEP_DB;
                if (ceiling) down[i] = std::min(down[i], (*ceiling)[i]);
            }
            if (!ceiling) ladder_top = mode_thresholds(submode);
            ceiling = down;
        }
    }
    const auto it = predicted.find(submode);
    if (it == predicted.end() || (sent == 0 && !usable)) return;
    const bool ok = usable ? *usable : decoded > 0;
    const auto [pb, p] = it->second;
    const std::string key(submode);
    bias_burst[key] = std::clamp(get(bias_burst, key) + BIAS_STEP * (ok - pb), -BIAS_MAX, BIAS_MAX);
    if (!ok || sent == 0) return;
    bias[key] = std::clamp(get(bias, key) + BIAS_STEP * (static_cast<double>(decoded) / sent - p), -BIAS_MAX, BIAS_MAX);
}

GearRecommendation GearShifter::recommend(const StationView& st) {
    const bool pce = peer_const_env && config::PROFILE != "fm";
    const std::string_view fb_name = pce ? robust_mode() : fallback(st.cap);
    if (!measured) {
        const int fb = encode(fb_name);
        return {fb, 1, fb};
    }
    std::vector<const Mode*> cands;
    for (const Mode* s : allowed(st.cap))
        if (outcome_knows(s->name) && (single || !s->is_single()) && (pce ? s->is_cpm() : (!s->is_cpm() || use_cpm))) cands.push_back(s);  // a mode added since: not until a model knows it
    const int lost = std::max(data_lost, st.misses);
    if (config::PROFILE == "fm") {
        if (path_kept && lost >= MOVED_LOST)  // not what it was: start again, and ask for a sounding
            path = place::Path::guess(path->snr_w() + place::W_OVER_DB), path_kept = false, sound_first = SOUND_AFTER;
        want = !path ? std::nullopt : fixed ? fixed : path->choose(fading(), movable::top_most(st.cap));
        if (!want) std::erase_if(cands, [](const Mode* s) { return is_movable(*s); });
    }
    std::optional<Prev> pv;
    // older history is used as PREV_MAX_S old, not dropped (policy.py)
    if (prev) pv = Prev{prev->m, prev->band, std::min(measured_at - prev->at, PREV_MAX_S)};
    const double gp = gap(st);

    // the noise rule: each candidate predicted as if its SNR were lower by
    // noise_shift_db (its band's noise in the profile against the measured band's)
    std::map<std::string, double, std::less<>> shift;
    if (noise_rule)
        for (const Mode* s : cands)
            if (!shift.count(s->band)) shift[std::string(s->band)] = noise_shift_db(measured->noise, measured_band, s->band, *noise_rule);
    // a single carrier can't leave out the interference an OFDM burst read the SNR beside (policy.py)
    for (const auto& [band, db] : measured->uneven) shift[band] = std::max(shift.count(band) ? shift[band] : 0.0, db);
    // by the burst's rounded length, the noise rule's shift and the mode
    std::map<std::tuple<double, double, int>, Outcome> memo;
    const int gated = gate();
    Measured me = *measured;  // with the energy inputs (a model with them reads them)
    me.energy = energy_features();
    auto key_of = [&](const Mode& s, int n_cw, double boost = 0.0) {
        const int i = outcome_index(s.name);
        if (i < 0) throw std::out_of_range("outcome model lacks " + std::string(s.name));
        const auto sh = shift.find(s.band);
        const double sh0 = sh == shift.end() ? 0.0 : sh->second;
        const double qb = quantize_boost(boost);
        return std::tuple<double, double, int>{round2(burst_seconds(s, n_cw, false, rx_front)), qb > 0.0 ? sh0 - qb : sh0, i};
    };
    std::map<std::pair<std::string_view, double>, Outcome> moved;  // a movable burst's odds: from the path's S/N by carrier
    auto predicted_at = [&](const Mode& s, int n_cw, double boost = 0.0) -> const Outcome& {
        if (is_movable(s)) {
            const double qb = quantize_boost(boost);
            auto it = moved.find({s.name, qb});
            if (it == moved.end()) {
                const double p = path->odds(s.name, *want, fading(), qb);
                it = moved.emplace(std::pair{s.name, qb}, Outcome{p, p}).first;
            }
            return it->second;
        }
        const auto key = key_of(s, n_cw, boost);
        auto it = memo.find(key);
        if (it == memo.end()) {
            const auto [sec, sh, i] = key;
            it = memo.emplace(key, predict_queries(shifted(me, sh), measured_band, gp, pv ? &*pv : nullptr, gated,
                                                   {{sec, i}})[0]).first;
        }
        return it->second;
    };
    // policy.py FAST_OFDM_*: on the peer's median spread, the OFDM data modes' P(usable) down
    const bool fast_ofdm = !spreads.empty() && np_median(spreads) >= FAST_OFDM_SPREAD_HZ;
    auto q_burst = [&](const Mode& s, int n_cw) {
        const double off = fast_ofdm && s.ofdm && s.ofdm->code == "ldpc" ? FAST_OFDM_LOGIT : 0.0;
        return logit_shift(predicted_at(s, n_cw).burst, get(bias_burst, s.name) + off);
    };
    auto q_cw = [&](const Mode& s, int n_cw, double boost = 0.0) {
        return logit_shift(predicted_at(s, n_cw, boost).cw, get(bias, s.name));
    };

    std::vector<const Mode*> data_cands = cands;
    if (ceiling && !cands.empty()) {
        data_cands.clear();
        for (const Mode* s : cands) {
            const auto& t = mode_thresholds(s->name);
            bool ok = true;
            for (std::size_t i = 0; i < 4; ++i) ok = ok && t[i] <= (*ceiling)[i];
            if (ok) data_cands.push_back(s);
        }
        if (data_cands.empty()) {  // none that robust: the lowest worst-case threshold
            auto worst = [](const Mode* s) {
                const auto& t = mode_thresholds(s->name);
                return *std::max_element(t.begin(), t.end());
            };
            data_cands = {*std::min_element(cands.begin(), cands.end(),
                                            [&](const Mode* a, const Mode* b) { return worst(a) < worst(b); })};
        }
    }
    if (config::PROFILE == "fm" && lost >= MOVED_LOST) {
        std::vector<const Mode*> c;
        for (const Mode* s : data_cands)
            if (!is_movable(*s)) c.push_back(s);
        if (!c.empty()) data_cands = std::move(c);
    }
    if (cpm_floor()) {  // data in CPM modes only (policy.py CPM_FLOOR)
        std::vector<const Mode*> c;
        for (const Mode* s : data_cands)
            if (s->is_cpm()) c.push_back(s);
        if (c.empty())
            for (const Mode* s : cands)
                if (s->is_cpm()) c.push_back(s);
        if (!c.empty()) data_cands = std::move(c);
    }
    if (start_bound && !cands.empty()) {  // a robust start's first data (policy.py ROBUST_START_DATA_MARGIN_DB)
        const double lim = measured->snr_est + ROBUST_START_DATA_MARGIN_DB;
        std::vector<const Mode*> c;
        for (const Mode* s : data_cands)
            if (mode_thresholds(s->name)[0] <= lim) c.push_back(s);
        if (c.empty())  // none that robust: the lowest steady-channel threshold (the first of them, as Python's min)
            c = {*std::min_element(cands.begin(), cands.end(), [](const Mode* a, const Mode* b) {
                return mode_thresholds(a->name)[0] < mode_thresholds(b->name)[0];
            })};
        data_cands = std::move(c);
    }
    const Mode* cur = st.rx_mode ? arq::mode(*st.rx_mode) : nullptr;
    if (!cur && !log.empty()) cur = &mode_at(log.back().data);
    const std::int64_t held = cur ? st.held * payload_bytes(*cur) : 0;
    const bool use_harq = cur && (!st.rx_mode || cur->name == *st.rx_mode) && !st.harq.empty();
    const bool chat = st.chat;
    std::vector<double> cur_boosts;
    if (!chat && use_harq && std::find(data_cands.begin(), data_cands.end(), cur) != data_cands.end()) {
        std::size_t ci = 0;
        if (!cur->is_cpm()) {
            const auto cf = const_family(cur->is_single() ? cur->single->constellation : cur->ofdm->constellation);
            for (std::size_t j = 0; j < CONSTS.size(); ++j)
                if (CONSTS[j] == cf) {
                    ci = j;
                    break;
                }
        }
        const auto sh_it = shift.find(cur->band);
        const double cur_mi = is_movable(*cur) ? path->mi(*want)[ci] : shifted(me, sh_it == shift.end() ? 0.0 : sh_it->second).mi[ci];
        int max_data = 0;
        for (const double sz : SIZE_S) max_data = std::max(max_data, slots_for(*cur, sz, true, false, rx_front, want) - ctl_slots(*cur));
        const std::size_t lim = std::min<std::size_t>(st.harq.size(), static_cast<std::size_t>(max_data));
        std::map<std::vector<std::pair<int, double>>, double> bmemo;
        cur_boosts.reserve(lim);
        for (std::size_t j = 0; j < lim; ++j) {
            std::vector<std::pair<int, double>> key_tx;
            key_tx.reserve(st.harq[j].size());
            for (const auto& h : st.harq[j]) key_tx.emplace_back(h.rv, h.mi[ci]);
            auto [it, inserted] = bmemo.emplace(key_tx, 0.0);
            if (inserted && !key_tx.empty()) it->second = quantize_boost(harq_boost_db(*cur, key_tx, cur_mi));
            cur_boosts.push_back(it->second);
        }
    }
    {  // every prediction the loops below ask for, in one batch (the weights read once);
       // predicted_at computes any other lazily (the chat size cut, the final pick)
        std::vector<std::tuple<double, double, int>> keys;
        std::set<std::tuple<double, double, int>> seen;
        auto need = [&](const Mode& s, int n_cw, double boost = 0.0) {
            if (is_movable(s)) return;
            const auto key = key_of(s, n_cw, boost);
            if (!memo.count(key) && seen.insert(key).second) keys.push_back(key);
        };
        for (const Mode* s : cands) need(*s, 1);
        for (const Mode* s : data_cands)
            for (const double sz : SIZE_S) need(*s, slots_for(*s, sz, true, false, rx_front, want));
        if (!cur_boosts.empty()) {
            const int c_cur = ctl_slots(*cur);
            for (const double sz : SIZE_S) {
                const int n = slots_for(*cur, sz, true, false, rx_front, want);
                const std::size_t lim = std::min<std::size_t>(cur_boosts.size(), static_cast<std::size_t>(std::max(0, n - c_cur)));
                for (std::size_t j = 0; j < lim; ++j)
                    if (cur_boosts[j] > 0.0) need(*cur, n, cur_boosts[j]);
            }
        }
        std::map<double, std::vector<std::size_t>> by_shift;  // one batch per noise-rule / HARQ-boost shift
        for (std::size_t k = 0; k < keys.size(); ++k) by_shift[std::get<1>(keys[k])].push_back(k);
        std::vector<Measured> ms;
        std::vector<std::vector<ModeQuery>> qss;
        std::vector<const std::vector<std::size_t>*> kss;
        ms.reserve(by_shift.size());
        qss.reserve(by_shift.size());
        kss.reserve(by_shift.size());
        for (const auto& [sh, ks] : by_shift) {
            ms.push_back(shifted(me, sh));
            std::vector<ModeQuery> qs;
            qs.reserve(ks.size());
            for (const std::size_t k : ks) qs.push_back({std::get<0>(keys[k]), std::get<2>(keys[k])});
            qss.push_back(std::move(qs));
            kss.push_back(&ks);
        }
        const auto got_all = predict_queries_batch(ms, measured_band, gp, pv ? &*pv : nullptr, gated, qss);
        for (std::size_t b = 0; b < kss.size(); ++b) {
            const auto& ks = *kss[b];
            const auto& got = got_all[b];
            for (std::size_t j = 0; j < ks.size(); ++j) memo.emplace(keys[ks[j]], got[j]);
        }
    }

    // my reply: the cheapest in expectation, a lost one costing a timeout
    const Mode* reply = nullptr;
    double reply_c = std::numeric_limits<double>::infinity(), reply_p = 0.0;
    const Mode* probe = nullptr;  // the cheapest reply the peer can't nod in (policy.py)
    double probe_c = std::numeric_limits<double>::infinity(), probe_p = 0.0;
    for (const Mode* s : cands) {
        if (is_movable(*s)) continue;  // what carries no data goes where any radio passes it
        const double t = burst_seconds(*s, 1, false, front);
        const double ok = q_burst(*s, 1);
        const double c = t + (1 - ok) * (TIMEOUT_S + t) / std::max(ok, 1e-3);
        if (c < reply_c) reply = s, reply_c = c, reply_p = ok;
        if (!s->is_cpm() && c < probe_c) probe = s, probe_c = c, probe_p = ok;
    }
    if (probe && reply && reply->is_cpm() && nod_run >= probe_next)
        reply = probe, reply_c = probe_c, reply_p = probe_p;  // a measured reply (NOD_PROBE_AFTER)

    const std::int64_t queued = std::max<std::int64_t>(CHAT_LINE_BYTES, st.peer_queued);
    const Mode* best = nullptr;
    int best_hint = 0;
    double best_v = chat ? -std::numeric_limits<double>::infinity() : -1.0;
    for (const Mode* s : data_cands) {
        const int pb = payload_bytes(*s), c = ctl_slots(*s);
        for (int hint = 0; hint < static_cast<int>(SIZE_S.size()); ++hint) {
            int n = slots_for(*s, SIZE_S[hint], true, false, rx_front, want);
            int k = 0;
            if (chat) {
                k = cdiv(queued, pb);
                if (n < k + c && hint < static_cast<int>(SIZE_S.size()) - 1) continue;
                n = std::min(n, k + c);
            }
            const double pn = q_cw(*s, n);
            const double ok_ctl = q_burst(*s, n);
            const int bpc = s->ofdm ? s->ofdm->bits_per_cu : s->single ? s->single->bits_per_cu : 0;
            const bool apply_margin = rate_margin > 0 && bpc >= RATE_MARGIN_BITS;
            const auto w_p = [&](double p) {
                if (!apply_margin) return p;
                if (rate_margin == 1) return p * p;
                if (rate_margin == 2) return p * p * p;
                return p * std::pow(p, static_cast<double>(rate_margin));
            };
            double bonus = 0.0;
            double eff_cw = w_p(pn) * (n - c);
            if (!chat && s == cur && !cur_boosts.empty()) {
                const std::size_t lim = std::min<std::size_t>(cur_boosts.size(), static_cast<std::size_t>(std::max(0, n - c)));
                for (std::size_t j = 0; j < lim; ++j) {
                    if (cur_boosts[j] > 0.0) {
                        const double pb_slot = q_cw(*s, n, cur_boosts[j]);
                        bonus += std::max(0.0, pb_slot - pn);
                        eff_cw += std::max(0.0, w_p(pb_slot) - w_p(pn));
                    }
                }
            }
            if (ok_ctl * (pn + bonus / std::max(n - c, 1)) < min_success) continue;
            const bool dup = s->is_cpm() && ok_ctl < DUP_BELOW;
            const double tb = seconds(*s, n + dup, dup, rx_front);
            double t = tb + 2 * TURN_S + reply_c + (1 - ok_ctl) * TIMEOUT_S;
            // lost, the burst leaves (LINK_LOST_S - tb) to recover in: each
            // try a poll and its reply, both at about my reply's P
            const double tries = std::max(0.0, std::floor((LINK_LOST_S - tb - TIMEOUT_S) / T_RECOVER_S));
            t += (1 - ok_ctl) * std::pow(1 - reply_p * reply_p, tries) * LOST_LINK_COST_S;
            double v;
            if (chat) {
                // one burst: retried until all of it arrives; past one, each
                // codeword is resent until it does (policy.py)
                const int bursts = cdiv(k, std::max(n - c, 1));
                const double ok = std::max(ok_ctl * (bursts == 1 ? std::pow(pn, static_cast<double>(n - c)) : pn), 1e-3);
                v = -t * bursts / ok + 1e-6 * (n - c) * pb;
            } else {
                v = (ok_ctl * eff_cw * pb - static_cast<double>(s != cur ? held : 0)) / t;
            }
            if (v > best_v) best = s, best_hint = hint, best_v = v;
            if (chat) break;
        }
    }
    std::string_view best_name;
    if (!best) {
        best_name = fb_name, best_hint = 1;
    } else {
        best_name = best->name;
        const int nb = slots_for(*best, SIZE_S[best_hint], true, false, rx_front, want);
        predicted = {{std::string(best->name), {q_burst(*best, nb), q_cw(*best, nb)}}};
        want_dup = predicted.begin()->second.first < DUP_BELOW || start_bound;
        if (reply) predicted[std::string(reply->name)] = {q_burst(*reply, 1), q_cw(*reply, 1)};
    }
    const std::string_view reply_name = reply ? reply->name : fb_name;
    log.push_back({std::string(best_name), best_hint, std::string(reply_name)});
    peer_had_data = st.last_rx_data;
    return {encode(best_name), best_hint, encode(reply_name)};
}

StationView view(const Station& st) {
    StationView v;
    v.cap = st.cap;
    v.pending = st.tx.pending();
    v.peer_recommend = st.peer_recommend;
    v.peer_reply_recommend = st.peer_reply_recommend;
    v.peer_size_hint = st.peer_size_hint;
    v.peer_wants_dup = st.peer_wants_dup;
    v.chat = st.chat || st.peer_chat;
    v.peer_queued = st.peer_queued;
    v.held = static_cast<std::int64_t>(st.rx.buf.size());
    v.misses = st.misses;
    v.esc_floor = st.esc_floor;
    v.last_rx_data = st.last_rx_data;
    v.tx_end = st.tx_end;
    v.rx_mode = st.rx.submode;
    if (!st.rx.harq.empty()) {
        std::int64_t top = st.rx.harq.rbegin()->first + 1;
        if (!st.rx.buf.empty()) top = std::max(top, st.rx.buf.rbegin()->first + 1);
        top = std::min(top, st.rx.cum + WINDOW);
        for (std::int64_t s = st.rx.cum; s < top; ++s) {
            if (st.rx.buf.count(s)) continue;
            const auto it = st.rx.harq.find(s);
            v.harq.push_back(it == st.rx.harq.end() ? std::vector<RxSide::HarqTx>{} : it->second);
        }
    }
    return v;
}

std::pair<std::string, int> GearPolicy::choose(Station& st, int escalation) {
    const auto [m, n] = shifter.choose(view(st), escalation);
    return {std::string(m), n};
}
int GearPolicy::payload_bytes(const std::string& m) { return arq::payload_bytes(mode_at(m)); }
int GearPolicy::ctl_payload_bytes(const std::string& m) { return arq::ctl_payload_bytes(mode_at(m)); }
int GearPolicy::max_ctl(const std::string& m) { return arq::max_ctl(mode_at(m)); }
int GearPolicy::rv_cycle(const std::string& m) { return arq::rv_cycle(mode_at(m)); }
std::optional<Recommendation> GearPolicy::recommend(Station& st) {
    const auto r = shifter.recommend(view(st));
    return Recommendation{r.data, r.hint, r.reply};
}
std::string GearPolicy::mode_name(int rec) {
    const Mode* m = decode(rec);
    return m ? std::string(m->name) : "?" + std::to_string(rec);
}
std::optional<double> GearPolicy::snr_est() {
    return shifter.measured ? std::optional(shifter.measured->snr_est) : std::nullopt;
}
std::string GearPolicy::measured_extra() {
    if (!shifter.measured) return {};
    const Measured& m = *shifter.measured;
    char buf[160];
    std::string out;
    if (m.mer_db) {
        std::snprintf(buf, sizeof buf, ", mer %.1f dB", *m.mer_db);
        out += buf;
    }
    std::snprintf(buf, sizeof buf, ", spread %.2f Hz, delay %.1f ms, mi %.2f/%.2f/%.2f/%.2f", m.spread_est,
                  m.delay_est_ms, m.mi[0], m.mi[1], m.mi[2], m.mi[3]);
    out += buf;
    if (!shifter.energies.empty()) {
        std::snprintf(buf, sizeof buf, ", energy %.1f dB", shifter.energies.back());
        out += buf;
    }
    return out;
}
double GearPolicy::airtime(const std::string& m, int n_cw, bool dup) {
    const Mode& md = mode_at(m);
    return is_movable(md) ? place::seconds(shifter.mine, md.name, n_cw) : burst_seconds(md, n_cw, dup, shifter.front);
}
// A burst of my peer's: a movable one in the place its last was in or the one I ask for, the longer.
double GearPolicy::peer_airtime(const std::string& m, int n_cw, bool dup) {
    const Mode& md = mode_at(m);
    if (!is_movable(md)) return airtime(m, n_cw, dup);
    return std::max(place::seconds(shifter.want, md.name, n_cw),
                    place::seconds(shifter.path ? shifter.path->used : std::nullopt, md.name, n_cw));
}
std::string GearPolicy::connect_mode(int cap, int tries, bool last) {
    return std::string(arq::connect_mode(cap, tries, last, shifter.tx_const_env));
}
std::string GearPolicy::peer_connect_mode(int cap) {
    return std::string(arq::connect_mode(cap, 0, false, shifter.peer_const_env));
}

}  // namespace data2g::arq
