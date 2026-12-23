// data2g-bench-rx: a received burst's decode latency by stage, as a session decodes it, for timing on a slow
// machine with no Python. Each file is one burst (made by a script of numpy's channel simulator):
//
//   data2g-bench-rx [--threads N] [--reps R] [--dd-budget S] [--cold] BURST.d2gb ...
//                   (--cold: scattered pilots' joint-estimate weights cleared before every run, after one warm-up run
//                    that measures the submode's pilot calibration: a session's burst, whose noise ratio rarely
//                    repeats the last one's)
//   data2g-bench-rx --channel-estimator lite BURST.d2gb ...  (the neural estimate as a session runs it; its time in
//                                                    "neural": #543)
//   data2g-bench-rx --listen SECONDS [--cpm-only]   (the streaming Receiver on noise, per 20 ms feed)
//   data2g-bench-rx --listen S --engine             (... listening as the ARQ engine does: its accept list and
//                                                    CPM grids; FM's, its own bands and no CPM)
//   data2g-bench-rx --shifter N                     (GearShifter::recommend on random observations)
//   data2g-bench-rx --listen S --band-search        (... the OFDM bands searched without a front too: a session with a
//                                                    CAP_NOFRONT peer)
//   data2g-bench-rx --listen S --qrm DB             (... with a 1500 Hz carrier at DB in 2500 Hz, 10 s on and 10 s off:
//                                                    another station's signal holding --sense's gate open)
//   data2g-bench-rx --listen S --expect             (... an expected slot 1 s ahead every 8 s, all CPM grids: #135)
//   data2g-bench-rx --primed BURST.d2gb ...         (+ cpm::prime_lock on the true start's window and PRIME_TRIES
//                                                    decode_known on slot 0, the last one right: #135)
//   data2g-bench-rx --cwid                          (cwid::audio of a long ID: #134)
//   data2g-bench-rx --nod N                         (nod::detect over a reply slot, N runs per case: the CPU a
//                                                    station spends listening for a nod after each of its bursts)
//   data2g-bench-rx --headers N                     (the floor head's and the 200 Hz head's reads, N runs each:
//                                                    what a front hit costs, #508; and modem::read_header per sync
//                                                    band, DATA2G_HEADER_WIENER's cost)
//   data2g-bench-rx --stream [--no-early] BURST.d2gb ...  (OFDM: the streaming Receiver in 20 ms feeds, decoded as
//                                                    arq::Engine does, decoding while the burst arrives unless
//                                                    --no-early: the end-of-burst latency)
//
// Per burst, the best of R runs: receive (head-limited, as receiver::Receiver), soft bits, the link's prepare
// (every slot's first pass on the pool) and the slot-by-slot decodes with their DD, then the payloads right.
//
// File (little-endian): "D2GB", i64 n_audio, i64 head, i32 n_cw, i32 payload_bytes, char[8] band (NUL
// padded), f64[n_audio] audio, n_cw payloads. Slot i was sent under MaskId{7, 1, i} at burst position i.
// A CPM burst (band: its grid) has control slot 0 (ctl_mask(1, 0, 7)) and is followed by char[16] mode,
// i64 start, f64 cfo: the true lock, used (and counted as "genie") when cpm::find misses it; then optionally
// i32 n_ctl (2: the control sent twice, ARQ_DUP, slots 0 and 1 at RV 0 and 1).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numbers>
#include <optional>
#include <cmath>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include <cmath>
#include <random>
#include <set>

#include "arq/phy.hpp"
#include "arq/policy.hpp"
#include "cpm/cpm.hpp"
#include "front/front.hpp"
#include "arq/nod.hpp"
#include "receiver/receiver.hpp"
#include "modem/modem.hpp"
#include "waveform/dsp.hpp"
#include "receiver/receiver.hpp"
#include "util/pool.hpp"
#include "arq/engine.hpp"
#include "arq/modes.hpp"

// measurement-only feature tests: #135 (primed reception), #134 (CW ID)
#if __has_include("../tests/test_primed.cpp")
#define BENCH_PRIMED 1
#else
#define BENCH_PRIMED 0
#endif
#if __has_include("cwid/cwid.hpp")
#define BENCH_CWID 1
#include "cwid/cwid.hpp"
#else
#define BENCH_CWID 0
#endif

using namespace data2g;

namespace {

struct Burst {
    std::string name, band;
    std::vector<double> audio;
    std::int64_t head = 0;
    std::vector<arq::Bytes> payloads;
    std::string mode;  // CPM only
    std::int64_t start = 0;
    double cfo = 0.0;
    int n_ctl = 1;
};

Burst load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    std::int64_t n = 0;
    std::int32_t n_cw = 0, nb = 0;
    char band[9] = {};
    Burst b;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&n), 8);
    f.read(reinterpret_cast<char*>(&b.head), 8);
    f.read(reinterpret_cast<char*>(&n_cw), 4);
    f.read(reinterpret_cast<char*>(&nb), 4);
    f.read(band, 8);
    if (!f || std::memcmp(magic, "D2GB", 4) != 0) {
        std::fprintf(stderr, "%s: not a burst file\n", path);
        std::exit(1);
    }
    b.audio.resize(static_cast<std::size_t>(n));
    f.read(reinterpret_cast<char*>(b.audio.data()), n * 8);
    b.payloads.assign(static_cast<std::size_t>(n_cw), arq::Bytes(static_cast<std::size_t>(nb)));
    for (auto& p : b.payloads) f.read(reinterpret_cast<char*>(p.data()), nb);
    if (cpm::grid(band)) {
        char mode[17] = {};
        f.read(mode, 16);
        f.read(reinterpret_cast<char*>(&b.start), 8);
        f.read(reinterpret_cast<char*>(&b.cfo), 8);
        b.mode = mode;
        std::int32_t nc = 0;
        if (f.read(reinterpret_cast<char*>(&nc), 4)) b.n_ctl = nc;
        else f.clear();
    }
    if (!f) {
        std::fprintf(stderr, "%s: truncated\n", path);
        std::exit(1);
    }
    b.name = path;
    if (const auto s = b.name.rfind('/'); s != std::string::npos) b.name = b.name.substr(s + 1);
    b.band = band;
    return b;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Run {
    double receive = 0, neural = 0, soft = 0, prepare = 0, decode = 0, mer = 0;
    double acq = 0, refine = 0;  // CPM: the lock search on the head (live, during the burst), refine (in receive)
    double plock = 0, primed = 0;  // --primed: prime_lock on the window, PRIME_TRIES decode_known
    bool genie = false, plocked = false, pok = false;
    bool lost = false;  // no burst received (its header not read, or read as another length): 0 decoded
    int ok = 0, refines = 0;
    double total() const { return receive + neural + soft + prepare + decode + mer; }
};

bool primed_on = false;
std::string estimator = "off";  // --channel-estimator (arq::refined)
// --t-turn S: DD's budget as in a session (arq::Engine::dd_budget): no further than S past the burst's end, less
// the default PTT delay (EngineConfig::ptt_delay_s), Receiver::MARGIN (the decode starts that far past the end)
// and the receive and soft bits already spent
std::optional<double> t_turn_s;

Run run(const Burst& b, std::optional<double> dd_budget) {
    Run out;
    arq::Heard h;
    int n_cw = 0;
    if (front::enabled()) {  // the universal front (#375): acq = the front scan and the lock (a streaming
        // receiver does both while the burst arrives), receive = what is left at its end (receiver::receive_any)
        const cpm::Grid* g = cpm::grid(b.band);
        std::vector<std::string_view> grids;
        if (g) grids.push_back(g->name);
        const std::string_view bands[1] = {b.band};
        // the file's head is the transmission's latest start plus search_span (scripts/pi_genburst.py)
        const auto span = g ? receiver::search_span({}, grids) : receiver::search_span(bands, {});
        const std::int64_t lead = std::max<std::int64_t>(0, b.head - span), len = static_cast<std::int64_t>(b.audio.size());
        const std::span<const double> x(b.audio);
        double t = now();
        std::optional<cpm::Lock> cl;
        std::optional<modem::Lock> ol;
        for (const auto& hit : front::scan(x, 0, std::min<std::int64_t>(len, lead + front::FLOOR_MID_AT + 1))) {
            if (g && !hit.light().empty() && hit.start <= lead) {
                cl = front::light_lock(x, hit, 1);
                if (!cl) cl = front::light_lock(x, hit, 2);
            } else if (!g && hit.band() == config::band(b.band).sync_band && hit.start <= lead) {
                try {
                    ol = modem::find_front(x, front::ofdm_end(hit), hit.cfo, hit.band());
                } catch (const modem::SyncError&) {
                }
            } else if (g && ((hit.kind == front::Kind::floor && hit.start <= lead) || hit.kind == front::Kind::mid)) {
                cl = front::floor_lock(x, hit);
            }
            if (cl && cl->spec->grid != b.band) cl.reset();
            if (cl || ol) break;
        }
        out.acq = now() - t;
        if (!cl && !ol) {  // (no rescues here: the bench times the paths a burst usually takes)
            out.lost = true;
            return out;
        }
        t = now();
        if (cl) {
            auto r = cpm::receive(x, *cl);
            n_cw = r.n_cw;
            h.cpm = std::make_shared<const cpm::Received>(std::move(r));
        } else {
            auto r = modem::receive_known(x, ol->start, ol->cfo, *ol->spec, ol->n_cw);
            n_cw = r.n_cw;
            h.ofdm = std::make_shared<const modem::Received>(std::move(r));
        }
        out.receive = now() - t;
    } else if (const cpm::Grid* g = cpm::grid(b.band)) {
        const std::span<const double> x(b.audio);
        double t = now();
        auto lock = cpm::find(*g, x.first(static_cast<std::size_t>(std::min<std::int64_t>(b.head, x.size()))),
                              std::nullopt, 150.0, true, 0, std::nullopt, true);
        if (lock && lock->wait) lock = cpm::late_lock(*g, x, *lock);
        out.acq = now() - t;
        const int n_data = static_cast<int>(b.payloads.size()) - b.n_ctl;
        const auto bad = [&](const std::optional<cpm::Lock>& l) {
            return !l || !l->spec || l->n_data != n_data || std::abs(l->start - b.start) > g->T;
        };
#if BENCH_PRIMED
        if (primed_on) {  // the expected slot: TOL_S either side of the true start (receiver::Receiver::primed)
            const auto tol = static_cast<std::int64_t>(receiver::ReplySlot::TOL_S * config::FS);
            t = now();
            auto pl = cpm::prime_lock(*g, x, std::max<std::int64_t>(0, b.start - tol), b.start + tol, b.cfo);
            out.plock = now() - t;
            if (bad(lock) && !bad(pl)) lock = pl, out.plocked = true;
        }
#endif
        if (bad(lock)) {
            const cpm::Spec* sp = cpm::spec(b.mode);
            lock = cpm::Lock{sp, n_data, b.n_ctl == 2, b.start, b.cfo, 0, 0, 0, b.start, b.start, false};
            out.genie = true;
        }
#if __has_include("gfldpc/gfldpc.hpp")  // cpm-acq-gap's refine, timed alone (receive runs it too)
        t = now();
        (void)cpm::refine(*g, x, lock->start, lock->cfo, *lock->spec, lock->n_data, lock->dup);
        out.refine = now() - t;
#endif
        t = now();
        auto r = cpm::receive(x, *lock);
        out.receive = now() - t;
        n_cw = r.n_cw;
        h.cpm = std::make_shared<const cpm::Received>(std::move(r));
    } else {
        const std::string_view bands[1] = {b.band};
        double t = now();
        try {  // as receiver::Receiver: a burst whose header can't be read is lost, not the run
            auto r = modem::receive(b.audio, bands, nullptr, b.head);
            n_cw = r.n_cw;
            h.ofdm = std::make_shared<const modem::Received>(std::move(r));
        } catch (const modem::SyncError&) {
            out.receive = now() - t;
            out.lost = true;
            return out;
        }
        out.receive = now() - t;
    }
    if (n_cw != static_cast<int>(b.payloads.size())) {  // a wrong header: the burst sent is lost
        out.lost = true;
        return out;
    }
    double t;
    if (estimator != "off" && h.ofdm) {
        t = now();
        h = arq::refined(std::move(h), b.audio, estimator);
        out.neural = now() - t;
        if (!h.lmmse) std::fprintf(stderr, "%s: the nets don't cover this burst\n", b.name.c_str()), std::exit(1);
    }
    t = now();
    auto soft = arq::soft_bits(h);
    out.soft = now() - t;
    arq::SoftStore store;
    if (t_turn_s && dd_budget)
        dd_budget = std::max(0.0, std::min(*dd_budget, *t_turn_s - arq::EngineConfig{}.ptt_delay_s -
                                                           static_cast<double>(receiver::Receiver::MARGIN) / config::FS -
                                                           out.receive - out.neural - out.soft));
    arq::ModemRx rx(h, &store, dd_budget, soft);
    std::vector<arq::DecodeRequest> reqs;
    const bool dup = h.cpm && b.n_ctl == 2;
    for (int i = 0; i < n_cw; ++i)
        if (!(dup && i == 1))  // a dup control's RV 1: read as the link does, a pair when slot 0 fails alone
            reqs.push_back({i, h.cpm && i == 0 ? arq::ctl_mask(1, 0, 7) : arq::MaskId{7, 1, i}, 0,
                            arq::SoftKey{false, 1, i, 0}});
    t = now();
    rx.prepare(reqs);
    out.prepare = now() - t;
    t = now();
    const auto right = [&](const std::optional<arq::Bytes>& got, int slot) {
        const auto& want = b.payloads[static_cast<std::size_t>(slot)];  // a CPM control payload: padded
        return got && got->size() <= want.size() && std::equal(got->begin(), got->end(), want.begin());
    };
    for (const auto& q : reqs) {
        auto got = rx.decode(q.slot, q.mask, q.rv, &q.key);
        if (!got && dup && q.slot == 0) {  // Station::ctl_pair
            const arq::SoftKey k{true, 0, 0, 0};
            rx.decode(0, q.mask, 0, &k);
            got = rx.decode(1, q.mask, 1, &k);
            rx.forget(k);
        }
        out.ok += right(got, q.slot) * (dup && q.slot == 0 ? 2 : 1);
    }
    out.decode = now() - t;
    if (h.ofdm) {
        const auto meas = arq::measure(h);
        t = now();
        (void)rx.measure_data(meas);
        out.mer = now() - t;
    }
#if BENCH_PRIMED
    if (primed_on) {  // a failed control's retries (Station::primed): PRIME_TRIES hypotheses, the last one right
        const auto& want = b.payloads[0];
        const arq::MaskId m = h.cpm ? arq::ctl_mask(1, 0, 7) : arq::MaskId{7, 1, 0};
        const std::size_t cpb =
            h.cpm ? static_cast<std::size_t>(arq::ctl_payload_bytes(arq::mode_at(b.mode))) : want.size();
        const arq::Bytes tmpl(want.begin(), want.begin() + static_cast<std::ptrdiff_t>(std::min(cpb, want.size())));
        arq::Bytes tmask(tmpl.size(), 0xFF);
        tmask[2] = 0, tmask[3] = 0x0F;  // 12 core bits unknown (cum, lost, K's top)
        t = now();
        for (int k = 0; k < 6; ++k) {
            arq::Bytes tt = tmpl;
            if (k < 5) tt[0] ^= static_cast<std::uint8_t>(1 << k);  // a wrong core field
            const auto got = rx.decode_known(0, m, tt, tmask, dup);
            if (k == 5) out.pok = got && std::equal(got->begin(), got->end(), want.begin());
        }
        out.primed = now() - t;
    }
#endif
    out.refines = rx.dd_refines();
    return out;
}

// --cpm: a synthetic CPM burst (`mode`, control + n_data data codewords, noise sigma per unit-RMS sample) fed to
// a receiver in 0.1 s blocks, streamed (cpm::Stream) or not: the end-of-burst latency, from the feed that holds
// its end to every data slot decoded (receive, ModemRx, the slots' passes), and slots decoded.
struct CpmRun {
    double end = 0;
    int ok = 0, early = 0;
};

CpmRun run_cpm(const std::string& mode, int n_data, double sigma, bool stream, std::optional<double> dd_budget) {
    const cpm::Spec& cs = *cpm::spec(mode);
    const cpm::Grid& g = cpm::grid_of(cs);
    arq::TxBurst b;
    b.submode = mode;
    auto bytes = [](int n, unsigned seed) {
        arq::Bytes p(static_cast<std::size_t>(n));
        for (auto& v : p) v = static_cast<std::uint8_t>((seed = seed * 1103515245u + 12345u) >> 16);
        return p;
    };
    b.slots.push_back({arq::ctl_mask(0, 0, 3), 0, bytes(codes::spec(cpm::ctl(g)).payload_bytes, 9)});
    for (int i = 1; i <= n_data; ++i)
        b.slots.push_back({arq::data_mask(0, i, 3), 0, bytes(codes::spec(cs).payload_bytes, static_cast<unsigned>(i))});
    std::vector<double> y(config::FS, 0.0);
    const auto x = arq::tx_audio(b);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), config::FS, 0.0);
    std::uint64_t s = 7;  // xorshift + Box-Muller: the same noise every run
    auto u = [&] {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return (static_cast<double>(s >> 11) + 0.5) / 9007199254740992.0;
    };
    for (double& v : y) v += sigma * std::sqrt(-2 * std::log(u())) * std::cos(2 * 3.141592653589793 * u());
    receiver::Receiver rx(modem::Accept::of({}, 120.0), {g.name}, false);
    if (stream) rx.stream_cpm(arq::cpm_pass_fn());
    CpmRun out;
    const std::size_t blk = config::FS / 10;
    for (std::size_t i = 0; i < y.size(); i += blk) {
        const double t = now();
        auto ev = rx.feed(std::span<const double>(y).subspan(i, std::min(blk, y.size() - i)));
        for (auto& e : ev) {
            auto* be = std::get_if<receiver::BurstEvent>(&e);
            if (!be || !be->rx) continue;
            const auto& r = std::get<cpm::Received>(*be->rx);
            out.early = static_cast<int>(r.passes.size());
            arq::ModemRx m(arq::Heard{nullptr, std::make_shared<const cpm::Received>(r)}, nullptr, dd_budget);
            for (int j = 1; j <= n_data; ++j)
                out.ok += m.decode_plain(j, arq::data_mask(0, j, 3)) == b.slots[static_cast<std::size_t>(j)].payload;
            out.end = now() - t;
            return out;
        }
    }
    return out;
}

// --stream: an OFDM burst file's audio fed to a receiver::Receiver in 20 ms feeds and decoded as arq::Engine does
// (PartialRequest: receive_partial, ModemRx::advance on the window's share of the DD budget; DecodeRequest: the
// receive, the same ModemRx's advance with the rest, then the session's keyed reads after prepare). Per burst: the
// end latency (from the feed holding the burst's end plus Receiver::MARGIN to every slot read), its receive, CPU
// spent in the feeds while the burst arrived, slots decoded early, partial looks, slots right.
struct StreamRun {
    double end = 0, receive = 0, mer = 0, during = 0, max_feed = 0;
    int ok = 0, early = 0, partials = 0;
    bool heard = false;
};

StreamRun run_stream(const Burst& b, bool early, std::optional<double> dd_budget) {
    receiver::Receiver rx(modem::Accept::of(), {}, false);
    rx.decode_early = early;
    StreamRun out;
    arq::SoftStore store;
    std::shared_ptr<arq::ModemRx> m;
    std::int64_t m_start = -1;
    bool pending = false;
    const std::size_t blk = config::FS / 50;
    for (std::size_t i = 0; i < b.audio.size(); i += blk) {
        const double t = now();
        auto items = rx.feed_deferred(std::span<const double>(b.audio).subspan(i, std::min(blk, b.audio.size() - i)));
        for (auto& it : items) {
            if (std::holds_alternative<receiver::HeaderEvent>(it)) pending = true;
            if (auto* q = std::get_if<receiver::PartialRequest>(&it)) {
                auto r = receiver::receive_partial(*q, rx.accept());
                if (!r) continue;
                ++out.partials;
                const double share = std::min(1.0, static_cast<double>(config::SPREAD_WINDOW) / r->n_frames());
                arq::Heard h;
                h.ofdm = std::make_shared<const modem::Received>(std::move(*r));
                if (!m || m_start != q->header.start()) {
                    m = std::make_shared<arq::ModemRx>(h, &store, dd_budget);
                    m_start = q->header.start();
                }
                out.early += static_cast<int>(
                    m->advance(std::move(h), dd_budget ? std::optional(*dd_budget * share) : std::nullopt).size());
                continue;
            }
            auto* d = std::get_if<receiver::DecodeRequest>(&it);
            if (!d) continue;
            const auto start = d->header.start();
            auto ev = receiver::decode(std::move(*d), rx.accept());
            out.receive = ev.receive_ms / 1e3;
            if (!ev.rx) return out;  // lost
            auto& r = std::get<modem::Received>(*ev.rx);
            if (r.n_cw != static_cast<int>(b.payloads.size())) return out;  // another burst's header
            out.heard = true;
            arq::Heard h;
            h.ofdm = std::make_shared<const modem::Received>(std::move(r));
            if (m && m_start == start) m->advance(h);
            else m = std::make_shared<arq::ModemRx>(h, &store, dd_budget);
            std::vector<arq::DecodeRequest> reqs;
            for (int s = 0; s < h.ofdm->n_cw; ++s) reqs.push_back({s, arq::MaskId{7, 1, s}, 0, arq::SoftKey{false, 1, s, 0}});
            m->prepare(reqs);
            for (const auto& q : reqs) {
                const auto got = m->decode(q.slot, q.mask, q.rv, &q.key);
                out.ok += got && *got == b.payloads[static_cast<std::size_t>(q.slot)];
            }
            const auto meas = arq::measure(h);
            const double tm = now();
            (void)m->measure_data(meas);
            out.mer = now() - tm;
            out.end = now() - t;
            return out;
        }
        if (pending) {
            out.during += now() - t;
            out.max_feed = std::max(out.max_feed, now() - t);
        }
    }
    return out;
}

[[noreturn]] void usage(int code) {
    std::fprintf(code ? stderr : stdout,
                 "usage: data2g-bench-rx [--threads N] [--reps R] [--dd-budget S] BURST.d2gb ...\n"
                 "       data2g-bench-rx [--threads N] [--reps R] [--dd-budget S] --cpm MODE N_DATA SIGMA ...\n"
                 "  --cpm         a synthetic CPM burst, batch vs streamed end-of-burst latency (repeatable)\n"
                 "  --stream      OFDM files through the streaming Receiver, decoded as the engine does: end latency\n"
                 "  --no-early    with --stream: no decoding while the burst arrives\n"
                 "  --t-turn S    DD within a session's turn of S s past the burst's end (Engine::dd_budget)\n"
                 "  --threads     the decode pool's size (default 4)\n"
                 "  --reps        runs per burst, the fastest reported (default 3)\n"
                 "  --dd-budget   seconds of DD per burst (default 1; 0: none; inf: no limit)\n"
                 "  --channel-estimator {off,lite,full}  the neural estimate, timed first on each line\n"
                 "  --cold        scattered pilots' weights cleared before every run (one warm-up run first)\n");
    std::exit(code);
}

// The streaming Receiver on Gaussian noise, 20 ms feeds: CPU per feed (the listening load per audio feed).
bool band_search = false;  // --band-search: Receiver::band_search, the OFDM bands searched without a front
bool engine_rx = false;  // --engine: arq::receive_accept() and arq::all_grids(), not every band and grid
bool sense_on = false;   // --sense: rx.sense = true (data2g_on_air)
bool cwsense_on = BENCH_CWID;  // --no-cwsense: #134's tree without its detector (#135's listening load alone)

std::optional<double> qrm_db;  // --qrm DB: listen()'s intermittent carrier (QRM_PERIOD_S on, then off)
constexpr double QRM_PERIOD_S = 10.0;
std::string listen_bands;  // --bands w,w48: only these OFDM sync bands' modes (the CPM grids as ever)

constexpr double LISTEN_WARMUP_S = 5.0;  // listen()'s first 250 feeds, left out of its statistics

void listen(double seconds, bool cpm_only, int expect) {
    std::vector<std::string_view> grids;
    for (const auto* g : cpm::grids()) grids.push_back(g->name);
    if (engine_rx) grids = arq::all_grids();
    std::vector<std::string_view> names;
    for (const auto& m : config::SUBMODES)
        if (("," + listen_bands + ",").find("," + std::string(m.sync_band) + ",") != std::string::npos)
            names.push_back(m.name);
    receiver::Receiver rx(cpm_only ? modem::Accept{} : engine_rx ? arq::receive_accept() : listen_bands.empty() ? modem::Accept::of() : modem::Accept::of(names), grids);
    rx.sense = sense_on;
    rx.band_search = band_search;
#if BENCH_CWID
    cwid::CwSense cw;
#endif
    std::int64_t fed = 0;
    int windows = 0;
    std::mt19937_64 rng(1);
    std::normal_distribution<double> nd(0.0, 0.1);
    const int n = config::FS / 50;
    std::vector<double> x(n), ts;
    const int feeds = static_cast<int>(seconds * 50);
    for (int k = 0; k < feeds; ++k) {
        for (auto& v : x) v = nd(rng);
        if (qrm_db && static_cast<int>(k / (QRM_PERIOD_S * 50)) % 2 == 1) {  // the noise's power in 2500 Hz, scaled
            const double a = std::sqrt(2 * 0.01 * 2500.0 / (config::FS / 2.0) * std::pow(10.0, *qrm_db / 10));
            for (int i = 0; i < n; ++i)
                x[static_cast<std::size_t>(i)] += a * std::sin(2 * std::numbers::pi * 1500.0 * static_cast<double>(fed + i) / config::FS);
        }
#if BENCH_PRIMED
        if (expect && k % 400 == 100) {  // every 8 s (prime_lock waits ~3.9 s for both header copies), a reply
            // expected 1 s on (Engine::expect_reply), in the first `expect` grids
            const std::int64_t at = fed + config::FS, tol = static_cast<std::int64_t>(0.15 * config::FS);
            rx.expect(std::vector<std::string_view>(grids.begin(), grids.begin() + std::min<std::size_t>(expect, grids.size())),
                      at - tol, at + tol, 0.0);
            ++windows;
        }
#endif
        const double t = now();
#if BENCH_CWID
        if (cwsense_on) (void)cw.feed(x);
#endif
        (void)rx.feed(x);
        ts.push_back(now() - t);
        fed += n;
    }
    // the feeds where an expected slot's prime_lock runs (~5.1 s after it is set: hi + both header copies), and
    // the rest (the same feeds without --expect: the baseline)
    double win_max = 0, rest_max = 0;
    const auto warm = static_cast<std::size_t>(LISTEN_WARMUP_S * 50);
    for (std::size_t k = warm; k < ts.size(); ++k)
        (k % 400 >= 330 && k % 400 <= 390 ? win_max : rest_max) = std::max(k % 400 >= 330 && k % 400 <= 390 ? win_max : rest_max, ts[k]);
    std::printf("  max feed: in the window feeds %.0f us, elsewhere %.0f us\n", 1e6 * win_max, 1e6 * rest_max);
    ts.erase(ts.begin(), ts.begin() + std::min(ts.size(), warm));  // the first 5 s
    double sum = 0;
    for (double v : ts) sum += v;
    std::sort(ts.begin(), ts.end());
    const auto q = [&](double p) { return 1e6 * ts[static_cast<std::size_t>(p * (ts.size() - 1))]; };
    if (qrm_db) std::printf("  qrm: a 1500 Hz carrier at %+.0f dB, %.0f s on / %.0f s off\n", *qrm_db, QRM_PERIOD_S, QRM_PERIOD_S);
    std::printf("listen %s%s%s%d: %.0f us per 20 ms feed (%.2f%% of a core), p50 %.0f p99 %.0f p99.9 %.0f max %.0f us over "
                "%zu feeds, %d windows\n",
                cpm_only ? "cpm only" : engine_rx ? "engine bands" : listen_bands.empty() ? "all bands" : listen_bands.c_str(), cwsense_on ? " +cwsense" : band_search ? " +band search" : "", expect ? " +expect " : "", expect,
                1e6 * sum / ts.size(), 100 * sum / (ts.size() * 0.02), q(0.5), q(0.99), q(0.999), 1e6 * ts.back(),
                ts.size(), windows);
}

// GearShifter::recommend on random observations (runs/cor_latency.py's, simplified): half under the CPM floor.
void shifter(int steps) {
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const auto modes = arq::allowed(2);
    arq::GearShifter g;
    double now_s = 0;
    std::vector<double> ts;
    for (int step = 0; step < steps; ++step) {
        const arq::Mode* m = modes[static_cast<std::size_t>(u(rng) * modes.size())];
        arq::Measured me;
        me.snr_est = step % 2 ? -12 + 8 * u(rng) : -8 + 33 * u(rng);
        me.spread_est = u(rng) < 0.5 ? 0.0 : 3 * u(rng);
        me.delay_est_ms = 4 * u(rng);
        const double bits[4] = {2, 4, 6, 8};
        for (int c = 0; c < 4; ++c) me.mi[c] = std::min(bits[c], std::log2(1 + std::pow(10, me.snr_est / 10)));
        now_s += 5;
        g.observe(me, m->name, now_s);
        g.observe_energy(-12 + 42 * u(rng), now_s);
        arq::StationView st;
        st.cap = 2;
        st.pending = u(rng) < 0.7;
        st.chat = u(rng) < 0.2;
        const double t = now();
        (void)g.recommend(st);
        ts.push_back(now() - t);
    }
    ts.erase(ts.begin(), ts.begin() + std::min<std::size_t>(ts.size(), 20));
    std::sort(ts.begin(), ts.end());
    const auto q = [&](double p) { return 1e3 * ts[static_cast<std::size_t>(p * (ts.size() - 1))]; };
    std::printf("recommend: median %.2f ms, p90 %.2f ms, max %.2f ms over %zu\n", q(0.5), q(0.9), 1e3 * ts.back(),
                ts.size());
    ts.clear();
    for (int step = 0; step < steps; ++step) {
        const arq::Mode* m = modes[static_cast<std::size_t>(u(rng) * modes.size())];
        const double bits[4] = {2, 4, 6, 8};
        auto make_mi = [&](double snr) {
            std::array<double, 4> mi{};
            for (int c = 0; c < 4; ++c) mi[c] = std::min(bits[c], std::log2(1 + std::pow(10, snr / 10)));
            return mi;
        };
        arq::Measured me;
        me.snr_est = step % 2 ? -12 + 8 * u(rng) : -8 + 33 * u(rng);
        me.spread_est = u(rng) < 0.5 ? 0.0 : 3 * u(rng);
        me.delay_est_ms = 4 * u(rng);
        me.mi = make_mi(me.snr_est);
        now_s += 5;
        g.observe(me, m->name, now_s);
        g.observe_energy(-12 + 42 * u(rng), now_s);
        std::array<std::array<double, 4>, 4> burst_mi{};
        for (auto& bmi : burst_mi) bmi = make_mi(me.snr_est - 4 + 8 * u(rng));
        arq::StationView st;
        st.cap = 2;
        st.pending = true;
        st.chat = false;
        st.rx_mode = std::string(m->name);
        st.harq.resize(arq::WINDOW - 1);
        const int cyc = arq::rv_cycle(*m);
        for (std::size_t j = 0; j < st.harq.size(); ++j) {
            const std::size_t n_tx = 1 + (j % 4);
            for (std::size_t r = 0; r < n_tx; ++r)
                st.harq[j].push_back({static_cast<int>(r % cyc), burst_mi[(j + r) % burst_mi.size()]});
        }
        const double t = now();
        (void)g.recommend(st);
        ts.push_back(now() - t);
    }
    ts.erase(ts.begin(), ts.begin() + std::min<std::size_t>(ts.size(), 20));
    std::sort(ts.begin(), ts.end());
    std::printf("recommend (63-seq harq): median %.2f ms, p90 %.2f ms, max %.2f ms over %zu\n", q(0.5), q(0.9),
                1e3 * ts.back(), ts.size());
}

}  // namespace

#if BENCH_CWID
void cwid_audio() {  // a long call at the slowest and default speeds, best of 5
    for (double wpm : {cwid::MIN_WPM, cwid::WPM}) {
        double best = 1e9;
        std::size_t n = 0;
        for (int k = 0; k < 5; ++k) {
            const double t = now();
            n = cwid::audio(cwid::id_text("VE3ABC/QRP"), wpm).size();
            best = std::min(best, now() - t);
        }
        std::printf("cwid audio %.0f wpm: %.2f ms for %.2f s of audio\n", wpm, 1e3 * best,
                    static_cast<double>(n) / config::FS);
    }
}
#endif

// --nod: nod::detect as the engine runs it after each of my bursts (ReplySlot's +-0.15 s window plus the nod
// and a symbol), on noise alone and on a nod at a few SNRs; median and worst ms of n runs per case.
void nod_bench(int n) {
    const auto fam = arq::nod::family({0x1234, 1, 3, 5});
    // DATA2G_NOD_BENCH_W: the window's half-width (s), ReplySlot.TOL_S by default
    const char* w_env = std::getenv("DATA2G_NOD_BENCH_W");
    const double half = w_env ? std::atof(w_env) : 0.15;
    const std::int64_t T = arq::nod::grid().T, lo = static_cast<std::int64_t>(0.05 * config::FS),
                       hi = lo + static_cast<std::int64_t>(2 * half * config::FS);
    const std::size_t len = static_cast<std::size_t>(hi + arq::nod::span() + T);
    std::mt19937_64 rng(7);
    std::normal_distribution<double> gauss;
    for (double sigma : {0.0, 0.5, 2.0, 4.0}) {  // 0: noise alone (unit), else a nod at unit RMS under sigma
        std::vector<double> ms;
        int hits = 0;
        for (int k = 0; k < n; ++k) {
            std::vector<double> x(len, 0.0);
            if (sigma > 0) {
                const auto w = arq::nod::waveform(fam[static_cast<std::size_t>(k % arq::nod::N_MEANINGS)]);
                const std::size_t at = static_cast<std::size_t>(lo + (hi - lo) / 2);
                for (std::size_t i = 0; i < w.size() && at + i < len; ++i) x[at + i] = w[i];
            }
            const double s = sigma > 0 ? sigma : 1.0;
            for (auto& v : x) v += s * gauss(rng);
            const double t = now();
            hits += arq::nod::detect(x, lo, hi, 2.0, fam).has_value();
            ms.push_back(1e3 * (now() - t));
        }
        std::sort(ms.begin(), ms.end());
        std::printf("nod detect %s: median %.2f ms, max %.2f ms, detected %d/%d\n",
                    sigma > 0 ? ("sigma " + std::to_string(sigma).substr(0, 3)).c_str() : "noise   ", ms[ms.size() / 2],
                    ms.back(), hits, n);
    }
}

// front::read_floor_head and read_narrow_head on noise, ms per read.
void header_bench(int n) {
    std::mt19937_64 rng(1);
    std::normal_distribution<double> noise;
    std::vector<double> x(static_cast<std::size_t>(front::narrow_head_samples()));
    const auto run = [&](const char* name, auto read) {
        std::vector<double> ms;
        double sink = read().score;  // (its tables built)
        for (int k = 0; k < n; ++k) {
            for (auto& v : x) v = noise(rng);
            const auto t0 = std::chrono::steady_clock::now();
            sink += read().score;
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("head %-7s p50 %.2f ms max %.2f ms over %d reads (%d threads, mean score %.2f)\n", name,
                    ms[ms.size() / 2], ms.back(), n, pool::threads(), sink / (n + 1));
    };
    run("floor", [&] { return front::read_floor_head(x, 0, std::nullopt, 0.0); });
    run("200 Hz", [&] { return front::read_narrow_head(x, 0, 0.0); });
    // an OFDM header's read (and its copies' places) at a given start, off noise; the baseband made outside the clock
    x.resize(static_cast<std::size_t>(3 * config::FS));
    for (const auto band : modem::SYNC_BANDS) {
        for (auto& v : x) v = noise(rng);
        const auto z = waveform::to_baseband(x);
        std::vector<double> ms;
        for (int k = 0; k < n; ++k) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto hd = modem::read_header(z, 1000 + 7 * (k % 200), band);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if (hd.p0 < 0) std::printf("?");  // (read kept)
        }
        std::sort(ms.begin(), ms.end());
        std::printf("ofdm header %-4s p50 %.3f ms max %.3f ms over %d reads (wiener %s)\n", std::string(band).c_str(),
                    ms[ms.size() / 2], ms.back(), n, modem::header_wiener() ? "on" : "off");
    }
}

int main(int argc, char** argv) {
    int threads = 4, reps = 3, shifter_n = 0;
    double listen_s = 0;
    bool cpm_only = false, cw = false;
    int expect = 0, nod_n = 0, header_n = 0;
    bool stream = false, early = true, cold = false;
    std::optional<double> dd_budget = arq::DD_BUDGET_S;
    std::vector<const char*> files;
    std::vector<std::tuple<std::string, int, double>> cpms;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "-h" || a == "--help") usage(0);
        else if (a == "--cpm" && i + 3 < argc) {
            cpms.emplace_back(argv[i + 1], std::atoi(argv[i + 2]), std::atof(argv[i + 3]));
            i += 3;
        }
        else if (a == "--threads" && more) threads = std::atoi(argv[++i]);
        else if (a == "--reps" && more) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--listen" && more) listen_s = std::atof(argv[++i]);
        else if (a == "--engine") engine_rx = true;
        else if (a == "--band-search") band_search = true;
        else if (a == "--sense") sense_on = true;
        else if (a == "--qrm" && more) qrm_db = std::atof(argv[++i]);
        else if (a == "--cpm-only") cpm_only = true;
        else if (a == "--bands" && more) listen_bands = argv[++i];
        else if (a == "--expect" && more) expect = std::atoi(argv[++i]);
        else if (a == "--primed") primed_on = true;
        else if (a == "--channel-estimator" && more) estimator = argv[++i];
        else if (a == "--cwid") cw = true;
        else if (a == "--stream") stream = true;
        else if (a == "--t-turn" && more) t_turn_s = std::atof(argv[++i]);
        else if (a == "--cold") cold = true;
        else if (a == "--no-early") early = false;
        else if (a == "--nod" && more) nod_n = std::max(1, std::atoi(argv[++i]));
        else if (a == "--headers" && more) header_n = std::max(1, std::atoi(argv[++i]));
        else if (a == "--no-cwsense") cwsense_on = false;
        else if (a == "--shifter" && more) shifter_n = std::atoi(argv[++i]);
        else if (a == "--dd-budget" && more) {
            const std::string v = argv[++i];
            dd_budget = v == "inf" ? std::nullopt : std::optional<double>(std::atof(v.c_str()));
        } else if (a[0] == '-') usage(2);
        else files.push_back(argv[i]);
    }
    pool::set_threads(threads);
#if BENCH_CWID
    if (cw) cwid_audio();
#endif
    if (nod_n > 0) nod_bench(nod_n);
    if (header_n > 0) header_bench(header_n);
    if ((cw || nod_n > 0 || header_n > 0) && listen_s <= 0 && shifter_n <= 0 && files.empty() && cpms.empty()) return 0;
    // the first 5 s of feeds are left out as warm-up: a shorter run would leave nothing to report
    if (listen_s > 0 && listen_s <= LISTEN_WARMUP_S) {
        std::fprintf(stderr, "--listen needs more than %.0f s (the first %.0f s are warm-up)\n", LISTEN_WARMUP_S, LISTEN_WARMUP_S);
        return 2;
    }
    if (listen_s > 0) listen(listen_s, cpm_only, expect);
    if (shifter_n > 0) shifter(shifter_n);
    if (listen_s > 0 || shifter_n > 0) return 0;
    if (files.empty() && cpms.empty()) usage(2);
    if (!cpms.empty())
        std::printf("%-16s %6s %5s %10s %10s %6s\n", "cpm burst", "sigma", "ok", "batch ms", "stream ms", "early");
    for (const auto& [mode, n_data, sigma] : cpms) {
        CpmRun bat, str;
        for (int k = 0; k < reps; ++k) {
            const CpmRun a = run_cpm(mode, n_data, sigma, false, dd_budget), c = run_cpm(mode, n_data, sigma, true, dd_budget);
            if (k == 0 || a.end < bat.end) bat = a;
            if (k == 0 || c.end < str.end) str = c;
        }
        std::printf("%-16s %6.2f %2d/%-2d %10.1f %10.1f %6d%s\n", mode.c_str(), sigma, str.ok, n_data, 1e3 * bat.end,
                    1e3 * str.end, str.early, bat.ok == str.ok ? "" : "  (batch decoded differently!)");
    }
    if (files.empty()) return 0;
    if (stream) {
        std::printf("%-44s %5s %8s %8s %6s %8s %8s %6s %6s\n", "burst (streamed, 20 ms feeds)", "ok", "end ms", "receive",
                    "mer", "during", "maxfeed", "tried", "looks");
        for (const char* path : files) {
            const Burst b = load(path);
            if (cpm::grid(b.band)) continue;  // OFDM only (CPM streams by --cpm)
            StreamRun best;
            for (int k = 0; k < reps; ++k) {
                const StreamRun r = run_stream(b, early, dd_budget);
                if (k == 0 || r.end < best.end) best = r;
            }
            std::printf("%-44s %2d/%-2zu %8.1f %8.1f %6.2f %8.1f %8.1f %6d %6d%s\n", b.name.c_str(), best.ok, b.payloads.size(),
                        1e3 * best.end, 1e3 * best.receive, 1e3 * best.mer, 1e3 * best.during, 1e3 * best.max_feed, best.early,
                        best.partials, best.heard ? "" : "  (not heard)");
        }
        return 0;
    }
    std::printf("%-44s %5s %7s %7s %8s %6s %8s %8s %6s %8s %4s %7s %7s\n", "burst", "ok", "acq", "refine", "receive",
                "soft", "prepare", "decode", "mer", "total", "dd", "plock", "primed");
    std::set<std::string> calibrated;
    for (const char* path : files) {
        const Burst b = load(path);
        Run best;
        // the pilot calibration, once a process per submode (its band and payload size): was once a file
        if (cold && calibrated.insert(b.band + "/" + std::to_string(b.payloads.empty() ? 0 : b.payloads.back().size())).second)
            run(b, dd_budget);
        for (int k = 0; k < reps; ++k) {
            if (cold) modem::sc_clear_weights();
            const Run r = run(b, dd_budget);
            if (k == 0 || r.total() < best.total()) best = r;
        }
        if (estimator != "off") std::printf("%s %.1f ms, ", estimator.c_str(), 1e3 * best.neural);
        std::printf("%-44s %2d/%-2zu %7.1f %7.1f %8.1f %6.1f %8.1f %8.1f %6.2f %8.1f %4d %7.1f %7.1f%s%s%s%s\n",
                    b.name.c_str(), best.ok, b.payloads.size(), 1e3 * best.acq, 1e3 * best.refine,
                    1e3 * best.receive, 1e3 * best.soft, 1e3 * best.prepare, 1e3 * best.decode, 1e3 * best.mer,
                    1e3 * best.total(), best.refines, 1e3 * best.plock, 1e3 * best.primed,
                    best.genie ? " genie" : "", best.plocked ? " plock" : "", best.pok ? " pok" : "",
                    best.lost ? " lost" : "");
    }
}
