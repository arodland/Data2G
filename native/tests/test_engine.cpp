// arq::Engine with no Python: two engines through a noisy channel in sync
// mode (a session, KISS, the recorder's files), the worker hearing a header
// while a decode is in flight, the worker's bounded queue (a stalled decode:
// blocks dropped, logged, the engine recovers), and two worker-mode engines
// in real time. Parity with data2g/arq/engine.py is tests/test_native_engine.py's
// (a C++ engine against a Python one) and the --native substitution's.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <complex>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <string>
#include <filesystem>
#include <fstream>
#include <random>
#include <cstdlib>
#include <vector>

#include "arq/engine.hpp"
#include "arq/sounding.hpp"
#include "constellation/constellation.hpp"
#include "cpm/cpm.hpp"
#include "front/front.hpp"
#include "modem/modem.hpp"
#include "check.hpp"

using namespace data2g;
using namespace data2g::arq;
using clk = std::chrono::steady_clock;

namespace {

// the engine's TX scale (arq/phy full_scale): HF, peak 1.0 (~unit RMS again x 2.2 after the clipper);
// FM, unit RMS over config::FM_TX_PEAK
constexpr double LINK_G = config::PROFILE == "hf" ? 2.2 : config::FM_TX_PEAK;

constexpr int BLOCK = config::FS / 10;
// Sanitizers slow everything several-fold: a longer watchdog.
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
constexpr bool TSAN = true;
#else
constexpr bool TSAN = false;
#endif

// Both engines step, each hearing the other's last block plus noise, until
// until() or `seconds` pass; paced: at real time.
bool link(Engine& a, Engine& b, double snr_db, double seconds, const std::function<bool()>& until, unsigned seed,
          bool paced = false) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, std::sqrt((config::FS / 2.0) / config::SNR_REF_BW_HZ / std::pow(10.0, snr_db / 10)));
    std::vector<double> ao(BLOCK, 0.0), bo(BLOCK, 0.0), x(BLOCK);
    const auto t0 = clk::now();
    for (int i = 0; i < static_cast<int>(seconds * 10); ++i) {
        for (int j = 0; j < BLOCK; ++j) x[j] = LINK_G * bo[j] + noise(rng);
        ao = a.step(x).audio;
        for (int j = 0; j < BLOCK; ++j) x[j] = LINK_G * ao[j] + noise(rng);
        bo = b.step(x).audio;
        if (until()) return true;
        if (paced) std::this_thread::sleep_until(t0 + std::chrono::milliseconds(100 * (i + 1)));
    }
    return false;
}

Bytes bytes(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    Bytes b(n);
    for (auto& v : b) v = static_cast<std::uint8_t>(rng() & 255);
    return b;
}

Bytes ui_frame(const std::string& info) {  // APRS <- W1AW, UI
    Bytes out;
    for (const auto& [c, last] : {std::pair{std::string("APRS"), false}, {std::string("W1AW"), true}}) {
        for (std::size_t i = 0; i < 6; ++i) out.push_back(static_cast<std::uint8_t>((i < c.size() ? c[i] : ' ') << 1));
        out.push_back(static_cast<std::uint8_t>(0x60 | last));
    }
    out.push_back(0x03);
    out.push_back(0xF0);
    out.insert(out.end(), info.begin(), info.end());
    return out;
}

bool both(Engine& a, Engine& b, SessionState s) { return a.session().state == s && b.session().state == s; }

void sync_session(const std::filesystem::path& dir) {
    check::current_step = "sync: session";
    EngineConfig ca;
    ca.seed = 1;
    ca.record_dir = dir.string();
    EngineConfig cb;
    cb.seed = 2;
    Engine a("w1aw", ca), b("K2XYZ", cb);
    check::equal(a.call(), std::string("W1AW"), "call upper-cased");
    int heard = 0, tallied = 0, whole = 0;
    b.set_on_burst([&](const BurstHeard& h) { heard += !h.lost; });
    b.set_on_decoded([&](int decoded, int failed) {
        ++tallied;
        whole += decoded > 0 && failed == 0;
    });
    b.listen();
    a.connect("K2XYZ", 2);
    check::is_true(link(a, b, 12, 60, [&] { return both(a, b, SessionState::CONNECTED); }, 0), "connected");
    const Bytes up = bytes(1500, 3), down = bytes(400, 4);
    a.session().write(up);
    b.session().write(down);
    Bytes got_a, got_b;
    check::is_true(link(a, b, 12, 240, [&] {
        const auto ra = a.session().read(), rb = b.session().read();
        got_a.insert(got_a.end(), ra.begin(), ra.end());
        got_b.insert(got_b.end(), rb.begin(), rb.end());
        return got_b.size() >= up.size() && got_a.size() >= down.size();
    }, 1), "data both ways");
    check::is_true(got_b == up && got_a == down, "data intact");
    check::is_true(heard > 0 && tallied == heard, "on_decoded once per heard burst");
    check::is_true(whole > 0, "a clean link's bursts decode whole");
    a.session().disconnect();
    check::is_true(link(a, b, 12, 60, [&] { return both(a, b, SessionState::CLOSED); }, 2), "closed");
    const auto ev = a.events();
    check::is_true(!ev.empty() && ev.front() == "CONNECTED K2XYZ" && ev.back().rfind("DISCONNECTED", 0) == 0, "events");

    check::current_step = "sync: recorder";
    std::ifstream log(dir / "events.jsonl");
    std::string line;
    int n_rx = 0, n_tx = 0, n = 0, lines = 0;
    while (std::getline(log, line)) {
        n_rx += line.rfind("{\"kind\": \"rx\"", 0) == 0;
        n_tx += line.rfind("{\"kind\": \"tx\"", 0) == 0;
        n += line.front() == '{' && line.back() == '}';
        ++lines;
    }
    check::is_true(n_rx > 0 && n_tx > 0, "rx and tx events");
    check::equal(n, lines, "one JSON object per line");
    std::ifstream rx(dir / "rx_00000.npz", std::ios::binary);
    char sig[4] = {};
    rx.read(sig, 4);
    check::is_true(std::string(sig, 4) == std::string("PK\x03\x04", 4), "rx_00000.npz is a zip");
    check::equal(static_cast<long long>(std::filesystem::file_size(dir / "audio_in.f16")),
                 static_cast<long long>(2 * a.n()), "audio_in.f16: every sample");
}

// An async recorder writes what a synchronous one does, in the same order, with nothing lost at flush() or
// at destruction.
void recorder_async(const std::filesystem::path& base) {
    check::current_step = "recorder: async";
    auto slurp = [](const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    auto drive = [](Recorder& r) {
        for (int i = 0; i < 300; ++i) {
            r.audio(std::vector<double>(BLOCK, 0.001 * (i % 50)));
            if (i % 6 == 0) r.event("tx", {{"t", json_num(0.1 * i)}, {"n", std::to_string(i)}});
        }
    };
    const auto sync_dir = base / "sync", async_dir = base / "async";
    {
        Recorder r(sync_dir.string(), "W1AW");
        drive(r);
    }
    {
        Recorder r(async_dir.string(), "W1AW", true);
        drive(r);
        r.flush();
        check::equal(static_cast<long long>(std::filesystem::file_size(async_dir / "audio_in.f16")),
                     static_cast<long long>(2 * 300 * BLOCK), "async: flush() leaves every sample on disk");
        r.event("tx", {{"t", "1.0"}});  // after the flush: the destructor must write it
    }
    check::is_true(slurp(sync_dir / "audio_in.f16") == slurp(async_dir / "audio_in.f16"), "async: audio bytes match");
    auto lines = [&](const std::filesystem::path& p) {  // all but the start event, whose wall clock differs
        std::vector<std::string> out;
        std::ifstream f(p);
        for (std::string l; std::getline(f, l);) out.push_back(l);
        out.erase(out.begin());
        return out;
    };
    const auto a = lines(sync_dir / "events.jsonl"), b = lines(async_dir / "events.jsonl");
    check::equal(b.size(), a.size() + 1, "async: events, plus the one after the flush");
    check::is_true(std::equal(a.begin(), a.end(), b.begin()), "async: events in order");
}

// Streaming TX (#412): with tx_prebuffer_s, PTT rises once that much is built; the blocks are the burst's
// audio as it is built, the same as a whole-first engine's burst.
void streamed_tx() {
    check::current_step = "streamed tx";
    const std::vector<double> silence(BLOCK, 0.0);
    const auto send = [&](double prebuffer) {
        EngineConfig c;
        c.seed = 3;
        c.tx_prebuffer_s = prebuffer;
        Engine e("W1AW", c);
        e.send_cq("W1AW", 2);
        std::vector<double> got;
        std::shared_ptr<const TxBuffer> whole;
        bool started = false, streams = false;
        for (int i = 0; i < 400 && !(started && !e.tx()); ++i) {
            const auto o = e.step(silence);
            if (o.tx_burst) {
                whole = o.tx_burst;
                started = true;
                streams = e.tx() && arq::tx_stream(*e.tx()->burst) != nullptr;  // this burst's path
                check::is_true(o.ptt, "PTT up with the burst's first block");
            }
            if (started) got.insert(got.end(), o.audio.begin(), o.audio.end());  // the last block's step drops PTT
        }
        check::is_true(whole != nullptr, "a transmission");
        check::is_true(whole->wait(whole->size(), std::chrono::seconds(10)), "built");
        got.resize(std::min(got.size(), whole->size()));
        check::is_true(got.size() == whole->size() && std::equal(got.begin(), got.end(), whole->view().begin()),
                       "the blocks are the burst's audio");
        return std::make_pair(std::vector<double>(whole->view().begin(), whole->view().end()), streams);
    };
    const auto [batch, ignored] = send(0.0);
    const auto [stream, streams] = send(0.2);
    if (check::hf_only("FM builds every burst whole (one fixed scale over its output RMS)"))
        check::is_true(streams, "the CQ burst takes the streaming path");
    check::equal(stream.size(), batch.size(), "the same length");
    double worst = 0.0;
    for (std::size_t i = 0; i < std::min(stream.size(), batch.size()); ++i) worst = std::max(worst, std::abs(stream[i] - batch[i]));
    check::is_true(worst < 1e-9, "the same audio as built whole (" + std::to_string(worst) + ")");
}

// The engine hands a front end the whole burst when a transmission starts, once, and says when an abort cut it.
void tx_burst_and_abort() {
    check::current_step = "tx burst and abort";
    const std::vector<double> silence(BLOCK, 0.0);
    {
        Engine e("W1AW");
        e.send_cq("W1AW", 2);
        int starts = 0, steps_on = 0;
        std::size_t whole = 0, got = 0;
        bool started = false, aborted_seen = false;
        for (int i = 0; i < 400 && !(started && !e.tx()); ++i) {
            const auto o = e.step(silence);
            if (o.tx_burst) {
                ++starts;
                whole = o.tx_burst->size();
                check::is_true(o.ptt, "the burst arrives with PTT up");
            }
            aborted_seen |= o.tx_abort;
            if (o.ptt || o.tx_burst) {
                started = true;
                ++steps_on;
            }
            if (started) got += o.audio.size();
        }
        check::equal(starts, 1, "tx_burst once per transmission");
        check::is_true(whole > 0 && got >= whole && got < whole + BLOCK, "the blocks add up to the burst");
        check::is_true(!aborted_seen, "no abort, no tx_abort");
        check::is_true(steps_on > 10, "it took several steps");
    }
    {
        Engine e("W1AW");
        e.send_cq("W1AW", 2);
        bool on = false;
        for (int i = 0; i < 100 && !on; ++i) on = e.step(silence).ptt;
        check::is_true(on, "transmitting");
        e.abort();
        const auto o = e.step(silence);
        check::is_true(!o.ptt && o.tx_abort, "abort: PTT down and tx_abort set");
        check::is_true(!e.step(silence).tx_abort, "tx_abort is reported once");
    }
}

void sync_kiss() {
    check::current_step = "sync: KISS";
    kisslink::KissLink ka, kb;
    EngineConfig ca, cb;
    ca.seed = 21;
    ca.kiss = &ka;
    cb.seed = 22;
    cb.kiss = &kb;
    Engine a("W1AW", ca), b("K2XYZ", cb);
    const Bytes ui = ui_frame("!beacon");
    ka.enqueue(ui);
    std::vector<kisslink::RxFrame> heard;
    check::is_true(link(a, b, 12, 30, [&] {
        for (auto& f : b.take_kiss_rx()) heard.push_back(std::move(f));
        return std::find(heard.begin(), heard.end(), kisslink::RxFrame{0, ui, 0}) != heard.end();
    }, 5), "a UI frame crosses");
}

// EngineConfig::noise_rule reaches each session's gear shifter; 0 turns it off.
void noise_rule_config() {
    check::current_step = "noise rule";
    const auto rule = [](double w) {
        EngineConfig c;
        c.noise_rule = w;
        Engine e("W1AW", c);
        return dynamic_cast<GearPolicy&>(*e.session().policy).shifter.noise_rule;
    };
    check::is_true(EngineConfig{}.noise_rule == NOISE_RULE && rule(NOISE_RULE) == std::optional(NOISE_RULE), "default");
    check::is_true(rule(0.4) == std::optional(0.4), "a weight");
    check::is_true(!rule(0.0), "0: off");
}

// DD's turnaround budget: my own t_turn (what I advertise; the peer's reply timers allow it) past the burst's
// end, less PTT, TX latency and the time since the block came in; the dd_budget_s cap; none outside a session.
// The time since the block is fixed at 0.05 s: a sanitizer build's steps take long enough to spend a real one.
class BudgetEngine : public Engine {
public:
    using Engine::Engine;
    using Engine::dd_budget;

protected:
    double since_block() const override { return 0.05; }
};

void turnaround_budget() {
    check::current_step = "turnaround budget";
    EngineConfig c;
    c.dd_budget_s = 5.0;
    BudgetEngine e("W1AW", c), b("K2XYZ", c);
    check::is_true(e.dd_budget(10.0, 10.3) == std::optional(5.0), "idle: the cap");
    b.listen();  // a new session: its t_turn after (a slow station's longer turnaround)
    b.session().t_turn = 2.0;
    e.connect("K2XYZ", 2);
    check::is_true(link(e, b, 12, 60, [&] { return both(e, b, SessionState::CONNECTED); }, 0), "connected");
    check::is_true(e.session().peer_turn() == 2.0 && b.session().peer_turn() == 1.0, "each times the other's t_turn");
    for (auto* s : {&e, &b}) {
        s->set_tx_latency(0.2);
        s->set_ptt_delay(0.1);
    }
    const double le = e.dd_budget(10.0, 10.3).value_or(-1);  // its own 1.0 - 0.3 - 0.2 - 0.1 - 0.05
    const double lb = b.dd_budget(10.0, 10.3).value_or(-1);  // its own 2.0 - 0.6 - 0.05
    check::is_true(std::abs(le - 0.35) < 1e-9, "what my own turn leaves");
    check::is_true(std::abs(lb - 1.35) < 1e-9, "a slow station's own turn");
    check::is_true(e.dd_budget(10.0, 12.0) == std::optional(0.0), "past the deadline: none");
    EngineConfig u;
    u.dd_budget_s = std::nullopt;
    BudgetEngine unlimited("W1AW", u);
    check::is_true(!unlimited.dd_budget(10.0, 10.3), "no limit (studies) stays none");
}

// The host's nods setting (--no-nods): the next session's stations, never one in progress.
void nods_setting() {
    check::current_step = "nods setting";
    Engine e("W1AW"), b("K2XYZ");
    check::is_true(e.nods() && e.session().nods, "default on");
    e.set_nods(false);
    check::is_true(!e.session().nods, "off: the idle session too");
    b.listen();
    e.connect("K2XYZ", 2);
    check::is_true(link(e, b, 12, 60, [&] { return both(e, b, SessionState::CONNECTED); }, 0), "connected");
    check::is_true(e.session().station && !e.session().station->nod && b.session().station->nod,
                   "its station sends and hears none; the peer's does");
    e.set_nods(true);
    check::is_true(!e.session().station->nod && !e.session().nods, "on mid-session: from the next one");
}

// The host's drop-fronts setting (--no-drop-fronts, Session::nofront: CAP_NOFRONT): as nods, the next session's.
void nofront_setting() {
    check::current_step = "nofront setting";
    Engine e("W1AW"), b("K2XYZ");
    check::is_true(e.nofront() && e.session().nofront, "default on");
    e.set_nofront(false);
    check::is_true(!e.session().nofront, "off: the idle session too");
    b.listen();
    e.connect("K2XYZ", 2);
    check::is_true(link(e, b, 12, 60, [&] { return both(e, b, SessionState::CONNECTED); }, 0), "connected");
    e.set_nofront(true);
    check::is_true(e.nofront() && !e.session().nofront, "on mid-session: from the next one");
}

// The host's single-carrier setting (--single-carrier, Session::single: CAP_SINGLE): as nods, the next session's.
void single_setting() {
    check::current_step = "single carrier setting";
    Engine e("W1AW");
    e.set_single(false);  // (whatever DATA2G_SINGLE_CARRIER says)
    check::is_true(!e.session().single && !(e.session().local_caps() & CAP_SINGLE) && e.accept().single_s == 0, "off");
    e.set_single(true);
    check::is_true(e.session().single && (e.session().local_caps() & CAP_SINGLE) && e.accept().single_s > 0, "on: the idle session too");
}

// The host's tx-const-env setting (--tx-const-env, Session::tx_const_env: REQ_TX_CONST_ENV, #211):
// default off, updates the idle session at once, mid-session change takes effect on the next session.
void tx_const_env_setting() {
    check::current_step = "tx_const_env setting";
    Engine e("W1AW"), b("K2XYZ");
    check::is_true(!e.tx_const_env() && !e.session().tx_const_env, "default off");
    e.set_tx_const_env(true);
    check::is_true(e.tx_const_env() && e.session().tx_const_env, "on: the idle session too");
    b.listen();
    e.connect("K2XYZ", 2);
    check::is_true(link(e, b, 12, 60, [&] { return both(e, b, SessionState::CONNECTED); }, 0), "connected");
    if (config::PROFILE != "fm") {
        check::is_true((b.session().peer_req & REQ_TX_CONST_ENV) != 0, "peer sees REQ_TX_CONST_ENV");
    }
    e.set_tx_const_env(false);
    check::is_true(!e.tx_const_env() && e.session().tx_const_env, "off mid-session: from the next one");
}

// Mid-burst BUSY sensing (--busy-sense / --no-busy-sense): default on, live toggle clears BUSY on the next block.
void busy_sense_setting() {
    check::current_step = "busy_sense setting";
    TxBurst burst;
    burst.submode = "qpsk-r1/2";
    const auto pb = static_cast<std::size_t>(payload_bytes(mode_at(burst.submode)));
    auto bytes = [](std::size_t n, unsigned seed) {
        Bytes out(n);
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<std::uint8_t>((seed * 131u + i * 17u) & 0xFFu);
        return out;
    };
    for (int i = 0; i < 8; ++i) burst.slots.push_back({{7, 0, i}, 0, bytes(pb, 40 + static_cast<unsigned>(i))});
    const auto full = tx_audio(burst);
    const std::size_t skip = static_cast<std::size_t>(2 * config::FS);
    std::vector<double> y(static_cast<std::size_t>(3 * config::FS), 0.0);
    y.insert(y.end(), full.begin() + static_cast<std::ptrdiff_t>(skip), full.end());
    y.resize(y.size() / BLOCK * BLOCK);
    std::mt19937 rng(99);
    std::normal_distribution<double> noise(0.0, 0.15);
    for (double& v : y) v += noise(rng);

    Engine e("W1AW", {});
    check::is_true(e.sense(), "default on");
    bool lit = false;
    std::size_t lit_at = 0;
    for (std::size_t i = 0; i + BLOCK <= y.size(); i += BLOCK) {
        e.step(std::span<const double>(y).subspan(i, BLOCK));
        if (e.channel_busy() && !e.busy()) {
            lit = true;
            lit_at = i + BLOCK;
            break;
        }
    }
    check::is_true(lit, "on: mid-burst audio lights channel_busy without a header");
    e.set_sense(false);
    check::is_true(!e.sense(), "sense() reflects off");
    if (lit && lit_at + BLOCK <= y.size()) {
        e.step(std::span<const double>(y).subspan(lit_at, BLOCK));
        check::is_true(!e.channel_busy(), "toggling off clears channel_busy on the next block");
    }

    Engine off("W1AW", {});
    off.set_sense(false);
    bool ever_lit = false;
    for (std::size_t i = 0; i + BLOCK <= y.size(); i += BLOCK) {
        off.step(std::span<const double>(y).subspan(i, BLOCK));
        if (off.channel_busy() && !off.busy()) ever_lit = true;
    }
    check::is_true(!ever_lit, "off from the start: never lights mid-burst channel_busy");
}

void units() {
    check::current_step = "units";
    check::equal(static_cast<int>(to_half(1.0)), 0x3C00, "half 1");
    check::equal(static_cast<int>(to_half(-2.0)), 0xC000, "half -2");
    check::equal(static_cast<int>(to_half(65504.0)), 0x7BFF, "half max");
    check::equal(static_cast<int>(to_half(65520.0)), 0x7C00, "half: rounds to inf");
    check::equal(static_cast<int>(to_half(std::ldexp(1.0, -24))), 1, "half least subnormal");
    check::equal(static_cast<int>(to_half(1.0 + std::ldexp(1.0, -11))), 0x3C00, "half: tie to even");
    check::equal(json_num(60.0), std::string("60.0"), "json 60.0");
    check::equal(json_num(1e-5), std::string("1e-05"), "json 1e-05");
    check::equal(json_str("a\"b"), std::string("\"a\\\"b\""), "json string");
}

// A burst decode that starts, then waits until released: one of any length, with no clock in it. Nothing
// but the test's hang limit ends the wait.
class HeldEngine : public Engine {
public:
    using Engine::Engine;
    ~HeldEngine() override {
        release();
        stop();
    }
    void release() {
        std::lock_guard lock(mu_);
        released_ = true;
        cv_.notify_all();
    }
    // Waits for a decode to start; false: none did in HANG_S.
    bool started() {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, HANG_S, [&] { return started_; });
    }
    // No decode got past the hold by itself.
    bool held() {
        std::lock_guard lock(mu_);
        return started_ && !released_ && !gave_up_;
    }

protected:
    void hear_burst(receiver::BurstEvent& ev, double t) override {
        {
            std::unique_lock lock(mu_);
            started_ = true;
            cv_.notify_all();
            if (!cv_.wait_for(lock, HANG_S, [&] { return released_; })) gave_up_ = true;
        }
        Engine::hear_burst(ev, t);
    }

private:
    static constexpr std::chrono::seconds HANG_S{300};  // only a broken engine waits this long (the watchdog's is 600)
    std::mutex mu_;
    std::condition_variable cv_;
    bool started_ = false, released_ = false, gave_up_ = false;
};

// Two bursts 0.1 s apart in noise.
std::vector<double> two_bursts() {
    auto burst = std::make_shared<TxBurst>();
    burst->submode = "qpsk-r1/5";
    const auto pb = static_cast<std::size_t>(payload_bytes(mode_at(burst->submode)));
    for (int i = 0; i < 2; ++i) burst->slots.push_back({ctl_mask(0, i, 0), 0, bytes(pb, 7 + i)});
    const auto x = tx_audio(*burst);
    std::vector<double> y(2 * config::FS, 0.0);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), config::FS / 10, 0.0);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), 3 * config::FS, 0.0);
    std::mt19937 rng(9);
    std::normal_distribution<double> noise(0.0, 0.05);
    for (double& v : y) v += noise(rng);
    return y;
}

// The block in which BUSY rises for the second burst (-1: never), fed as fast as step() takes it. fed(i)
// runs after each block before that.
template <typename Fed>
int second_header(Engine& e, const std::vector<double>& y, Fed fed) {
    int edges = 0;
    bool was = false;
    for (std::size_t i = 0; (i + 1) * BLOCK <= y.size(); ++i) {
        e.step(std::span<const double>(y).subspan(i * BLOCK, BLOCK));
        const bool busy = e.busy();
        if (busy && !was && ++edges == 2) return static_cast<int>(i);
        was = busy;
        fed(static_cast<int>(i));
    }
    return -1;
}

// With the worker, a decode in flight holds up nothing: the next burst's header is heard in the block it is in.
void worker_hears_during_a_decode() {
    check::current_step = "worker: a header during a decode";
    const auto y = two_bursts();
    Engine ref("W1AW");
    int heard = 0, decode_at = -1;  // the block whose step() decoded the first burst
    ref.set_on_burst([&](const BurstHeard&) { ++heard; });
    const int want = second_header(ref, y, [&](int i) {
        if (heard && decode_at < 0) decode_at = i;
    });
    check::is_true(decode_at >= 0 && decode_at < want, "the second header comes after the first decode starts");
    EngineConfig c;
    c.worker = true;
    c.max_backlog_s = 2.0 * static_cast<double>(y.size()) / config::FS;  // fed flat out: none dropped
    HeldEngine e("W1AW", c);
    bool started = false;
    const int got = second_header(e, y, [&](int i) {
        if (i == decode_at) started = e.started();
    });
    check::is_true(started, "the first decode started");
    check::is_true(e.held(), "and was still in flight at the second header");
    check::equal(got, want, "heard in its own block");
}

// A burst decode that hangs until released (a stalled worker).
class StallEngine : public Engine {
public:
    using Engine::Engine;
    ~StallEngine() override {
        open = true;
        stop();
    }
    std::atomic<bool> open{false};

protected:
    void hear_burst(receiver::BurstEvent& ev, double t) override {
        while (!open) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        Engine::hear_burst(ev, t);
    }
};

void worker_backlog() {
    check::current_step = "worker: bounded queue";
    std::mutex log_mu;
    std::vector<std::string> warnings;
    set_log_sink({[](const char*, int level) { return level >= 30; },
                  [&](const char* name, int, const std::string& msg) {
                      std::lock_guard lock(log_mu);
                      if (std::string(name) == "data2g.engine") warnings.push_back(msg);
                  }});
    auto burst = std::make_shared<TxBurst>();
    burst->submode = "qpsk-r1/5";
    const auto pb = static_cast<std::size_t>(payload_bytes(mode_at(burst->submode)));
    for (int i = 0; i < 2; ++i) burst->slots.push_back({ctl_mask(0, i, 0), 0, bytes(pb, 7 + i)});
    const auto x = tx_audio(*burst);
    // burst, 6 s with the decode stalled, release, 1 s, burst, 3 s
    std::vector<double> y(2 * config::FS, 0.0);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), 6 * config::FS, 0.0);
    const std::size_t release = y.size() / BLOCK;
    y.insert(y.end(), config::FS, 0.0);
    y.insert(y.end(), x.begin(), x.end());
    y.insert(y.end(), 3 * config::FS, 0.0);
    y.resize(y.size() / BLOCK * BLOCK);
    std::mt19937 rng(10);
    std::normal_distribution<double> noise(0.0, 0.05);
    for (double& v : y) v += noise(rng);

    EngineConfig c;
    c.worker = true;
    c.max_backlog_s = 2.0;
    StallEngine e("W1AW", c);
    std::atomic<int> processed{0}, heard{0}, decoded{0};
    std::atomic<std::int64_t> n_seen{0};
    e.set_after_block([&](bool) {
        n_seen = e.n();
        ++processed;
    });
    e.set_on_burst([&](const BurstHeard& b) {
        ++heard;
        decoded += !b.lost;
    });
    const std::size_t steps = y.size() / BLOCK;
    for (std::size_t i = 0; i < steps; ++i) {
        if (i == release) {
            check::is_true(e.decode_dropped() > 0, "stalled: blocks dropped");
            e.open = true;
            // let the worker drain what it holds before more audio comes
            const auto t0 = clk::now();
            while (processed < static_cast<int>(i - e.decode_dropped() / BLOCK) && clk::now() - t0 < std::chrono::seconds(60))
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (i > release) {
            // after it, no faster than the worker keeps up (real audio comes at 1x): fed flat out, a slow
            // runner's worker (macOS arm64, FM's 16 kHz) fell past the 2 s bound again and lost the 2nd burst
            const auto t0 = clk::now();
            const int ahead = config::FS / BLOCK;  // 1 s of blocks, under the bound
            while (processed + ahead < static_cast<int>(i - e.decode_dropped() / BLOCK) && clk::now() - t0 < std::chrono::seconds(60))
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        e.step(std::span<const double>(y).subspan(i * BLOCK, BLOCK));
    }
    const double dropped_s = static_cast<double>(e.decode_dropped()) / config::FS;
    std::printf("stalled decode, 2 s bound: %.1f s dropped\n", dropped_s);
    check::equal(e.decode_dropped() % BLOCK, std::uint64_t{0}, "whole blocks dropped");
    check::is_true(dropped_s > 2.0 && dropped_s < 6.0, "dropped what was past the bound");
    {
        std::lock_guard lock(log_mu);
        check::equal(warnings.size(), std::size_t{1}, "one warning per episode");
        const std::string want = format("%.1f s of audio dropped", dropped_s);
        check::is_true(!warnings.empty() && warnings[0].find(want) != std::string::npos, "the warning says how much: " + want);
    }
    check::equal(heard.load(), 2, "both bursts heard");
    check::equal(decoded.load(), 2, "the burst after the hole decoded");
    check::equal(n_seen.load(), static_cast<std::int64_t>(y.size()), "dropped time still passed on the session stage");
    set_log_sink({});
}

void worker_session() {
    check::current_step = "worker: real-time session";
    EngineConfig ca, cb;
    ca.seed = 31;
    ca.worker = cb.worker = true;
    cb.seed = 32;
    Engine a("W1AW", ca), b("K2XYZ", cb);
    // the session is the worker's: watched from after_block, driven by post()
    std::atomic<int> sa{0}, sb{0};
    std::mutex mu;
    Bytes got;
    a.set_after_block([&](bool) { sa = static_cast<int>(a.session().state); });
    b.set_after_block([&](bool) {
        sb = static_cast<int>(b.session().state);
        const auto r = b.session().read();
        std::lock_guard lock(mu);
        got.insert(got.end(), r.begin(), r.end());
    });
    b.post([&] { b.listen(); });
    a.post([&] { a.connect("K2XYZ", 2); });
    const int up = static_cast<int>(SessionState::CONNECTED);
    check::is_true(link(a, b, 15, 60, [&] { return sa == up && sb == up; }, 11, true), "worker: connected");
    const Bytes data = bytes(300, 12);
    a.post([&] { a.session().write(data); });
    check::is_true(link(a, b, 15, 60, [&] {
        std::lock_guard lock(mu);
        return got.size() >= data.size();
    }, 12, true), "worker: data arrives");
    std::lock_guard lock(mu);
    check::is_true(got == data, "worker: data intact");
}

// The live view (set_preview): a burst's symbols handed on block by block as it arrives, all of
// them by its end. OFDM: each frame equalized on its own, close to the points on a clean channel;
// CPM: the same tone shares the decode reads. Off: no previews.
void live_preview() {
    // FM's engine listens for no CPM grid (no CPM modes, plan Q2)
    const std::vector<const char*> names =
        config::PROFILE == "fm" ? std::vector<const char*>{"qpsk-r1/5"} : std::vector<const char*>{"qpsk-r1/5", "fsk8r50-r1/2", "sc24-16-r3/4"};
    for (const char* name : names) {
        check::current_step = "live preview";
        TxBurst burst;
        burst.submode = name;
        const auto pb = static_cast<std::size_t>(payload_bytes(mode_at(name)));
        const bool is_cpm = mode_at(name).is_cpm();
        const bool is_single = std::string_view(name).starts_with("sc24");
        const int slots = is_cpm ? 2 : is_single ? 24 : 4;  // fsk8r50 x4 is 29 s
        // a CPM burst leads with its control codeword (phy's tx_audio): two data slots were sent as
        // control + data, the header claimed one codeword fewer, and the unclaimed 3 s of tones
        // read as an n4 header (score 0.30, CRC-6 passing by chance at protocol 14)
        if (is_cpm)
            burst.slots.push_back({ctl_mask(0, 0, 7), 0, bytes(static_cast<std::size_t>(ctl_payload_bytes(mode_at(name))), 20)});
        for (int i = is_cpm; i < slots; ++i) burst.slots.push_back({{7, 0, i}, 0, bytes(pb, 20 + static_cast<unsigned>(i))});
        const auto x = tx_audio(burst);
        std::vector<double> y(config::FS, 0.0);
        y.insert(y.end(), x.begin(), x.end());
        y.insert(y.end(), 6 * config::FS, 0.0);  // 2 s was too short for the CPM burst to be heard, preview or not
        y.resize(y.size() / BLOCK * BLOCK);
        std::mt19937 rng(21);
        std::normal_distribution<double> noise(0.0, 0.02);
        for (double& v : y) v += noise(rng);

        for (const bool on : {true, false}) {
            Engine e("W1AW", {});
            e.set_single(true);
            e.set_preview(on);
            int previews = 0, before = 0;
            BurstPreview last;
            std::optional<BurstHeard> heard;
            e.set_on_preview([&](const BurstPreview& p) {
                ++previews;
                last = p;
            });
            e.set_on_burst([&](const BurstHeard& b) {
                if (!heard) before = previews;
                heard = b;
            });
            const auto t0 = clk::now();
            for (std::size_t i = 0; i < y.size() / BLOCK; ++i) e.step(std::span<const double>(y).subspan(i * BLOCK, BLOCK));
            std::printf("%s, preview %s: %.0f ms for %.1f s of audio\n", name, on ? "on" : "off",
                        std::chrono::duration<double, std::milli>(clk::now() - t0).count(), static_cast<double>(y.size()) / config::FS);
            check::is_true(heard && !heard->lost, std::string(name) + " heard");
            if (!on) {
                check::equal(previews, 0, "off: no previews");
                continue;
            }
            check::is_true(before >= 3, "several previews before the burst was decoded: " + std::to_string(before));
            check::equal(last.submode, std::string(name), "the preview's mode");
            if (!heard || heard->lost) continue;
            if (heard->heard.ofdm) {
                const auto final_iq = modem::equalized(*heard->heard.ofdm);
                check::equal(last.iq.size(), final_iq.size(), "every data symbol previewed");
                const auto* c = constellation::find(last.ofdm->constellation);
                std::size_t near = 0;
                for (const auto& z : last.iq) {
                    double d = 1e9;
                    for (const auto& q : c->points) d = std::min(d, std::abs(z - q));
                    near += d < 0.5;
                }
                check::is_true(near > last.iq.size() * 9 / 10, "previewed symbols land on the constellation");
            } else if (const auto& single = heard->heard.single) {  // its last blocks are looked at once it is over
                const auto x_all = single->turbo.x();
                check::is_true(last.single && last.iq.size() > x_all.size() / 2 && last.iq.size() <= x_all.size(), "most data symbols previewed");
                bool same = true;
                for (std::size_t i = 0; i < std::min(last.iq.size(), x_all.size()); ++i) same &= last.iq[i] == modem::cd(x_all[i]);
                check::is_true(same, "the first look's own symbols, in order");
            } else {
                const auto final_shares = cpm::shares(heard->heard.cpm->E);
                check::equal(last.shares.rows, final_shares.rows, "every data symbol previewed");
                double worst = 0;
                for (std::size_t i = 0; i < std::min(last.shares.data.size(), final_shares.data.size()); ++i)
                    worst = std::max(worst, std::abs(last.shares.data[i] - final_shares.data[i]));
                check::is_true(last.shares.cols == final_shares.cols && worst < 1e-9, "the decode's tone shares");
            }
        }
        // a reset mid-burst (our abort, a TX's end) lets the lock go with no burst event: the
        // preview says so, or a live view waits for an on_burst that never comes
        Engine e("W1AW", {});
        e.set_single(true);
        e.set_preview(true);
        int previews = 0, dropped = 0;
        e.set_on_preview([&](const BurstPreview& p) { ++(p.dropped ? dropped : previews); });
        const std::size_t half = (config::FS + x.size() / 2) / BLOCK;
        for (std::size_t i = 0; i < half; ++i) e.step(std::span<const double>(y).subspan(i * BLOCK, BLOCK));
        check::is_true(previews > 0, std::string(name) + ": previewed before the reset");
        e.abort();
        check::equal(dropped, 1, std::string(name) + ": reset mid-burst, the preview dropped");
    }
}

}  // namespace

// A 200 Hz head of a mode nobody knows states 12 s (#507): BUSY to its end from the receiver stage, and the queued
// KISS burst waits it out past its 3 s busy limit, on the worker.
void worker_stated_hold() {
    check::current_step = "worker: a stated hold";
    const auto index = static_cast<int>(std::find_if(front::HOLD_S.begin(), front::HOLD_S.end(), [](double s) { return s >= 12.0; })
                                        - front::HOLD_S.begin());
    const auto sym = front::narrow_head_symbols(front::FloorHeader::of((9 << 6) | index));
    const auto x = cpm::tones(front::floor_grid(), std::vector<int>(sym.begin(), sym.end()), 0.0, front::NARROW_OFFSET_HZ);
    const auto end = 2 * config::FS + static_cast<std::size_t>(front::HOLD_S[static_cast<std::size_t>(index)] * config::FS);
    std::vector<double> y(2 * config::FS, 0.0);
    y.insert(y.end(), x.begin(), x.end());
    y.resize(end + 10 * config::FS, 0.0);
    std::mt19937 rng(11);
    std::normal_distribution<double> noise(0.0, 1.0);
    for (double& v : y) v += noise(rng);
    kisslink::KissLink link;
    link.busy_limit_s = 3.0;
    link.persist = 255;
    EngineConfig c;
    c.worker = true;
    c.max_backlog_s = 2.0 * static_cast<double>(y.size()) / config::FS;  // fed flat out: none dropped
    c.kiss = &link;
    Engine e("W1AW", c);
    // the worker's: blocks done, and the audio heard when it first keyed, in its own samples
    std::mutex mu;
    std::condition_variable cv;
    std::size_t done = 0;
    std::int64_t first = 0;
    e.set_after_block([&](bool ptt) {
        std::lock_guard lock(mu);
        ++done;
        if (ptt && !first) first = e.n();
        cv.notify_all();
    });
    bool held = true, over = true;
    for (std::size_t i = 0; i + BLOCK <= y.size(); i += BLOCK) {
        const std::size_t at = i + BLOCK;
        if (at == 6 * static_cast<std::size_t>(config::FS)) e.post([&] { link.enqueue(bytes(20, 3)); });
        e.step(std::span<const double>(y).subspan(i, BLOCK));
        if (at > 5 * static_cast<std::size_t>(config::FS) && at < end) held = held && e.channel_busy();
        if (at > end + BLOCK) over = over && !e.channel_busy();
    }
    {
        std::unique_lock lock(mu);  // (only a hang waits this long)
        check::is_true(cv.wait_for(lock, std::chrono::seconds(300), [&] { return done == y.size() / BLOCK; }), "all of it processed");
    }
    e.stop();
    check::is_true(held, "BUSY to the end it states");
    check::is_true(over, "and no longer");
    check::is_true(first >= static_cast<std::int64_t>(end), "the KISS burst goes, and not under it");
}

// The live sounding: the whole sequence on one PTT, turned down rather than queued, cancelled without
// touching the session.
void sounding_tx() {
    check::current_step = "sounding";
    const std::vector<double> silence(BLOCK, 0.0);
    const auto refusal = [](Engine& e) -> std::string {
        try {
            e.send_sounding("W1AW", "wide", 2, false);
        } catch (const std::runtime_error& ex) {
            return ex.what();
        }
        return "";
    };
    {
        Engine e("W1AW");
        e.cw_id = "add";
        e.listen();
        e.step(silence);
        check::equal(refusal(e), std::string(), "an idle station sends");
        check::equal(refusal(e), std::string(), "asked again while on air: nothing");
        auto o = e.step(silence);
        check::is_true(o.ptt && o.tx_burst && e.sounding(), "keyed on the next block");
        const std::size_t total = sounding::samples("W1AW", "wide") + static_cast<std::size_t>(e.ptt_delay());
        check::is_true(o.tx_burst && o.tx_burst->size() == total, "the whole sequence, after the PTT delay");
        int steps = 1;
        bool restarted = false;
        while (o.ptt && steps < 10000) {
            o = e.step(silence);
            restarted |= o.tx_burst != nullptr;
            ++steps;
        }
        check::is_true(!restarted && steps == static_cast<int>((total + BLOCK - 1) / BLOCK), "one PTT, start to end");
        check::is_true(!e.sounding() && e.session().state == SessionState::LISTEN, "then listening as before");
    }
    {
        Engine e("W1AW");
        e.listen();
        e.step(silence);
        e.send_sounding("W1AW", "narrow", 2, true);
        for (int i = 0; i < 5; ++i) e.step(silence);
        e.connect("W2AW", 2);  // an application calls meanwhile
        e.cancel_sounding();
        auto o = e.step(silence);
        check::is_true(o.tx_abort && !e.sounding(), "cancel: off the air at once");
        check::is_true(e.session().state == SessionState::CONNECTING, "the call goes on");
        for (int i = 0; i < 50 && !o.ptt; ++i) o = e.step(silence);
        check::is_true(o.ptt, "and gets its turn");
        check::equal(refusal(e), std::string("the modem is transmitting"), "no sounding over a burst of ours");
        e.cancel_sounding();
        check::is_true(e.step(silence).ptt, "cancel leaves other bursts alone");
        while (o.ptt) o = e.step(silence);
        check::equal(refusal(e), std::string("a session is under way"), "nor in a session");
    }
    {  // unkeyed between bursts: each ID and burst handed over whole, on the sequence's own times
        Engine e("W1AW");
        e.step(silence);
        e.send_sounding("W1AW", "wide", 1, true);
        const auto sounds = sounding::sounds("W1AW", "wide", 1);
        const auto delay = static_cast<std::size_t>(e.ptt_delay());
        std::size_t pos = 0, seen = 0, last = 0;
        bool timed = true, apart = true;
        for (auto o = e.step(silence); o.ptt; o = e.step(silence), pos += BLOCK) {
            if (!o.tx_burst) continue;
            timed &= seen < sounds.size() && o.tx_from == pos && o.tx_from <= sounds[seen].first &&
                     sounds[seen].first < pos + BLOCK && o.tx_to == sounds[seen].second + delay;
            apart &= !seen || static_cast<double>(o.tx_from - last) > 0.8 * config::FS;
            last = o.tx_to;
            ++seen;
        }
        check::equal(seen, sounds.size(), "a key-up for every ID and burst");
        check::is_true(timed, "each from the block its PTT delay starts in, to its end");
        check::is_true(apart, "most of a second unkeyed between them");
    }
    {
        Engine e("W1AW"), far("W2AW");
        far.send_cq("W2AW", 2);
        std::mt19937 rng(1);
        std::normal_distribution<double> noise(0.0, 0.01);
        for (int i = 0; i < 100 && !e.channel_busy(); ++i) {
            auto x = far.step(silence).audio;
            for (double& v : x) v += noise(rng);
            e.step(x);
        }
        check::equal(refusal(e), std::string("the frequency is in use"), "nor over a burst heard");
        check::is_true(!e.step(silence).ptt, "nothing is queued for later");
    }
}

int main() {
    check::report_crashes_instead_of_prompting();
    check::Watchdog dog(TSAN ? 1800 : 600, "test_engine");
    const auto dir = std::filesystem::temp_directory_path() / ("data2g_test_engine_" + std::to_string(clk::now().time_since_epoch().count()));
    units();
    recorder_async(dir / "rec");
    tx_burst_and_abort();
    streamed_tx();
    if constexpr (config::PROFILE == "hf") sounding_tx();
    noise_rule_config();
    nods_setting();
    if (config::PROFILE == "hf") single_setting();
    nofront_setting();
    tx_const_env_setting();
    busy_sense_setting();
    turnaround_budget();
    sync_session(dir);
    sync_kiss();
    worker_hears_during_a_decode();
    worker_backlog();
    if (front::enabled()) worker_stated_hold();
    worker_session();
    live_preview();
    std::filesystem::remove_all(dir);
    return check::report("test_engine");
}
