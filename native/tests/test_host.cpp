// host::Host with no Python, over two C++ engines (GearPolicy, so BUFFER's
// credit comes from the C++ shifter): command replies, a session driven by
// VARA commands, data both ways, notifications, IAMALIVE. Parity with
// host.py is tests/test_native_host.py's.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>

#include "check.hpp"
#include "arq/modes.hpp"
#include "host/host.hpp"

using namespace data2g;
using arq::Engine;

namespace {

// the engine's TX scale (arq/phy full_scale): HF, peak 1.0 (~unit RMS again x 2.2 after the clipper);
// FM, unit RMS over config::FM_TX_PEAK
constexpr double LINK_G = config::PROFILE == "hf" ? 2.2 : config::FM_TX_PEAK;

constexpr int BLOCK = config::FS / 10;

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

struct Pair {
    Engine ea, eb;
    host::Host a, b;
    std::vector<std::string> seen_a, seen_b;
    std::mt19937 rng{1};
    std::vector<double> ao = std::vector<double>(BLOCK), bo = std::vector<double>(BLOCK);

    Pair(arq::EngineConfig ca, arq::EngineConfig cb) : ea("NOCALL", ca), eb("NOCALL", cb), a(ea), b(eb) {}

    // Both step through a 12 dB channel; each host's after_step, as the app does.
    bool run(double seconds, const std::function<bool()>& until) {
        std::normal_distribution<double> noise(0.0, std::sqrt((config::FS / 2.0) / config::SNR_REF_BW_HZ / std::pow(10.0, 1.2)));
        std::vector<double> x(BLOCK);
        for (int i = 0; i < static_cast<int>(seconds * 10); ++i) {
            for (int j = 0; j < BLOCK; ++j) x[j] = LINK_G * bo[j] + noise(rng);
            auto oa = ea.step(x);
            a.after_step(oa.ptt);
            ao = oa.audio;
            for (int j = 0; j < BLOCK; ++j) x[j] = LINK_G * ao[j] + noise(rng);
            auto ob = eb.step(x);
            b.after_step(ob.ptt);
            bo = ob.audio;
            take();
            if (until()) return true;
        }
        return false;
    }
    void take() {
        seen_a.insert(seen_a.end(), a.out_cmd.begin(), a.out_cmd.end());
        seen_b.insert(seen_b.end(), b.out_cmd.begin(), b.out_cmd.end());
        a.out_cmd.clear();
        b.out_cmd.clear();
    }
};

arq::EngineConfig seeded(std::uint64_t s) {
    arq::EngineConfig c;
    c.seed = s;
    return c;
}

void commands() {
    check::current_step = "commands";
    Engine e("NOCALL", seeded(3));
    host::Host h(e);
    for (const char* line : {"VERSION", "mycall k2xyz K2XYZ-1", "LISTEN CQ", "LISTEN on", "BW1200", "CHAT OFF", "PUBLIC ON",
                             "FOO", "   ", "LISTEN", "CQFRAME K2XYZ 9999", "CONNECT W1AW"})
        h.command(line);
    const std::vector<std::string> want = {"VERSION Data2G " DATA2G_VERSION, "OK", "REGISTERED K2XYZ", "REGISTERED K2XYZ-1", "OK", "OK", "OK",
                                           "OK", "OK", "WRONG", "WRONG", "WRONG", "WRONG"};
    check::is_true(h.out_cmd == want, "replies");
    check::equal(e.call(), std::string("K2XYZ"), "MYCALL: first call");
    check::is_true(e.aliases() == std::vector<std::string>{"K2XYZ-1"}, "MYCALL: aliases");
    check::is_true(h.listening && e.session().state == arq::SessionState::LISTEN, "listening");
    check::equal(h.cap, 1, "BW1200");
    check::equal(e.session().cap, 1, "BW1200: the listening session's too");
    h.out_cmd.clear();
    h.command("ABORT");
    check::is_true(h.out_cmd == std::vector<std::string>{"DISCONNECTED", "OK"}, "ABORT");
    check::is_true(e.session().state == arq::SessionState::LISTEN, "ABORT keeps listening");
    h.client_gone();
    check::is_true(!h.listening && e.session().state != arq::SessionState::LISTEN, "client gone: no longer listening");

    int alive = 0;
    h.out_cmd.clear();
    for (int i = 0; i < static_cast<int>(2.5 * host::ALIVE_S * 10); ++i) {
        e.step(std::vector<double>(BLOCK, 0.0));
        h.after_step(false);
        alive += static_cast<int>(std::count(h.out_cmd.begin(), h.out_cmd.end(), "IAMALIVE"));
        h.out_cmd.clear();
    }
    check::equal(alive, 2, "IAMALIVE every 60 s");
}

void session() {
    check::current_step = "session";
    Pair p(seeded(11), seeded(12));
    for (const char* line : {"MYCALL K2XYZ", "LISTEN ON"}) p.b.command(line);
    p.a.command("CONNECT W1AW K2XYZ");
    p.take();
    check::is_true(p.run(60, [&] { return has(p.seen_a, ("CONNECTED W1AW K2XYZ " + arq::bw_name(2))) && has(p.seen_b, ("CONNECTED W1AW K2XYZ " + arq::bw_name(2))); }),
                   "CONNECTED on both");
    check::is_true(has(p.seen_a, "PTT ON") && has(p.seen_b, "BUSY ON"), "PTT and BUSY");
    check::is_true(std::any_of(p.seen_a.begin(), p.seen_a.end(), [](const std::string& s) { return s.starts_with("MODE "); }), "MODE");
    std::mt19937 rng(5);
    arq::Bytes up(3000);
    for (auto& v : up) v = static_cast<std::uint8_t>(rng());
    const arq::Bytes down = {'h', 'e', 'l', 'l', 'o'};
    p.seen_a.clear();
    p.a.data_in(up);
    p.b.data_in(down);
    check::is_true(p.run(120, [&] { return p.b.out_data.size() >= up.size() && p.a.out_data.size() >= down.size(); }), "data both ways");
    check::is_true(p.b.out_data == up && p.a.out_data == down, "data intact");
    // BUFFER: nonzero while the 3000 bytes were queued, 0 once acked
    std::vector<long> buffers;
    for (const auto& s : p.seen_a)
        if (s.starts_with("BUFFER ")) buffers.push_back(std::stol(s.substr(7)));
    check::is_true(!buffers.empty() && buffers.front() > 0, "BUFFER while queued");
    p.run(10, [&] { return has(p.seen_a, "BUFFER 0"); });
    check::is_true(has(p.seen_a, "BUFFER 0"), "BUFFER 0 once acked");
    p.a.command("DISCONNECT");
    check::is_true(p.run(60, [&] { return has(p.seen_a, "DISCONNECTED") && has(p.seen_b, "DISCONNECTED"); }), "DISCONNECTED on both");
    check::is_true(p.eb.session().state == arq::SessionState::LISTEN, "the callee listens again");
}

void accept() {
    check::current_step = "accept";
    check::is_true(!host::parse_addr("8301") && !host::parse_addr(":x") && !host::parse_addr(":0") && !host::parse_addr(":70000"),
                   "bad addresses");
    const auto local = host::parse_addr(":8400"), named = host::parse_addr("[::1]:22");
    check::is_true(local && local->host == "127.0.0.1" && local->port == 8400, ":port is localhost");
    check::is_true(named && named->host == "::1" && named->port == 22, "[host]:port");
    const auto from = host::parse_addr(":8400", "192.0.2.7");
    check::is_true(from && from->host == "192.0.2.7", ":port is the command client's host");

    Pair p(seeded(21), seeded(22));
    std::vector<int> dialed;
    bool up = false;
    p.b.dial = [&](const host::Addr& a) {
        dialed.push_back(a.port);
        return up;
    };
    for (const char* line : {"MYCALL K2XYZ", "ACCEPT :8400"}) p.b.command(line);
    check::is_true(p.b.listening && p.eb.session().state == arq::SessionState::LISTEN, "ACCEPT listens");
    p.a.command("CONNECT W1AW K2XYZ");
    p.take();
    check::is_true(p.run(60, [&] { return has(p.seen_a, "DISCONNECTED"); }), "no connection: refused");
    check::equal(p.ea.session().close_reason, std::string("REFUSED"), "the NAK's reason");
    check::is_true(dialed == std::vector<int>{8400} && !has(p.seen_b, ("CONNECTED W1AW K2XYZ " + arq::bw_name(2))), "dialed once, never connected");
    up = true;
    p.a.command("CONNECT W1AW K2XYZ");
    check::is_true(p.run(60, [&] { return has(p.seen_a, ("CONNECTED W1AW K2XYZ " + arq::bw_name(2))); }), "connected once dialed");
    p.b.command("LISTEN ON");
    check::is_true(!p.b.accept_addr, "LISTEN ON ends ACCEPT");
}

void operator_abort() {
    check::current_step = "operator abort";
    Pair p(seeded(31), seeded(32));
    for (const char* line : {"MYCALL K2XYZ", "LISTEN ON"}) p.b.command(line);
    p.b.out_cmd.clear();
    check::is_true(!p.b.abort_session() && p.b.out_cmd.empty(), "only listening: nothing to abort, nothing sent");
    p.a.command("CONNECT W1AW K2XYZ");
    p.take();
    check::is_true(p.run(60, [&] { return has(p.seen_a, ("CONNECTED W1AW K2XYZ " + arq::bw_name(2))) && has(p.seen_b, ("CONNECTED W1AW K2XYZ " + arq::bw_name(2))); }),
                   "connected");
    check::is_true(p.b.abort_session(), "aborted");
    check::is_true(p.b.out_cmd == std::vector<std::string>{"DISCONNECTED"}, "the client told DISCONNECTED (no OK: not its command)");
    check::is_true(p.eb.session().state == arq::SessionState::LISTEN, "still listening");
    p.b.out_cmd.clear();
    check::is_true(!p.b.abort_session() && p.b.out_cmd.empty(), "again: nothing");
}

void txpower() {
    check::current_step = "TXPOWER";
    Engine e("W1AW", seeded(5));
    host::Host h(e);
    h.command("TXPOWER");  // Data2G only
    h.command("DATA2G ON");
    for (const char* line : {"TXPOWER", "TXPOWER -1.2", "TXPOWER", "TXPOWER -60.1", "TXPOWER 0.1", "TXPOWER abc", "TXPOWER nan",
                             "TXPOWER 1 2", "TXPOWER 1x", "TXPOWER"})
        h.command(line);
    const std::vector<std::string> want = {"WRONG", "OK", "TXPOWER 0.0", "OK", "TXPOWER -1.2", "WRONG", "WRONG", "WRONG", "WRONG",
                                           "WRONG", "WRONG", "TXPOWER -1.2"};
    check::is_true(h.out_cmd == want, "replies");
    check::equal(h.output_volume, -1.2, "volume");
}

void cwid_command() {
    check::current_step = "CWID";
    Engine e("W1AW", seeded(6));
    host::Host h(e);
    h.command("CWID ON");  // a VARA client's: ignored
    check::is_true(e.cw_id == "off", "ignored without DATA2G ON");
    h.command("DATA2G ON");
    for (const char* line : {"CWID ONLY 25", "CWID ON 60", "CWID ON x", "CWID MAYBE", "CWID ON"}) h.command(line);
    const std::vector<std::string> want = {"OK", "OK", "OK", "WRONG", "WRONG", "WRONG", "OK"};
    check::is_true(h.out_cmd == want, "replies (host.py's)");
    check::is_true(e.cw_id == "add" && e.cw_wpm == 25.0, "set");
}

struct FaultyPolicy : arq::GearPolicy {
    std::shared_ptr<std::atomic<bool>> fail;
    explicit FaultyPolicy(std::shared_ptr<std::atomic<bool>> f) : fail(std::move(f)) {}
    std::optional<std::pair<std::string, double>> expected_reply() const override {
        if (fail->exchange(false)) throw std::runtime_error("boom");
        return arq::GearPolicy::expected_reply();
    }
};

void process_safe_drop(bool worker) {
    check::current_step = worker ? "process_safe (worker)" : "process_safe (sync)";
    const std::vector<double> silence(BLOCK, 0.0);
    auto make = [&](std::uint64_t seed, std::shared_ptr<std::atomic<bool>>& arm) {
        arm = std::make_shared<std::atomic<bool>>(false);
        arq::EngineConfig cfg = seeded(seed);
        cfg.worker = worker;
        arq::EngineHooks hooks;
        hooks.policy = [arm] { return std::make_shared<FaultyPolicy>(arm); };
        return std::make_unique<Engine>("W1AW", cfg, hooks);
    };

    // 1. Throw while LISTEN ON: stays in LISTEN, no DISCONNECTED, tx_abort reported once.
    {
        std::shared_ptr<std::atomic<bool>> arm;
        auto e = make(41, arm);
        host::Host h(*e);
        if (worker) e->set_after_block([&](bool ptt) { h.after_step(ptt); });
        auto drive = [&] {
            auto o = e->step(silence);
            if (!worker) h.after_step(o.ptt);
            return o;
        };
        if (worker) {
            std::atomic<bool> done{false};
            e->post([&] {
                h.command("LISTEN ON");
                h.out_cmd.clear();
                done = true;
            });
            while (!done) drive();
        } else {
            h.command("LISTEN ON");
            h.out_cmd.clear();
        }
        *arm = true;
        bool saw_abort = false;
        for (int i = 0; i < 10 && !saw_abort; ++i) saw_abort = drive().tx_abort;
        e->stop();
        check::is_true(saw_abort, "tx_abort on drop");
        check::is_true(e->session().state == arq::SessionState::LISTEN, "LISTEN preserved");
        check::is_true(!has(h.out_cmd, "DISCONNECTED"), "no spurious DISCONNECTED while listening");
    }

    // 2. Throw while CONNECTED with LISTEN ON + DATA2G ON: emits DISCONNECTED ABORT and re-arms LISTEN.
    if (!worker) {
        std::shared_ptr<std::atomic<bool>> arm_b;
        arq::EngineHooks hb;
        arm_b = std::make_shared<std::atomic<bool>>(false);
        hb.policy = [arm_b] { return std::make_shared<FaultyPolicy>(arm_b); };
        Engine ea("NOCALL", seeded(51)), eb("NOCALL", seeded(52), hb);
        host::Host a(ea), b(eb);
        for (const char* line : {"MYCALL K2XYZ", "LISTEN ON", "DATA2G ON"}) b.command(line);
        a.command("CONNECT W1AW K2XYZ");
        a.out_cmd.clear();
        b.out_cmd.clear();
        std::mt19937 rng(7);
        std::normal_distribution<double> noise(0.0, std::sqrt((config::FS / 2.0) / config::SNR_REF_BW_HZ / std::pow(10.0, 1.2)));
        std::vector<double> ao(BLOCK), bo(BLOCK), x(BLOCK);
        bool up = false;
        for (int i = 0; i < 600 && !up; ++i) {
            for (int j = 0; j < BLOCK; ++j) x[j] = LINK_G * bo[j] + noise(rng);
            auto oa = ea.step(x);
            a.after_step(oa.ptt);
            ao = oa.audio;
            for (int j = 0; j < BLOCK; ++j) x[j] = LINK_G * ao[j] + noise(rng);
            auto ob = eb.step(x);
            b.after_step(ob.ptt);
            bo = ob.audio;
            up = ea.session().state == arq::SessionState::CONNECTED && eb.session().state == arq::SessionState::CONNECTED;
        }
        check::is_true(up, "connected before drop");
        for (int i = 0; i < 100 && eb.tx(); ++i) {
            auto ob = eb.step(silence);
            b.after_step(ob.ptt);
        }
        b.data_in(std::vector<std::uint8_t>(5000, 'x'));
        b.after_step(false);
        check::is_true(has(b.out_cmd, "BUFFER 5000"), "unacked bytes reported");
        b.out_cmd.clear();
        *arm_b = true;
        auto ob = eb.step(silence);
        b.after_step(ob.ptt);
        check::is_true(ob.tx_abort && !ob.ptt, "tx_abort and PTT off");
        check::is_true(has(b.out_cmd, "DISCONNECTED ABORT"), "client told DISCONNECTED ABORT");
        check::is_true(eb.session().state == arq::SessionState::LISTEN, "callee re-armed LISTEN");
        for (int i = 0; i < 3; ++i) b.after_step(eb.step(silence).ptt);
        check::is_true(!has(b.out_cmd, "BUFFER 0"), "the unacked count stands (#492)");
    }
}

}  // namespace

int main() {
    check::report_crashes_instead_of_prompting();
    check::Watchdog dog(600, "test_host");
    commands();
    session();
    accept();
    operator_abort();
    txpower();
    cwid_command();
    process_safe_drop(false);
    process_safe_drop(true);
    return check::report("test_host");
}
