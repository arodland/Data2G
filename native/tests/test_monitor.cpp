// monitor::Monitor: the dump formats, then a third station hearing two
// engines: a session (CONNECT, both streams, compressed text included,
// DISC, the trailing ID) and a KISS broadcast frame. Then one of the two
// monitoring itself: the other heard, its own bursts shown as sent. Then a
// show of hands, seen by the caller, an answerer, a bystander and a receiver.

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iterator>
#include <mutex>
#include <random>

#include "arq/frames.hpp"
#include "check.hpp"
#include "codes/codes.hpp"
#include "front/front.hpp"
#include "modem/modem.hpp"
#include "monitor/monitor.hpp"
#include "singlecarrier/singlecarrier.hpp"

using namespace data2g;
using namespace data2g::arq;
using data2g::monitor::Dump;

namespace {

// the engine's TX scale (arq/phy full_scale): HF, peak 1.0 (~unit RMS again x 2.2 after the clipper);
// FM, unit RMS over config::FM_TX_PEAK
constexpr double LINK_G = config::PROFILE == "hf" ? 2.2 : config::FM_TX_PEAK;

constexpr int BLOCK = config::FS / 10;

Bytes text(const std::string& s) { return Bytes(s.begin(), s.end()); }

void units() {
    check::current_step = "units";
    check::equal(monitor::text_dump(text("Hi\n\xff")), std::string("Hi<0A>\n<FF>"), "text_dump");
    check::equal(monitor::hex_dump(text("Hello, world\n\x01\x02\x03XY")),
                 std::string("00000000: 4865 6c6c 6f2c 2077 6f72 6c64 0a01 0203  Hello, world....\n"
                             "00000010: 5859                                     XY\n"),
                 "hex_dump");
    Dump d{"head\n", {{"p", text("a\nb"), {}}}};
    check::equal(monitor::render(d, monitor::Format::TEXT), std::string("head\n  p, 3 B:\n    a<0A>\n    b\n"), "render");
    d.payloads[0].unknown = {false, true, false};
    check::equal(monitor::render(d, monitor::Format::TEXT), std::string("head\n  p, 3 B (1 unknown):\n    a<?" "?>b\n"),
                 "render: unknown bytes");
    check::equal(monitor::hex_dump(text("ab"), {true, false}), std::string("00000000: ??62                                     ?b\n"),
                 "hex_dump: unknown bytes");
    // data sent again is a part of its own, the text the same
    const Dump r{"head\n", {{"p, resent", text("a"), {}, true}, {"p", text("b"), {}}}, true};
    const auto parts = monitor::render_parts(r, monitor::Format::TEXT);
    check::is_true(parts.size() == 3 && !parts[0].resent && parts[1].resent && !parts[2].resent, "render_parts: resent apart");
    check::equal(parts[1].text, std::string("  p, resent, 1 B:\n    a\n"), "render_parts: the resent part");
    check::equal(monitor::render(r, monitor::Format::TEXT), std::string("head\n  p, resent, 1 B:\n    a\n  p, 1 B:\n    b\n"),
                 "render: resent");
}

// A nod (docs/arq.md §3b), sent or heard: shown as the control-only burst it stands for, marked as a nod.
void nods() {
    check::current_step = "nods";
    monitor::Monitor m;
    const int key = 0x2B5C;
    Core core;
    core.ftype = ARQ;
    core.burst_seq = 3;
    core.acted_on = 2;
    core.cum = 5;
    core.recommend = 0x15;
    core.size_hint = 1;
    const auto p = Control{core, {}}.pack(20);
    TxBurst b;
    b.submode = NOD_MODE;
    b.slots.push_back({ctl_mask(1, 0, key), 0, p[0]});
    b.nod = std::make_pair(nod::index(true, 0, false).value(), nod::FamilyKey{key, 1, 3, 2});
    const Dump s = m.sent(b, "12:00:00");
    check::is_true(s.tx && s.head.find("TX fsk16r25-r1/3 x1 (nod 0: ('all', 0, 0))\n") != std::string::npos, "sent: " + s.head);
    check::is_true(s.head.find("unidentified") == std::string::npos, "sent: read as its control: " + s.head);
    const Dump h = m.nod_heard(b, "12:00:05");
    check::is_true(!h.tx && h.head.find("RX fsk16r25-r1/3 x1 (nod 0: ('all', 0, 0))\n") != std::string::npos, "heard: " + h.head);
    check::is_true(h.head.find("unidentified") == std::string::npos, "heard: read as its control: " + h.head);
}

// A recommendation code names a mode by the session's CONNECT and CONNECT_ACK; unheard, only the CPM floor's are certain.
void recommendations() {
    check::current_step = "recommendation codes";
    const auto ask = [](monitor::Monitor& m, int key, int code) {
        Core core;
        core.ftype = ARQ;
        core.recommend = code;
        TxBurst b;
        b.submode = "fsk16r25-r1/2";
        b.slots.push_back({ctl_mask(1, 0, key), 0, Control{core, {}}.pack(20)[0]});
        return m.sent(b, "12:00:00").head;
    };
    const auto says = [](const std::string& head, const std::string& mode) { return head.find(" rec " + mode + " ") != std::string::npos; };
    monitor::Monitor none;
    check::is_true(says(ask(none, 0x1234, 12), "code 12") && says(ask(none, 0x1234, 5), "fsk8r50-r1/2"), "no CONNECT heard");
    for (const bool single : {false, true}) {
        monitor::Monitor m;
        const int caps = CAP_NODS | (single ? CAP_SINGLE : 0);
        TxBurst c;
        c.submode = "fsk16r25-r1/2";
        c.slots.push_back({COMPACT_CONNECT, 0, Connect{VERSION, "W1AW", "K2XYZ", 0x4242, 2, 10, CAP_NODS | CAP_SINGLE, 0}.pack()});
        m.sent(c, "12:00:00");
        const int key = session_key("W1AW", "K2XYZ", 0x4242);
        check::is_true(says(ask(m, key, 12), "code 12"), "CONNECT alone");
        Core core;
        core.ftype = SESSION;
        TxBurst k;
        k.submode = "fsk16r25-r1/2";
        k.slots.push_back({ctl_mask(1, 0, 0), 0, Control{core, {{T_SESS, ConnectAck{0x4242, 2, 10, caps, 0}.pack()}}}.pack(20)[0]});
        m.sent(k, "12:00:02");
        check::is_true(says(ask(m, key, 12), single ? "sc24-4-r1/3" : "qpsk-r1/2"), "both heard: " + ask(m, key, 12));
    }
}

// Who sent a burst (Dump::from): not known, then one of two once an ID names the session, then known from its CONNECT.
void senders() {
    check::current_step = "senders";
    const auto send = [](monitor::Monitor& m, const MaskId& mask, int type, const Ext& ext) {
        Core core;
        core.ftype = type;
        TxBurst b;
        b.submode = "n10-qpsk-r1/3";  // (room for all of an ID in one codeword)
        b.slots.push_back({mask, 0, Control{core, ext}.pack(ctl_payload_bytes(mode_at(b.submode)))[0]});
        return m.sent(b, "").from;
    };
    monitor::Monitor m;
    const int key = session_key("W1AW", "K2XYZ", 0x4242);
    check::equal(send(m, ctl_mask(0, 0, key), ARQ, {}), std::string(), "nothing heard of the session");
    check::equal(send(m, ctl_mask(0, 0, 0), SESSION, {{T_ID, pack_id("W1AW", key)}}), std::string("W1AW"), "an ID's");
    for (const int dir : {0, 1}) check::equal(send(m, ctl_mask(dir, 0, key), ARQ, {}), std::string("W1AW's session"), "an ID alone: which of the two isn't known");
    TxBurst c;
    c.submode = "fsk16r25-r1/2";
    c.slots.push_back({COMPACT_CONNECT, 0, Connect{VERSION, "W1AW", "K2XYZ", 0x4242, 2, 10, CAP_NODS, 0}.pack()});
    check::equal(m.sent(c, "").from, std::string("W1AW"), "a CONNECT's");
    check::equal(send(m, ctl_mask(0, 0, key), ARQ, {}), std::string("W1AW"), "then the caller");
    check::equal(send(m, ctl_mask(1, 0, key), ARQ, {}), std::string("K2XYZ"), "and the station called");

    // an ID with its sender's side: that side is named, and the other too if it says who that is
    const auto after = [&](const Bytes& side) {
        monitor::Monitor late;
        check::equal(send(late, ctl_mask(0, 0, 0), SESSION, {{T_ID, pack_id("K2XYZ", key)}, {T_ID_SIDE, side}}), std::string("K2XYZ"), "the ID's sender");
        return send(late, ctl_mask(0, 0, key), ARQ, {}) + ">" + send(late, ctl_mask(1, 0, key), ARQ, {});
    };
    check::equal(after(pack_id_side(1, "W1AW")), std::string("W1AW>K2XYZ"), "both");
    check::equal(after(pack_id_side(1)), std::string(">K2XYZ"), "its own");
    check::equal(after(pack_id_side(0)), std::string("K2XYZ>"), "its own, the caller's");
    for (const Bytes& bad : {Bytes{}, Bytes{2}, Bytes{0, 1, 2}, Bytes(9, 0xFF)})
        check::equal(after(bad), std::string("K2XYZ's session>K2XYZ's session"), "a side that can't be read: the ID stands");
}

// T_SESS carries only CONNECT_ACK, CONNECT_NAK, DISC and DISC_ACK: CONNECT or an unknown subtype in T_SESS
// is reported malformed and never teaches the monitor a session key or nonce.
void malformed_session_frames() {
    check::current_step = "malformed session frames";
    monitor::Monitor m;
    const std::string mode = "qpsk-r1/2";
    const int cb = ctl_payload_bytes(mode_at(mode));
    auto tsess = [&](Bytes body) {
        Core core;
        core.ftype = SESSION;
        const auto p = Control{core, {{T_SESS, std::move(body)}}}.pack(cb);
        TxBurst b;
        b.submode = mode;
        for (std::size_t i = 0; i < p.size(); ++i) b.slots.push_back({ctl_mask(0, static_cast<int>(i), 0), 0, p[i]});
        return m.sent(b, "12:00:00");
    };
    const Bytes conn = Connect{VERSION, "W1AW", "K2XYZ", 0x4242, 2, 10, DEFAULT_CAPS, 0}.pack();
    Bytes wrapped{static_cast<std::uint8_t>(CONNECT)};
    wrapped.insert(wrapped.end(), conn.begin(), conn.end());
    const Dump d_conn = tsess(wrapped);
    check::is_true(d_conn.head.find("malformed: CONNECT in T_SESS\n") != std::string::npos, "CONNECT in T_SESS: " + d_conn.head);
    const Dump d_short = tsess(Bytes{CONNECT});
    check::is_true(d_short.head.find("malformed: CONNECT in T_SESS\n") != std::string::npos, "short CONNECT in T_SESS: " + d_short.head);
    const Dump d_unk = tsess(Bytes{99, 1, 2});
    check::is_true(d_unk.head.find("malformed: session frame 99\n") != std::string::npos, "unknown T_SESS subtype: " + d_unk.head);
    const Dump d_ack = tsess(ConnectAck{0x4242, 2, 10, DEFAULT_CAPS, 0}.pack());
    check::is_true(d_ack.head.find("CONNECT_ACK ?>? nonce 4242") != std::string::npos, "T_SESS CONNECT did not learn nonce: " + d_ack.head);
}

// Both engines step, each hearing the other, the monitor hearing both
// (noise only while g_deaf), until until() or `seconds` pass.
double g_snr_db = 12.0;
bool g_deaf = false;
bool g_hear_a = true;  // false: the monitor is A's own, hearing B alone (A's bursts come from Monitor::sent)
bool g_monitor_on = true;  // false: the monitor hears nothing (monitoring off)
bool g_feed = true;        // false: the monitor's own receiver is not fed (it reads what A's session read: on_read)

bool run(Engine& a, Engine& b, monitor::Monitor& m, std::vector<Dump>& dumps, double seconds,
         const std::function<bool()>& until, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, std::sqrt((config::FS / 2.0) / config::SNR_REF_BW_HZ / std::pow(10.0, g_snr_db / 10)));
    std::vector<double> ao(BLOCK, 0.0), bo(BLOCK, 0.0), x(BLOCK), y(BLOCK);
    const auto overhear = [&] {  // the monitor: a block behind them
        for (int j = 0; j < BLOCK; ++j) y[j] = (g_deaf ? 0.0 : LINK_G * ((g_hear_a ? ao[j] : 0.0) + bo[j])) + noise(rng);
        if (g_feed && g_monitor_on)
            for (auto& dump : m.feed(y, [](double t) {
                     char s[16];
                     std::snprintf(s, sizeof s, "%.1f", t);
                     return std::string(s);
                 }))
                dumps.push_back(std::move(dump));
    };
    for (int i = 0; i < static_cast<int>(seconds * 10); ++i) {
        overhear();
        for (int j = 0; j < BLOCK; ++j) x[j] = LINK_G * bo[j] + noise(rng);
        ao = a.step(x).audio;
        for (int j = 0; j < BLOCK; ++j) x[j] = LINK_G * ao[j] + noise(rng);
        bo = b.step(x).audio;
        if (until()) return overhear(), true;  // (the last of what they sent too)
    }
    return false;
}

// Every payload whose label starts with `label`, concatenated (bytes, unknown). Data sent again is left out.
std::pair<Bytes, std::vector<bool>> stream_unk(const std::vector<Dump>& dumps, const std::string& label) {
    std::pair<Bytes, std::vector<bool>> out;
    for (const auto& d : dumps)
        for (const auto& p : d.payloads)
            if (!p.resent && p.label.rfind(label, 0) == 0) {
                out.first.insert(out.first.end(), p.bytes.begin(), p.bytes.end());
                for (std::size_t i = 0; i < p.bytes.size(); ++i) out.second.push_back(i < p.unknown.size() && p.unknown[i]);
            }
    return out;
}
Bytes stream(const std::vector<Dump>& dumps, const std::string& label) { return stream_unk(dumps, label).first; }

std::string all(const std::vector<Dump>& dumps) {
    std::string out;
    for (const auto& d : dumps) out += monitor::render(d, monitor::Format::TEXT);
    return out;
}

void session() {
    check::current_step = "session";
    EngineConfig ca, cb;
    ca.seed = 31;
    cb.seed = 32;
    Engine a("W1AW", ca), b("K2XYZ", cb);
    monitor::Monitor m;
    std::vector<Dump> dumps;
    // the same, only named: heard through a's and b's own receivers, as a station's bursts reach its monitor
    monitor::Monitor names, full;
    names.brief = true;
    std::string brief, whole;
    int others = 0;
    a.set_on_read([&](const BurstHeard& h, std::shared_ptr<ModemRx> rx) {
        const Dump f = full.burst(h, rx.get(), ""), n = names.burst(h, rx.get(), "");
        whole += f.from + " ", brief += n.from + " ";
        check::is_true(n.payloads.empty(), "nothing of what it carries");
        others += n.another;
    });
    a.set_on_send([&](const TxBurstPtr& t) { full.sent(*t, ""), names.sent(*t, ""); });
    b.listen();
    a.connect("K2XYZ", 2);
    auto both = [&](SessionState s) { return a.session().state == s && b.session().state == s; };
    check::is_true(run(a, b, m, dumps, 60, [&] { return both(SessionState::CONNECTED); }, 1), "connected");
    std::string up;
    while (up.size() < 3000) up += "The quick brown fox jumps over the lazy dog, line " + std::to_string(up.size()) + ".\n";
    const std::string down = "73 de K2XYZ\n";
    a.session().write(text(up));
    b.session().write(text(down));
    std::size_t got_b = 0, got_a = 0;
    check::is_true(run(a, b, m, dumps, 240, [&] {
        got_b += b.session().read().size();
        got_a += a.session().read().size();
        return got_b >= up.size() && got_a >= down.size();
    }, 2), "data both ways");
    a.session().disconnect();
    check::is_true(run(a, b, m, dumps, 60, [&] { return both(SessionState::CLOSED); }, 3), "closed");
    run(a, b, m, dumps, 8, [] { return false; }, 4);  // the IDs after it

    check::equal(brief, whole, "names alone: the same as the whole monitor's");
    check::is_true(brief.find("K2XYZ") != std::string::npos && brief.find("W1AW") == std::string::npos, "a hears only b: " + brief);
    check::equal(others, 0, "and it is a's own session");
    check::is_true(std::any_of(dumps.begin(), dumps.end(), [](const Dump& d) { return d.from == "W1AW"; }) &&
                       std::any_of(dumps.begin(), dumps.end(), [](const Dump& d) { return d.from == "K2XYZ"; }),
                   "a third station names both");
    const std::string out = all(dumps);
    check::is_true(out.find("CONNECT W1AW>K2XYZ") != std::string::npos, "CONNECT named");
    check::is_true(out.find("CONNECT_ACK K2XYZ>W1AW") != std::string::npos, "CONNECT_ACK named by its nonce");
    check::is_true(out.find("ARQ W1AW>K2XYZ key") != std::string::npos, "A's bursts named");
    check::is_true(out.find("ARQ K2XYZ>W1AW key") != std::string::npos, "B's bursts named");
    check::is_true(out.find("ok(z)") != std::string::npos, "compressed codewords read");
    check::is_true(out.find("DISC") != std::string::npos, "DISC");
    check::is_true(std::all_of(dumps.begin(), dumps.end(), [](const Dump& d) { return d.another || d.head.find("  ARQ ") == std::string::npos; }),
                   "to a receiver, the session's bursts are of another");
    check::is_true(out.find("ID W1AW") != std::string::npos || out.find("ID K2XYZ") != std::string::npos, "ID frame");
    check::is_true(out.find(", caller to K2XYZ)") != std::string::npos || out.find(", called by W1AW)") != std::string::npos, "with its side and the other station");
    check::is_true(stream(dumps, "W1AW>K2XYZ stream") == text(up), "A's stream as sent");
    check::is_true(stream(dumps, "K2XYZ>W1AW stream") == text(down), "B's stream as sent");
    if (check::failures || std::getenv("SHOW")) std::fputs(out.c_str(), stderr);
}

void broadcast() {
    check::current_step = "broadcast";
    kisslink::KissLink ka;
    EngineConfig ca, cb;
    ca.seed = 41;
    ca.kiss = &ka;
    cb.seed = 42;
    Engine a("W1AW", ca), b("K2XYZ", cb);
    Bytes ui;  // APRS <- W1AW, UI
    for (const auto& [c, last] : {std::pair{std::string("APRS"), false}, {std::string("W1AW"), true}}) {
        for (std::size_t i = 0; i < 6; ++i) ui.push_back(static_cast<std::uint8_t>((i < c.size() ? c[i] : ' ') << 1));
        ui.push_back(static_cast<std::uint8_t>(0x60 | last));
    }
    ui.push_back(0x03);
    ui.push_back(0xF0);
    const Bytes info = text("!beacon");
    ui.insert(ui.end(), info.begin(), info.end());
    ka.enqueue(ui);
    const Bytes v1 = text("vara cmd 1");
    ka.enqueue(v1, 0, std::nullopt, 1);
    monitor::Monitor m, own;
    std::vector<Dump> dumps, sent;
    a.set_on_send([&](const TxBurstPtr& t) { sent.push_back(own.sent(*t, "tx")); });
    check::is_true(run(a, b, m, dumps, 30, [&] { return !dumps.empty() && ka.queue.empty(); }, 5), "heard");
    run(a, b, m, dumps, 3, [] { return false; }, 6);
    const std::string out = all(dumps);
    check::is_true(out.find("BCAST \"KISS 0\": 2 frame(s)") != std::string::npos, "group named");
    check::is_true(stream(dumps, "frame 1 (AX.25 W1AW>APRS, UI)") == ui, "the frame, AX.25 addresses read");
    check::is_true(stream(sent, "frame 1 (AX.25 W1AW>APRS, UI)") == ui, "the frame, as sent");
    check::is_true(stream(dumps, "frame 2 (cmd 1)") == v1, "non-zero cmd frame labeled");
    check::is_true(stream(sent, "frame 2 (cmd 1)") == v1, "non-zero cmd frame labeled, as sent");
    if (check::failures) std::fputs(out.c_str(), stderr);
}

// A broadcast burst in a later format (docs/broadcast.md section 3): the group and the sender are all every
// version promises, so they are all the monitor shows; its data slots are not read as frames.
void later_format() {
    check::current_step = "later format";
    monitor::Monitor m;
    const std::string mode = "qpsk-r1/2";
    const auto cb = static_cast<std::size_t>(ctl_payload_bytes(mode_at(mode)));
    Bytes ctl{0x40, kisslink::T_GROUP_FROM, 15};  // version 4
    const Bytes who = kisslink::pack_pair("CHAT", "W1AW");
    ctl.insert(ctl.end(), who.begin(), who.end());
    for (std::uint8_t v : {200, 3, 1, 2, 3}) ctl.push_back(v);  // a critical TLV no 1.0 station knows
    ctl.resize(cb, 0);
    const int key = kisslink::group_key("CHAT");
    TxBurst b;
    b.submode = mode;
    b.slots.push_back({ctl_mask(0, 0, key), 0, ctl});
    b.slots.push_back({kisslink::data_start_mask(1, 1, key ^ 0x5A5A), 0, Bytes(cb, 0x55)});
    const Dump s = m.sent(b, "12:00:00");
    check::is_true(s.head.find("BCAST \"CHAT\" from W1AW: a newer format, not read\n") != std::string::npos, "named: " + s.head);
    check::is_true(s.head.find("frame(s)") == std::string::npos, "no frames read: " + s.head);
}

// A station monitoring itself, as app::Station does: A's own bursts shown
// as it sends them, B's as A's session read them (on_read), nothing it read
// decoded again. Both sides of the session are followed, A's included.
void own_side() {
    check::current_step = "own side";
    g_feed = false;
    EngineConfig ca, cb;
    ca.seed = 71;
    cb.seed = 72;
    Engine a("W1AW", ca), b("K2XYZ", cb);
    monitor::Monitor m;
    std::vector<Dump> dumps;
    int redone = 0;  // bursts the monitor's read ran a decode in (the session's reads not reused)
    a.set_on_send([&](const TxBurstPtr& t) { dumps.push_back(m.sent(*t, "tx")); });
    a.set_on_read([&](const BurstHeard& h, std::shared_ptr<ModemRx> rx) {
        const int n = rx ? rx->reads_run() : 0;
        dumps.push_back(m.burst(h, rx.get(), "rx"));
        redone += rx && rx->reads_run() != n;
    });
    b.listen();
    a.connect("K2XYZ", 2);
    auto both = [&](SessionState s) { return a.session().state == s && b.session().state == s; };
    check::is_true(run(a, b, m, dumps, 60, [&] { return both(SessionState::CONNECTED); }, 7), "connected");
    std::string up;
    while (up.size() < 2000) up += "Sent by the monitoring station itself, line " + std::to_string(up.size()) + ".\n";
    const std::string down = "73 de K2XYZ\n";
    a.session().write(text(up));
    b.session().write(text(down));
    std::size_t got_b = 0, got_a = 0;
    check::is_true(run(a, b, m, dumps, 240, [&] {
        got_b += b.session().read().size();
        got_a += a.session().read().size();
        return got_b >= up.size() && got_a >= down.size();
    }, 8), "data both ways");
    a.session().disconnect();
    check::is_true(run(a, b, m, dumps, 60, [&] { return both(SessionState::CLOSED); }, 9), "closed");
    run(a, b, m, dumps, 3, [] { return false; }, 10);
    g_feed = true;

    const std::string out = all(dumps);
    const auto tx = std::count_if(dumps.begin(), dumps.end(), [](const Dump& d) { return d.tx; });
    check::is_true(tx > 0 && tx < static_cast<long>(dumps.size()), "sent and heard bursts both dumped");
    check::is_true(std::all_of(dumps.begin(), dumps.end(), [](const Dump& d) { return !d.tx || d.head.rfind("tx  TX ", 0) == 0; }),
                   "sent bursts marked TX");
    check::is_true(out.find("CONNECT W1AW>K2XYZ") != std::string::npos, "our CONNECT, sent");
    check::is_true(out.find("CONNECT_ACK K2XYZ>W1AW") != std::string::npos, "their CONNECT_ACK, named from ours");
    check::is_true(out.find("ARQ W1AW>K2XYZ key") != std::string::npos, "our bursts named");
    check::is_true(out.find("ARQ K2XYZ>W1AW key") != std::string::npos, "theirs named");
    check::is_true(out.find("unidentified") == std::string::npos, "no burst unidentified");
    check::is_true(std::none_of(dumps.begin(), dumps.end(), [](const Dump& d) { return d.another; }), "our own session is no other");
    check::is_true(stream(dumps, "W1AW>K2XYZ stream") == text(up), "our stream as sent");
    check::is_true(stream(dumps, "K2XYZ>W1AW stream") == text(down), "theirs as sent");
    check::equal(redone, 0, "the session's reads reused, nothing decoded again");
    if (check::failures || std::getenv("SHOW")) std::fputs(out.c_str(), stderr);
}

// Our own stream on a link that fades: codewords the peer missed are abandoned
// and sent again, cut for another mode. The monitor was given every byte, so
// it never loses the framing or the history, and what it shows as new is the
// stream as sent. Text, so compressed codewords are among them.
void own_resliced() {
    check::current_step = "own side, re-sliced";
    g_feed = false;
    int resliced = 0, resent = 0;
    for (const unsigned seed : {101u, 102u, 103u}) {
        g_snr_db = 12.0;
        EngineConfig ca, cb;
        ca.seed = seed;
        cb.seed = seed + 50;
        Engine a("W1AW", ca), b("K2XYZ", cb);
        monitor::Monitor m;
        std::vector<Dump> dumps;
        a.set_on_send([&](const TxBurstPtr& t) { dumps.push_back(m.sent(*t, "tx")); });
        b.listen();
        a.connect("K2XYZ", 2);
        check::is_true(run(a, b, m, dumps, 60, [&] { return a.session().state == SessionState::CONNECTED; }, seed), "connected");
        std::string up;
        for (int n = 0; up.size() < 12000; ++n) up += "Line " + std::to_string(n * 7919) + " of a text the peer partly misses.\n";
        a.session().write(text(up));
        std::size_t got = 0;
        bool done = false;
        for (int i = 0; i < 60 && !done; ++i) {  // fades: 5 s good, 10 s bad
            g_snr_db = i % 2 ? -6.0 : 12.0;
            done = run(a, b, m, dumps, i % 2 ? 10 : 5, [&] { return (got += b.session().read().size()) >= up.size(); }, seed + 200 + i);
        }
        check::is_true(done, "delivered");
        const std::string out = all(dumps);
        for (std::size_t i = 0; (i = out.find("re-sliced from seq", i)) != std::string::npos; ++i) ++resliced;
        for (const auto& d : dumps)
            for (const auto& p : d.payloads) resent += p.resent;
        check::is_true(out.find("framing lost") == std::string::npos, "framing kept");
        check::is_true(out.find("<?" "?>") == std::string::npos, "history kept");
        check::is_true(out.find("ok(z)") != std::string::npos, "compressed codewords read");
        check::is_true(stream(dumps, "W1AW>K2XYZ stream") == text(up), "the new data is our stream as sent");
        if (check::failures || std::getenv("SHOW")) std::fputs(out.c_str(), stderr);
    }
    std::fprintf(stderr, "own side: %d re-slices, %d resent payloads\n", resliced, resent);
    check::is_true(resliced > 0 && resent > 0, "the link made the sender re-slice");
    g_feed = true;
    g_snr_db = 12.0;
}

// Monitoring turned on mid-session, as the station's Monitor window does:
// the CONNECT was never read here, so the session's key comes from our own
// bursts as sent. Both streams are shown, joined late (framing lost: the
// records' length bytes inline).
void late_start() {
    check::current_step = "late start";
    g_hear_a = false;
    g_monitor_on = false;
    EngineConfig ca, cb;
    ca.seed = 81;
    cb.seed = 82;
    Engine a("W1AW", ca), b("K2XYZ", cb);
    monitor::Monitor m;
    std::vector<Dump> dumps;
    a.set_on_send([&](const TxBurstPtr& t) {
        if (g_monitor_on) dumps.push_back(m.sent(*t, "tx"));
    });
    b.listen();
    a.connect("K2XYZ", 2);
    check::is_true(run(a, b, m, dumps, 60, [&] { return a.session().state == SessionState::CONNECTED; }, 14), "connected");
    run(a, b, m, dumps, 5, [] { return false; }, 15);  // the CONNECT_ACK's ACK, and any idle polls
    g_monitor_on = true;
    const std::string up = "Sent after the monitor came on.\n", down = "73 de K2XYZ, heard by a late monitor\n";
    a.session().write(text(up));
    b.session().write(text(down));
    std::size_t got_b = 0, got_a = 0;
    check::is_true(run(a, b, m, dumps, 120, [&] {
        got_b += b.session().read().size();
        got_a += a.session().read().size();
        return got_b >= up.size() && got_a >= down.size();
    }, 16), "data both ways");
    run(a, b, m, dumps, 3, [] { return false; }, 17);
    g_hear_a = true;

    const std::string out = all(dumps);
    const auto has = [&](const std::string& label, const std::string& s) {
        const Bytes v = stream(dumps, label);
        return std::search(v.begin(), v.end(), s.begin(), s.end() - 1) != v.end();  // the record's text, its \n aside
    };
    check::is_true(out.find("unidentified") == std::string::npos, "no burst unidentified");
    check::is_true(has("?>? stream", up), "our stream shown");
    check::is_true(has("?>? stream", down), "theirs shown");
    if (check::failures || std::getenv("SHOW")) std::fputs(out.c_str(), stderr);
}

}  // namespace

// Random bytes (no compression, many codewords) on a link losing some:
// resends, and the monitor's own losses.
void lossy(double snr_db, unsigned seed) {
    check::current_step = "lossy";
    g_snr_db = snr_db;
    EngineConfig ca, cb;
    ca.seed = seed;
    cb.seed = seed + 1;
    Engine a("W1AW", ca), b("K2XYZ", cb);
    monitor::Monitor m;
    std::vector<Dump> dumps;
    b.listen();
    a.connect("K2XYZ", 2);
    check::is_true(run(a, b, m, dumps, 120, [&] { return a.session().state == SessionState::CONNECTED; }, seed), "connected");
    std::mt19937 rng(seed);
    Bytes up(6000);
    for (auto& v : up) v = static_cast<std::uint8_t>(rng());
    a.session().write(up);
    std::size_t got = 0;
    check::is_true(run(a, b, m, dumps, 600, [&] { return (got += b.session().read().size()) >= up.size(); }, seed + 2), "delivered");
    run(a, b, m, dumps, 3, [] { return false; }, seed + 3);  // the monitor is a block behind
    const std::string out = all(dumps);
    const Bytes seen = stream(dumps, "W1AW>K2XYZ stream");
    // what the monitor shows as new stops being the stream as sent where it says so: a codeword it never heard
    const bool gap = out.find("not all heard") != std::string::npos;
    std::fprintf(stderr, "lossy %.0f dB: %zu bursts, resends %s, gap %d, %zu of %zu B shown\n", snr_db, dumps.size(),
                 out.find("r ok") != std::string::npos ? "read" : "none read", gap, seen.size(), up.size());
    check::is_true(gap || seen == up, "no gap: the stream as sent");
    // After a gap the monitor shows the codewords it heard back to back, and one that missed the
    // stream's first codewords has lost its framing: the raw stream, the records' length bytes
    // inline, zero padding between records. Only the first codeword's bytes are sure to be one
    // run, so: the first 20 shown (under the smallest data payload, 22 B), zeros dropped, are a run
    // of the data or of its records, zeros dropped (dropping one byte value from both keeps a
    // substring a substring).
    const auto nz = [](const Bytes& v) {
        Bytes o;
        std::copy_if(v.begin(), v.end(), std::back_inserter(o), [](std::uint8_t c) { return c != 0; });
        return o;
    };
    const Bytes head = nz(Bytes(seen.begin(), seen.begin() + std::min<std::size_t>(seen.size(), 20)));
    const auto in = [&](const Bytes& s) { return std::search(s.begin(), s.end(), head.begin(), head.end()) != s.end(); };
    check::is_true(in(nz(up)) || in(nz(to_records(up))), "what was shown is the stream's");
    if (check::failures || std::getenv("SHOW")) std::fputs(out.c_str(), stderr);
    g_snr_db = 12.0;
}

// The monitor misses a compressed text the next one copies from: every
// byte it shows as known is the sender's, the copied ones show as unknown.
// After the gap it has no framing, so it shows the record stream itself,
// length bytes included, until padding ends a codeword.
void compressed_gap() {
    check::current_step = "compressed gap";
    // 13 dB: part 2 goes in one w48-16qam burst the monitor, with no history, must decode alone. At 12 dB
    // that decode sat at its threshold and #474's cell layout tipped it (every engine seed: the noise is
    // fixed); on FM, from 14 dB the faster modes move part 0's bursts and it fails another way. A narrow
    // window: this scenario hinges on single decodes.
    g_snr_db = 13.0;
    EngineConfig ca, cb;
    ca.seed = 61;
    cb.seed = 62;
    Engine a("W1AW", ca), b("K2XYZ", cb);
    monitor::Monitor m;
    std::vector<Dump> dumps;
    b.listen();
    a.connect("K2XYZ", 2);
    check::is_true(run(a, b, m, dumps, 60, [&] { return a.session().state == SessionState::CONNECTED; }, 7), "connected");
    // part 0, heard: past HIST, so the sender's history is known to be full
    // length, and ZDICT's place in it with it
    std::string zero, one, two;
    for (int n = 0; n < 100; ++n) zero += "Opening line: the quick brown fox jumps over the lazy dog.\n";
    for (int n = 0; n < 60; ++n) {
        one += "Item: pack my box with five dozen liquor jugs.\n";
        two += "Re " + std::to_string(n * 7919) + ": pack my box with five dozen liquor jugs.\n";
    }
    std::size_t got = 0;
    a.session().write(text(zero));
    check::is_true(run(a, b, m, dumps, 120, [&] { return (got += b.session().read().size()) >= zero.size(); }, 12), "part 0 delivered");
    run(a, b, m, dumps, 5, [] { return false; }, 13);
    const std::size_t heard = dumps.size();
    got = 0;
    g_deaf = true;
    a.session().write(text(one));
    check::is_true(run(a, b, m, dumps, 120, [&] { return (got += b.session().read().size()) >= one.size(); }, 8), "part 1 delivered");
    run(a, b, m, dumps, 5, [] { return false; }, 9);  // its last ACK
    g_deaf = false;
    got = 0;
    a.session().write(text(two));
    check::is_true(run(a, b, m, dumps, 120, [&] { return (got += b.session().read().size()) >= two.size(); }, 10), "part 2 delivered");
    run(a, b, m, dumps, 3, [] { return false; }, 11);

    check::is_true(stream({dumps.begin(), dumps.begin() + heard}, "W1AW>K2XYZ stream") == text(zero),
                   "part 0 as sent");
    const auto [seen, unk] = stream_unk({dumps.begin() + heard, dumps.end()}, "W1AW>K2XYZ stream");
    const Bytes want = to_records(text(two));
    const auto n_unk = std::count(unk.begin(), unk.end(), true);
    bool agree = seen.size() >= want.size();
    for (std::size_t i = 0; agree && i < seen.size(); ++i)
        agree = unk[i] || seen[i] == (i < want.size() ? want[i] : 0);  // past the records: padding
    std::fprintf(stderr, "compressed gap: %zu B shown, %lld unknown, of %zu B sent\n", seen.size(), static_cast<long long>(n_unk),
                 want.size());
    check::is_true(agree, "every known byte is the sender's");
    check::is_true(n_unk > 0, "bytes copied from the missed text marked unknown");
    // the phrase copies line 0's, which copied part 1's: unknown in every
    // line. Each line's new number is literal text, or copies of it: known.
    std::string known;
    for (std::size_t i = 0; i < seen.size(); ++i) known += unk[i] ? '\x01' : static_cast<char>(seen[i]);
    int numbers = 0;
    for (int n = 0; n < 60; ++n) numbers += known.find(std::to_string(n * 7919)) != std::string::npos;
    check::is_true(numbers >= 55, "the new text read (" + std::to_string(numbers) + " of 60 lines' numbers)");
    if (check::failures || std::getenv("SHOW")) std::fputs(all(dumps).c_str(), stderr);
    g_snr_db = 12.0;
}

// A Hand call and its answer: every station's own monitor, and a receive-only one, shows both. The bystander
// asked for nothing; a client's HAND OVERHEAR of the same window adds no second entry.
void show_of_hands(bool wide, bool overhear) {
    check::current_step = wide ? "show of hands, WIDE" : "show of hands";
    EngineConfig cfg;
    cfg.seed = 91;
    Engine a("W1AW", cfg), b("K2XYZ", cfg), c("N3ABC", cfg);
    Engine* e[] = {&a, &b, &c};
    monitor::Monitor m[4];
    std::vector<Dump> dumps[4];
    std::mutex mu;  // a's round comes from its decoder thread
    for (int i = 0; i < 3; ++i) {
        const auto put = [&, i](Dump d) {
            std::lock_guard lock(mu);
            dumps[i].push_back(std::move(d));
        };
        e[i]->set_on_send([&m, i, put](const TxBurstPtr& t) { put(m[i].sent(*t, "tx")); });
        e[i]->set_on_call([&m, i, put](const CallHeard& h) { put(m[i].call_heard(h, "rx")); });
        e[i]->set_on_read([&m, i, put](const BurstHeard& h, std::shared_ptr<ModemRx> rx) { put(m[i].burst(h, rx.get(), "rx")); });
        e[i]->set_on_hands([&m, i, put](HandRound r) { put(m[i].hands(r, "rx")); });
    }
    a.hand_call(3.0, 37, 4, 7, "FAST", 0, wide);
    std::mt19937 rng(92);
    std::normal_distribution<double> noise(0.0, 0.3);
    std::vector<double> out[3], x(BLOCK);
    for (auto& o : out) o.assign(BLOCK, 0.0);
    bool answered = false;
    for (int i = 0; i < 300; ++i) {
        for (int j = 0; j < BLOCK; ++j) x[j] = LINK_G * (out[0][j] + out[1][j] + out[2][j]) + noise(rng);
        for (int k = 0; k < 3; ++k) out[k] = e[k]->step(x).audio;
        for (auto& d : m[3].feed(x, [](double) { return std::string("rx"); })) dumps[3].push_back(std::move(d));
        if (!answered && !b.hand_refs().empty() && !c.hand_refs().empty()) {
            b.hand_send(std::get<0>(b.hand_refs().back()), 37, 3.0, 2, 0x123456789ABCDEFULL, wide);
            if (overhear) c.hand_overhear(std::get<0>(c.hand_refs().back()), 3.0, {2}, wide);
            answered = true;
        }
    }
    for (auto* x : e) x->stop();  // joins the round's decoder
    const std::string call = std::string("HAND CALL W1AW tag 37: 4") + (wide ? " WIDE" : "") + " channel(s) in 3.0 s, client 7\n";
    const std::string reply = "HAND channel 2 tag 37: 0123456789abcdef";
    for (int i = 0; i < 4; ++i) {
        // a Hand's steady tones can lock the receiver as a burst's header (docs/arq.md, false locks): an entry
        // with nothing in it, the receiver's business and not this test's
        const auto n = std::erase_if(dumps[i], [](const Dump& d) { return d.head.find("header only") != std::string::npos; });
        if (std::getenv("SHOW")) std::fprintf(stderr, "monitor %d: %d false lock(s)\n", i, static_cast<int>(n));
        const std::string who = "monitor " + std::to_string(i) + ": " + all(dumps[i]);
        check::equal(static_cast<int>(dumps[i].size()), 2, who);
        if (dumps[i].size() != 2) continue;
        check::is_true(dumps[i][0].head.find(call) != std::string::npos && dumps[i][0].tx == (i == 0), "call, " + who);
        check::is_true(dumps[i][1].head.find(reply) != std::string::npos && dumps[i][1].tx == (i == 1), "reply, " + who);
    }
    if (std::getenv("SHOW")) std::fputs((all(dumps[0]) + all(dumps[1])).c_str(), stderr);
}

// Two codewords of `mode` without a front, 2 s in, in noise
std::vector<double> frontless_audio(const std::string& mode) {
    std::mt19937 rng(9);
    std::vector<double> x;
    if (const auto* m = singlecarrier::mode(mode)) {
        Mat<std::uint8_t> coded(2, static_cast<std::size_t>(m->coded_bits));
        for (auto& bit : coded.data) bit = rng() & 1;
        x = singlecarrier::modulate_coded(coded, *m, false);
    } else {
        const auto& spec = *config::submode(mode);
        const std::vector<Bytes> payloads(2, Bytes(static_cast<std::size_t>(codes::spec(spec).payload_bytes), 0x5A));
        x = modem::modulate(payloads, spec);
        x.erase(x.begin(), x.begin() + front::ofdm_samples());
    }
    x.insert(x.begin(), 2 * config::FS, 0.0);
    x.resize((x.size() / BLOCK + 20) * BLOCK, 0.0);
    std::normal_distribution<double> noise(0.0, 0.1);
    for (auto& v : x) v += noise(rng);
    return x;
}

// Bursts of a session never heard before, sent without their fronts (CAP_NOFRONT): data2g-monitor's receiver takes
// them, and so does a station that follows others' sessions, out of one of its own and whatever its single-carrier setting; one that doesn't, not.
void frontless() {
    check::current_step = "frontless";
    const auto heard = [](const std::string& mode, bool follow) {
        const auto x = frontless_audio(mode);
        EngineConfig c;
        c.seed = 1;
        Engine e("W1AW", c);
        e.set_single(false);
        e.set_follow(follow);
        monitor::Monitor m;
        std::string station, cli;
        e.set_on_burst([&](const BurstHeard& b) { station += b.submode + (b.lost ? "(lost) " : " "); });
        for (std::size_t i = 0; i < x.size(); i += BLOCK) {
            const auto block = std::span<const double>(x).subspan(i, BLOCK);
            e.step(block);
            for (const auto& d : m.feed(block, [](double) { return std::string("t"); })) cli += d.head;
        }
        check::is_true(cli.find(mode) != std::string::npos, mode + ": data2g-monitor: " + cli);
        return station;
    };
    for (const std::string mode : {"sc24-8-r2/3", "sc5-8-r2/3", "n10-qpsk-r1/2"}) {
        check::equal(heard(mode, true), mode + " ", mode + ", following");
        check::equal(heard(mode, false), std::string(), mode + ", not following");
    }
}

// Following leaves a session of our own alone: there, what is looked for without a front is set_nofront's to say.
void following_in_session() {
    check::current_step = "following, in a session";
    for (const bool nofront : {false, true}) {
        EngineConfig ca, cb;
        ca.seed = 81;
        cb.seed = 82;
        Engine a("W1AW", ca), b("K2XYZ", cb);
        b.set_nofront(nofront);
        b.set_follow(true);
        std::string got;
        b.set_on_burst([&](const BurstHeard& h) { got += h.submode + " "; });
        monitor::Monitor m;
        std::vector<Dump> dumps;
        b.listen();
        a.connect("K2XYZ", 2);
        g_feed = false;
        const auto up = [&] { return a.session().state == SessionState::CONNECTED && b.session().state == SessionState::CONNECTED; };
        check::is_true(run(a, b, m, dumps, 60, up, 11), "connected");
        g_feed = true;
        got.clear();
        const auto x = frontless_audio("n10-qpsk-r1/2");  // somebody else's, and a goes quiet
        for (std::size_t i = 0; i < x.size(); i += BLOCK) b.step(std::span<const double>(x).subspan(i, BLOCK));
        check::is_true(b.session().state == SessionState::CONNECTED, "still in the session");
        check::equal(got, nofront ? std::string("n10-qpsk-r1/2 ") : std::string(), nofront ? "fronts dropped: searched" : "fronts kept: not searched");
    }
}

int main() {
    check::report_crashes_instead_of_prompting();
    check::Watchdog dog(900, "test_monitor");
    units();
    nods();
    if (config::PROFILE == "hf") recommendations();
    senders();
    malformed_session_frames();
    if (config::PROFILE == "hf") {  // FM has no Hand calls, nor fronts to leave off
        frontless();
        following_in_session();
        show_of_hands(false, false);
        show_of_hands(true, true);
    }
    session();
    broadcast();
    later_format();
    own_side();
    own_resliced();
    late_start();
    compressed_gap();
    for (double snr : {2.0, 0.0, -2.0}) lossy(snr, static_cast<unsigned>(50 + snr));
    return check::report("test_monitor");
}
