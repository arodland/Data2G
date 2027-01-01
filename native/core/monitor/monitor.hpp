// A promiscuous receiver: every burst heard as a packet dump, whoever it is
// for (data2g-monitor, the GUI's Monitor window). Nothing here transmits.
//
// Everything on air is plain (docs/arq.md §2): the scrambler is unkeyed and
// a mask only decides whose CRC check passes. So a burst is read under every
// mask it might carry, in order: a broadcast group's (the control names it,
// docs/broadcast.md §2), mask 0 (CONNECT, CONNECT_ACK, CQ and ID frames),
// then each session key learned from a CONNECT or an ID frame, both
// directions. A connected-mode burst under a known key is followed as its
// receiver would: resends mapped from the other side's last ACK, each
// direction's codewords reassembled in seq order and inflated, so the dump
// shows the host bytes. A burst no mask fits is dumped raw, unverified.
//
// A Hand call (docs/arq.md §9) is shown with what it asks for, and the window
// it opens is read for its Hands. A round opened by a client's own frame can't
// be told from outside: its Hands are shown by the station that listens.
//
// A station that monitors while it works also shows the monitor its own
// bursts as it sends them (sent()), read from their payloads rather than
// heard: our side of a session is followed like any other.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "arq/engine.hpp"

namespace data2g::monitor {

using arq::Bytes;
using arq::ByteView;

enum class Format { TEXT, HEX };

struct Payload {
    std::string label;
    Bytes bytes;
    std::vector<bool> unknown;  // per byte: not known (copied from history never heard); empty: all known
    bool resent = false;  // session data shown before, sent again after an abandon (its label says so too)
};

// One burst: its description, then its payloads.
struct Dump {
    std::string head;  // lines, each ending in '\n'
    std::vector<Payload> payloads;
    bool tx = false;  // ours, sent (Monitor::sent), not heard
    int key = 0;      // the session whose key it was read under; 0: none
    bool another = false;  // ... heard, and one this station has sent nothing in
    std::string from;      // the station that sent it; "W1AW's session": one of the two; empty: not known
};

// Non-printables as <AB>, unknown bytes as <??>; a line break follows each <0A>.
std::string text_dump(ByteView b, const std::vector<bool>& unknown = {});
// As xxd: 16 bytes a line, offset, hex in pairs, then the bytes with dots
// for non-printables. Unknown bytes: ?? and ?.
std::string hex_dump(ByteView b, const std::vector<bool>& unknown = {});
// The dump, each payload line indented.
std::string render(const Dump& d, Format f);
// render()'s text in order, split where data sent again starts and ends: a view shows it in a colour of its own.
struct Part {
    std::string text;
    bool resent = false;
};
std::vector<Part> render_parts(const Dump& d, Format f);

class Monitor {
public:
    // Only who sent each burst, and in which session (Dump::from, key, another): what it carries isn't read, and no stream is followed.
    bool brief = false;

    // A burst the engine heard (BurstHeard::heard set unless lost), decoded
    // here. `when` starts the first line: the caller's clock.
    Dump burst(const arq::BurstHeard& b, const std::string& when);
    // A burst as its session read it (Engine::set_on_read), the session's
    // reads reused: nothing it decoded is decoded again. rx nullptr: lost.
    Dump burst(const arq::BurstHeard& b, arq::ModemRx* rx, const std::string& when);
    // A burst we transmitted (Engine::set_on_send), as it goes out. A nod is shown as the control-only burst
    // it stands for, marked as a nod.
    Dump sent(const arq::TxBurst& b, const std::string& when);
    // A nod heard (Engine::set_on_nod): the control-only burst it stands for, marked as a nod.
    Dump nod_heard(const arq::TxBurst& b, const std::string& when);

    // A Hand call heard (Engine::set_on_call), and a Hand window's round (Engine::set_on_hands), read here if it wasn't.
    Dump call_heard(const arq::CallHeard& c, const std::string& when);
    Dump hands(const arq::HandRound& r, const std::string& when);

    // Its own receiver, for the CLI: audio at FS -> the bursts it completes,
    // as (engine time s, dump). when(t) stamps each.
    std::vector<Dump> feed(std::span<const double> x, const std::function<std::string(double t)>& when);

private:
    struct Pair {
        std::string caller, callee;  // direction 0's and 1's station; empty: not known
        std::string id;              // heard in an ID frame for this key; its side unknown if both of these are
        std::uint64_t seen = 0;      // when last heard (seen_)
        // from its CONNECT, then its CONNECT_ACK: the bandwidth cap, and whether both take the single-carrier modes,
        // which decide what a recommendation code means (modes.hpp rec_number); nullopt: not heard
        int cap = 0, caps = 0;
        std::optional<bool> single;
        bool ours = false;  // this station sent in it (Monitor::sent)
    };
    // Where a direction's stream stands between two codewords. An abandon
    // goes back to it (Side::before).
    struct Stream {
        // The deflate history as the sender has it (at most HIST), and which
        // of its bytes were never heard. After a gap it is HIST long, and
        // zdict_sure says whether the sender's is too (else ZDICT's place in
        // the window is unknown as well).
        Bytes hist;
        std::vector<bool> unk;
        bool zdict_sure = true;
        std::int64_t plain = 0;  // bytes delivered, padding included
        // Record framing: framed, with `left` bytes of the current record to
        // come; unframed after a gap, until zero padding ends a codeword.
        bool framed = true;
        int left = 0;
        std::int64_t pos = 0;  // bytes shown since the last gap
    };
    // One direction of a session: what its station has said it holds, and
    // the stream it sends, as reassembled here.
    struct Side : Stream {
        std::map<int, std::pair<int, std::set<int>>> snaps;  // its burst seq -> (cum, received above it), 7-bit
        arq::RxSide rx;  // cum, the codewords held above it, comp_seqs
        bool started = false;
        bool fresh = false;  // its CONNECT was heard: the stream starts empty, history and framing known
        int epoch = 0;
        bool epoch_known = false;
        std::map<std::int64_t, arq::SoftEntry> soft;  // resends' soft bits, combined (IR) until one decodes
        std::map<std::int64_t, Stream> before;  // seq -> the stream before it: the last WINDOW delivered since a gap
        std::int64_t high = 0;  // the furthest pos shown: what is shown below it was sent again
        struct Shown {
            Payload p;
            bool raw = false;  // holds bytes shown unframed
        };
        std::vector<Shown> out;  // delivered, not yet in a dump: new and resent data apart
    };

    std::string who(int key, int direction) const;
    std::string sender(int key, int direction) const;  // Dump::from
    void learn(int key, const std::string& caller = {}, const std::string& callee = {}, const std::string& id = {});
    void read(arq::PlainRx& rx, Dump& d);
    bool broadcast(arq::PlainRx& rx, Dump& d);
    bool keyed(arq::PlainRx& rx, Dump& d);
    void connect_frame(ByteView body, Dump& d);
    void session_frame(const Bytes& body, int key, int direction, Dump& d);
    void arq_burst(arq::PlainRx& rx, const arq::Control& ctl, int key, int direction, int dup, Dump& d);
    void start(Side& s, std::int64_t cum);
    void forget(Side& s);  // history and framing lost: a gap, or a stream joined late
    void take(Side& s, const Bytes& plain, const std::vector<bool>& unknown);  // a codeword's stream bytes, in order
    void deliver(Side& s, int key, int direction, std::int64_t seq, Bytes p, bool comp, Dump& d);
    void skip(Side& s, int key, int direction, std::int64_t to, Dump& d);  // jump the stream to `to` over what wasn't heard
    void rewind(Side& s, int key, int direction, std::int64_t to, Dump& d);  // re-sliced from `to`, below what was shown
    void flush(Side& s, int key, int direction, Dump& d);                  // its delivered bytes -> payloads

    std::map<int, Pair> keys_;                            // session key -> its stations
    std::map<int, std::pair<std::string, std::string>> connects_;  // CONNECT nonce -> (caller, callee)
    std::map<std::pair<int, int>, Side> sides_;           // (key, direction)
    std::uint64_t seen_ = 0;
    std::unique_ptr<receiver::Receiver> receiver_;        // feed()'s, made on first use
    std::vector<double> tail_;                            // feed()'s last audio, ending at sample fed_
    std::int64_t fed_ = 0;
    std::optional<arq::CallWindow> window_;               // feed()'s last heard call's
};

}  // namespace data2g::monitor
