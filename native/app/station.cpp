#include "station.hpp"

#include <QHostAddress>
#include <QHostInfo>
#include <QTcpSocket>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <ctime>
#include <functional>
#include <future>
#include <utility>
#include <variant>

#include "arq/engine.hpp"
#include "arq/sounding.hpp"
#include "modem/modem.hpp"
#ifdef __linux__
#include <pthread.h>
#endif
#include "app/realtime.hpp"
#include "app/settings.hpp"
#include "app/tcp_servers.hpp"
#include "app/transmitter.hpp"
#include "audio/audio.hpp"
#include "audio/fifo.hpp"
#include "audio/pipe.hpp"
#include "audio/thread.hpp"
#include "codes/codes.hpp"
#include "generated/config.hpp"
#include "host/host.hpp"
#include "kisslink/kisslink.hpp"
#include "monitor/monitor.hpp"
#include "rig/controller.hpp"
#include "rig/keyer.hpp"

#ifdef DATA2G_HAVE_AUDIO
#include "audio/card.hpp"
#include "audio/keeper.hpp"
#endif
#ifdef DATA2G_HAVE_RIG
#include "rig/hamlib/hamlib.hpp"
#endif
#ifdef DATA2G_HAVE_TCI
#include "app/tci.hpp"
#else
namespace data2g::app {
class Tci {};  // never made: start() refuses --tci
}  // namespace data2g::app
#endif

namespace data2g::app {

#ifdef DATA2G_HAVE_AUDIO
struct Station::SoundCard {
    std::unique_ptr<audio::CaptureKeeper> cap;
    std::unique_ptr<audio::PlaybackKeeper> play;
};
#else
struct Station::SoundCard {};
#endif

namespace {

#ifdef DATA2G_HAVE_AUDIO
constexpr double LIST_TIMEOUT_S = 3.0;

// How a Keeper opens the `kind` ("input", "output") device `want`: the one it asks for, and from then on that same
// one. Owns what it uses: a Keeper's device threads can outlive the station.
template <class Device, class Keeper>
typename Keeper::Open opener(std::vector<audio::DeviceInfo> (*list)(), std::string want, std::string kind, int rate, audio::card::Report report) {
    struct Chosen {
        std::vector<audio::DeviceInfo> listing;
        std::size_t i;
    };
    auto first = std::make_shared<std::optional<Chosen>>();
    return [=](typename Keeper::Fifo& fifo) -> typename Keeper::Opened {
        const auto devices = list();
        std::optional<std::size_t> i;
        if (*first) {
            const auto& was = (*first)->listing[(*first)->i];
            i = audio::find_again(devices, was, (*first)->listing);
            if (!i) throw std::runtime_error("no device \"" + was.name + "\"");
        } else if ((i = audio::select_device(devices, want, kind))) {
            first->emplace(Chosen{devices, *i});
        }
        auto d = std::make_shared<Device>(i, rate, fifo, report);
        return {d, d->device_name() + " (" + std::to_string(d->channels()) + " ch)"};
    };
}
#endif

QHostAddress resolve(const std::string& name) {
    QHostAddress a;
    if (a.setAddress(QString::fromStdString(name))) return a;
    const QHostInfo info = QHostInfo::fromName(QString::fromStdString(name));
    for (const QHostAddress& x : info.addresses())
        if (x.protocol() == QAbstractSocket::IPv4Protocol) return x;
    if (!info.addresses().isEmpty()) return info.addresses().first();
    throw std::runtime_error("can't resolve " + name);
}

constexpr std::size_t MAX_BURSTS = 256;  // kept for a front end that polls slowly (or never: data2g-host)
constexpr std::size_t TAP_SAMPLES = 4096;

}  // namespace

// The monitor's decoder: bursts heard and sent, from the session stage, in
// order, on a thread of its own so its decodes never delay the session's. It
// names each burst's sender for the burst log, and with monitoring on dumps it.
struct Station::MonitorThread {
    struct Heard {  // as the session read it
        arq::BurstHeard b;
        std::shared_ptr<arq::ModemRx> rx;
        std::uint64_t held;  // its burst log entry waits for this (Station::finish_burst); 0: it doesn't
    };
    struct NodHeard {
        arq::TxBurstPtr standing;  // the control-only burst a nod heard stands for (Engine::set_on_nod)
    };
    using Burst = std::variant<Heard, arq::TxBurstPtr, NodHeard, arq::CallHeard, arq::HandRound>;
    std::function<void(std::uint64_t held, const monitor::Dump& d)> done;
    monitor::Monitor m;
    std::mutex mu;
    std::condition_variable cv;
    struct Item {
        Burst b;
        std::string when;
        bool dump;  // else only who sent it (monitor::Monitor::brief)
    };
    std::deque<Item> in;
    std::deque<monitor::Dump> out;
    bool stop = false;
    std::thread thread{[this] { run(); }};  // last: everything above is ready

    explicit MonitorThread(std::function<void(std::uint64_t, const monitor::Dump&)> f) : done(std::move(f)) {}
    ~MonitorThread() {
        {
            std::lock_guard lock(mu);
            stop = true;
        }
        cv.notify_one();
        thread.join();
    }
    bool push(Burst b, bool dump) {  // false: too far behind, not taken
        const auto now = std::chrono::system_clock::now();
        const std::time_t t = std::chrono::system_clock::to_time_t(now);
        const std::tm tm = local_tm(t);
        char when[16];
        std::strftime(when, sizeof when, "%H:%M:%S", &tm);
        std::lock_guard lock(mu);
        if (in.size() >= MAX_BURSTS) return false;  // ponytail: a decoder this far behind loses bursts (shown as gaps)
        in.push_back({std::move(b), when, dump});
        cv.notify_one();
        return true;
    }
    void run() {
        std::unique_lock lock(mu);
        while (true) {
            cv.wait(lock, [this] { return stop || !in.empty(); });
            if (stop) return;
            auto [b, when, dump] = std::move(in.front());
            in.pop_front();
            lock.unlock();
            monitor::Dump d;
            m.brief = !dump;
            if (auto* t = std::get_if<arq::TxBurstPtr>(&b)) d = m.sent(**t, when);
            else if (auto* nh = std::get_if<NodHeard>(&b)) d = m.nod_heard(*nh->standing, when);
            else if (auto* c = std::get_if<arq::CallHeard>(&b)) d = m.call_heard(*c, when);
            else if (auto* r = std::get_if<arq::HandRound>(&b)) d = m.hands(*r, when);
            else {
                auto& h = std::get<Heard>(b);
                d = m.burst(h.b, h.rx.get(), when);
                if (h.held) done(h.held, d);
            }
            lock.lock();
            if (!dump) continue;
            out.push_back(std::move(d));
            if (out.size() > MAX_BURSTS) out.pop_front();
        }
    }
};

// What the session stage hands the owner after a command or a block.
struct Station::Outbox {
    std::vector<std::pair<std::string, std::uint64_t>> cmd;  // (line, client it is for; 0: all)
    arq::Bytes data;
    std::vector<std::string> refs;  // REF lines for KISS REFS ON clients, ahead of kiss
    std::vector<kisslink::RxBurst> kiss;  // (port, frame, cmd)s heard, by burst with its mode
    std::vector<std::pair<int, std::int64_t>> acks;  // (port, ACKMODE id) gone out
    unsigned dial = 0;     // data goes to ACCEPT's connection of this dial generation (0: the data port)
    unsigned hang_up = 0;  // then that connection closes: its session is over
};

// ACCEPT: the session stage waits for the owner's thread to connect, at most
// host::DIAL_TIMEOUT_S; a connection made after it gave up is closed.
struct Station::Dial {
    std::mutex mu;
    std::condition_variable cv;
    std::optional<bool> up;
    bool abandoned = false;
};

// --- the station -------------------------------------------------------------------------

Station::Station(Args a) : a_(std::move(a)), rate_(config::FS), tap_(TAP_SAMPLES, 0.0) {}

Station::~Station() { stop(); }

// `asker`: the client whose command produced what the host has queued. That is its reply and goes to it alone,
// except DISCONNECTED (ABORT's), which is news for every client. 0: everything is for all.
void Station::flush(std::uint64_t asker) {
    Outbox o;
    for (auto& line : host_->out_cmd) {
        const auto to = line.starts_with("DISCONNECTED") ? 0 : asker;
        o.cmd.emplace_back(std::move(line), to);
    }
    host_->out_cmd.clear();
    o.data.swap(host_->out_data);
    o.refs.swap(host_->out_kiss_refs);
    o.kiss = engine_->take_kiss_bursts();
    o.acks = link_->take_acks();
    o.dial = dial_live_;
    if (const auto st = engine_->session().state;
        dial_live_ && st != arq::SessionState::CONNECTED && st != arq::SessionState::DISCONNECTING)
        o.hang_up = std::exchange(dial_live_, 0u);
    if (o.cmd.empty() && o.data.empty() && o.refs.empty() && o.kiss.empty() && o.acks.empty() && !o.hang_up) return;
    QMetaObject::invokeMethod(&ctx_, [this, o = std::move(o)] { deliver(o); }, Qt::QueuedConnection);
}

void Station::note_link() {
    auto& s = engine_->session();
    LinkStatus l;
    l.state = s.state;
    l.peer = s.peer;
    l.cap = s.cap;
    if (s.station) {
        const auto st = s.stats();
        l.tx_bytes = st.at("tx_bytes");
        l.rx_bytes = st.at("rx_bytes");
    }
    if (const auto& tx = engine_->tx()) mode_ = tx->burst->submode;
    l.mode = mode_;
    std::lock_guard lock(status_mu_);
    link_status_ = std::move(l);
    sounding_.sending = engine_->sounding();
    if (sounding_.sending) {
        sounding_.elapsed_s = static_cast<double>(engine_->tx()->pos) / config::FS;
        sounding_.total_s = static_cast<double>(engine_->tx()->audio->size()) / config::FS;
    }
}

void Station::deliver(const Outbox& o) {
    if (cmd_)
        for (const auto& [line, to] : o.cmd) cmd_->send(QByteArray::fromStdString(line + "\r"), to);
    const QByteArray data(reinterpret_cast<const char*>(o.data.data()), static_cast<qsizetype>(o.data.size()));
    if (o.dial) {
        if (dialed_ && dialed_gen_ == o.dial && !data.isEmpty()) dialed_->write(data);
    } else if (data_ && !data.isEmpty()) {
        data_->send(data);
    }
    if (o.hang_up && dialed_gen_ == o.hang_up) hang_up();
    if (kiss_) {
        for (const auto& line : o.refs) kiss_->send_ref(line);  // same socket, ahead of the frames
        for (const auto& [mode, frames] : o.kiss) {
            kiss_->send_rxmode(mode);  // to its RXMODE ON clients, ahead of the burst's frames
            for (const auto& [port, f, cmd] : frames)
                if (cmd == kisslink::FROM)  // the burst's sender: to its RXFROM ON clients (docs/broadcast.md §5)
                    kiss_->send_from(std::string(f.begin(), f.end()), port);
                else
                    kiss_->broadcast(f, port, cmd);
        }
        for (const auto& [port, id] : o.acks) kiss_->send_ack(id, port);
    }
}

void Station::hang_up() {
    if (!dialed_) return;
    dialed_->disconnect(&ctx_);
    dialed_->disconnectFromHost();  // after what is written
    dialed_->deleteLater();
    dialed_ = nullptr;
}

void Station::dial(const std::string& host, int port, unsigned gen, std::shared_ptr<Dial> d) {
    hang_up();  // a session before (a peer that reconnected)
    auto* s = new QTcpSocket(&ctx_);
    dialed_ = s;
    dialed_gen_ = gen;
    auto settle = [this, s, d](bool up) {
        std::unique_lock lock(d->mu);
        if (d->up) return;
        if (d->abandoned) {
            lock.unlock();
            if (up && dialed_ == s) hang_up();
            return;
        }
        d->up = up;
        d->cv.notify_all();
    };
    QObject::connect(s, &QTcpSocket::connected, &ctx_, [settle] { settle(true); });
    QObject::connect(s, &QTcpSocket::errorOccurred, &ctx_, [this, s, settle](QAbstractSocket::SocketError) {
        logf(WARNING, "ACCEPT: %s", s->errorString().toStdString().c_str());
        settle(false);
    });
    QObject::connect(s, &QTcpSocket::readyRead, &ctx_, [this, s, gen] {
        const QByteArray d = s->readAll();
        engine_->post([this, gen, b = arq::Bytes(d.begin(), d.end())] {
            if (dial_live_ == gen) host_->data_in(b);
            flush();
        });
    });
    QObject::connect(s, &QTcpSocket::disconnected, &ctx_, [this, s, gen] {
        if (dialed_ == s) hang_up();
        engine_->post([this, gen] {
            if (dial_live_ != gen) return;
            logf(INFO, "ACCEPT: the far end closed: disconnecting");
            engine_->disconnect();
            flush();
        });
    });
    s->connectToHost(QString::fromStdString(host), static_cast<quint16>(port));
}

void Station::watch_counters() {
    if (const auto n = cap_->overflows(); n != overflows_) {
        overflows_ = n;
        logf(WARNING, "RX audio overflow (%llu)", static_cast<unsigned long long>(n));
    }
    if (const auto n = play_->underruns(); n != underruns_) {
        underruns_ = n;
        logf(WARNING, "TX audio underrun (%llu)", static_cast<unsigned long long>(n));
    }
    if (const auto n = cap_->late_events(); n != late_) {
        late_ = n;
        logf(WARNING, "RX audio %.1f s behind the card", cap_->backlog_s());
    }
    if (const auto n = cap_->dropped(); n != dropped_) {
        logf(WARNING, "RX audio: %llu samples dropped, the capture FIFO full", static_cast<unsigned long long>(n - dropped_));
        dropped_ = n;
    }
}

void Station::tap(std::span<const double> x, bool tx) {
    std::lock_guard lock(tap_mu_);
    for (double v : x) tap_[tapped_++ % tap_.size()] = v;
    tap_tx_ = tx;
}

std::vector<double> Station::input_tail(std::size_t n, std::uint64_t* total, bool* tx) const {
    std::lock_guard lock(tap_mu_);
    n = std::min({n, tap_.size(), static_cast<std::size_t>(tapped_)});
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = tap_[(tapped_ - n + i) % tap_.size()];
    if (total) *total = tapped_;
    if (tx) *tx = tap_tx_;
    return out;
}

LinkStatus Station::link() const {
    std::lock_guard lock(status_mu_);
    return link_status_;
}

void Station::abort_session() {
    if (!running_) return;
    engine_->post([this] {
        if (host_->abort_session()) flush();
    });
}

void Station::start_sounding(const std::string& set, int rounds, bool unkey) {
    const auto refuse = [this](const std::string& why) {
        log_line(WARNING, "sounding not sent: " + why);
        std::lock_guard lock(status_mu_);
        sounding_.refused = why;
    };
    if (config::PROFILE != "hf") return refuse("HF only");
    if (!running_) return refuse("the modem is stopped");
    const std::string call = a_.mycall.value_or("");
    if (call.empty() || call == "NOCALL") return refuse("no callsign is set");
    if (a_.tx_const_env) return refuse("it includes OFDM modes, and this station is set to constant-envelope TX only");
    // a block (0.1 s): what the engine's clock rounds a key-up down by
    const double held = (a_.ptt_on_delay_ms + a_.ptt_off_delay_ms + a_.tx_lead_ms) / 1000.0 + 0.1;
    if (unkey && arq::sounding::GAP_S + arq::sounding::PTT_S - held < MIN_UNKEYED_S)
        return refuse("the PTT delays are too long to unkey between bursts");
    engine_->post([this, refuse, call, set, rounds, unkey] {
        try {
            engine_->send_sounding(call, set, rounds, unkey);
            std::lock_guard lock(status_mu_);
            sounding_.refused.clear();
        } catch (const std::exception& e) {
            refuse(e.what());
        }
    });
}

void Station::cancel_sounding() {
    if (running_) engine_->post([this] { engine_->cancel_sounding(); });
}

SoundingStatus Station::sounding() const {
    std::lock_guard lock(status_mu_);
    return sounding_;
}

double Station::sounding_seconds(const std::string& set, int rounds) const {
    return static_cast<double>(arq::sounding::samples(a_.mycall.value_or("NOCALL"), set, rounds)) / config::FS;
}

bool Station::update(const Args& b) {
    if (!running_ || needs_restart(a_, b)) return false;
    const Args a = std::exchange(a_, b);
    tx_->set_gain(std::pow(10.0, b.output_volume / 20));
    tx_->set_off_delay(b.ptt_off_delay_ms / 1000.0);
    codes::set_ldpc_iters(b.decoder_effort);
    if (b.live_constellation != a.live_constellation) {
        live_asked_ = false;  // on: the next take_constellation asks
        if (!b.live_constellation) engine_->set_preview(false);
    }
    engine_->set_sense(b.busy_sense);
    const bool rec = b.record != a.record || (b.record && b.record_dir != a.record_dir);
    engine_->post([this, a, b, dir = rec ? std::optional(record_path(b)) : std::nullopt] {
        auto& e = *engine_;
        host_->output_volume = b.output_volume;
        e.set_ptt_delay(b.ptt_on_delay_ms / 1000.0);
        e.set_tx_prebuffer(b.tx_prebuffer_ms / 1000.0);
        e.set_noise_rule(b.noise_rule);
        e.channel_estimator = b.channel_estimator;
        e.cw_id = b.cw_id;
        e.cw_wpm = b.cw_wpm;
        modem::set_tx_path(b.tx_path);  // process-wide, read at each burst's modulation
        e.set_nods(b.nods);
        e.set_nofront(b.drop_fronts);
        e.set_single(b.single_carrier);
        e.set_tx_const_env(b.tx_const_env);
        e.set_rate_margin(b.rate_margin);
        if (b.mycall != a.mycall) {
            try {
                e.set_call(b.mycall.value_or("NOCALL"), e.aliases());
            } catch (const std::invalid_argument&) {
                log_line(WARNING, "mycall " + b.mycall.value_or("") + ": not a callsign; kept " + e.call());
            }
        }
        if (dir) {
            try {
                e.set_record_dir(*dir);
                logf(INFO, "recording to %s", dir->empty() ? "(off)" : dir->c_str());
            } catch (const std::exception& ex) {
                log_line(ERROR, std::string("recording off: ") + ex.what());
            }
        }
    });
    return true;
}

void Station::set_monitor(bool on, bool follow) {
    monitor_on_ = on;
    follow_ = on && follow;
    if (engine_) engine_->set_follow(follow_);
}

std::vector<monitor::Dump> Station::take_dumps() {
    if (!monitor_) return {};
    std::lock_guard lock(monitor_->mu);
    std::vector<monitor::Dump> out(std::make_move_iterator(monitor_->out.begin()), std::make_move_iterator(monitor_->out.end()));
    monitor_->out.clear();
    return out;
}

std::vector<BurstLogEntry> Station::take_bursts() {
    std::lock_guard lock(status_mu_);
    std::vector<BurstLogEntry> out;
    for (; !bursts_.empty() && !bursts_.front().second; bursts_.pop_front()) out.push_back(std::move(bursts_.front().first));
    return out;
}


void Station::log_burst(bool held) {
    held_ = held ? ++last_held_ : 0;
    bursts_.emplace_back(reading_, held_);
    if (bursts_.size() > MAX_BURSTS) bursts_.pop_front();
}

void Station::finish_burst(std::uint64_t id, const monitor::Dump& d) {
    std::lock_guard lock(status_mu_);
    for (auto& [b, held] : bursts_)
        if (held == id) b.another = d.another && !b.decoded, b.from = d.from, held = 0;
}

std::optional<RxConstellation> Station::take_constellation() {
    if (!live_asked_ && engine_ && a_.live_constellation) {
        live_asked_ = true;
        engine_->set_preview(true);  // only a front end that shows it pays for it
    }
    std::lock_guard lock(status_mu_);
    return std::exchange(constellation_, std::nullopt);
}

bool Station::busy() const { return engine_ && engine_->channel_busy(); }

#ifdef DATA2G_HAVE_AUDIO
AudioDevices audio_devices() {
    auto p = std::make_shared<std::promise<AudioDevices>>();
    auto f = p->get_future();
    std::thread([p] {
        try {
            p->set_value({audio::card::input_devices(), audio::card::output_devices()});
        } catch (...) {
            p->set_exception(std::current_exception());
        }
    }).detach();
    if (f.wait_for(std::chrono::duration<double>(LIST_TIMEOUT_S)) != std::future_status::ready)
        throw std::runtime_error("timed out listing audio devices");
    return f.get();
}
#endif

std::string Station::audio_trouble() const {
#ifdef DATA2G_HAVE_AUDIO
    if (card_) {
        const bool in = card_->cap && card_->cap->lost(), out = card_->play && card_->play->lost();
        if (in || out) return std::string("audio ") + (in && out ? "input and output" : in ? "input" : "output") + " stopped, reopening";
    }
#endif
    return "";
}

AudioCounters Station::counters() const {
    if (!cap_ || !play_) return {};
    return {cap_->overflows(), play_->underruns(), cap_->late_events(), cap_->dropped(), cap_->backlog_s(),
            engine_ ? engine_->decode_dropped() : 0};
}

// The receive thread: capture block in, engine step, burst out to the transmit thread. It runs the engine's
// acquisition (and, with no decode worker, the decode) and so can be busy for a long stretch; nothing it does
// is on the transmitter's path.
void Station::engine_loop() {
#ifdef __linux__
    pthread_setname_np(pthread_self(), "d2g-engine");  // visible in top -H and tools/sample_threads.py
#endif
    const std::size_t block = config::FS / 10;
    int slow = 0;
    // Every 10 s at DEBUG: where the loop spends its time. A backlog that grows while "read" is ~0 and "step" is
    // small means the time goes between the two (tap, hand-over); a large "step" with low CPU means it waits.
    using clk = std::chrono::steady_clock;
    const auto secs = [](clk::duration d) { return std::chrono::duration<double>(d).count(); };
    clk::duration read_t{}, step_t{}, step_max{};
    int blocks = 0;
    auto window = clk::now();
    try {
        while (!stop_) {
            const auto r0 = clk::now();
            auto x = cap_->read(block);
            read_t += clk::now() - r0;
            if (!x) break;
            const std::vector<double> heard = *x;
            if (tx_->active()) std::fill(x->begin(), x->end(), 0.0);  // the radio's receive audio is muted while it transmits
            const auto t0 = std::chrono::steady_clock::now();
            auto out = engine_->step(*x);
            // the waterfall shows what we send while we send it (the radio's
            // RX audio is muted then), what we hear otherwise
            if (out.ptt && out.audio.size() == heard.size()) tap(out.audio, true);
            else tap(heard, false);
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (took > static_cast<double>(block) / config::FS) {
                ++slow;
                logf(DEBUG, "step took %.2f s (%d slow)", took, slow);
            }
            step_t += std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(took));
            step_max = std::max(step_max, std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(took)));
            ++blocks;
            if (const auto now = clk::now(); now - window >= std::chrono::seconds(10)) {
                logf(DEBUG, "engine loop: %d blocks in %.1f s, read wait %.2f s, step %.2f s (max %.2f), backlog %.2f s", blocks,
                     secs(now - window), secs(read_t), secs(step_t), secs(step_max), cap_->backlog_s());
                read_t = step_t = step_max = {};
                blocks = 0;
                window = now;
            }
            if (out.tx_abort) tx_->abort();
            // the burst's first sample is this block's first: the block, and what was captured since, behind real time
            if (out.tx_burst) tx_->submit(std::move(out.tx_burst), cap_->backlog_s() + static_cast<double>(block) / config::FS, out.tx_from, out.tx_to);
            watch_counters();
            if (a_.rx_stall_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(a_.rx_stall_ms));
        }
    } catch (const std::exception& e) {
        logf(CRITICAL, "engine thread: %s", e.what());
        failed_ = true;
        tx_->abort();  // never leave the radio transmitting
    }
}

// PTT ON/OFF to the command clients from the transmit thread, at the moment the rig is keyed or released: a client
// that controls the rig itself follows these, so they cannot wait for (or come from) the engine's block step.
void Station::announce_ptt(bool on) {
    Outbox o;
    o.cmd.emplace_back(on ? "PTT ON" : "PTT OFF", 0);
    QMetaObject::invokeMethod(&ctx_, [this, o = std::move(o)] { deliver(o); }, Qt::QueuedConnection);
}

bool Station::ptt() const { return tx_ && tx_->ptt(); }

std::optional<double> Station::rig_frequency() const {
#ifdef DATA2G_HAVE_TCI
    if (tci_) return tci_->frequency_hz();
#endif
    return rig_ ? rig_->frequency_hz() : std::nullopt;
}

bool Station::rig_open() const { return running_ && rig_ && rig_->is_open(); }

std::future<void> Station::test_ptt() {
    if (!rig_open()) throw rig::RigError("the modem has no rig open");
    {
        std::lock_guard lock(status_mu_);
        const auto s = link_status_.state;
        if (s == arq::SessionState::CONNECTING || s == arq::SessionState::CONNECTED || s == arq::SessionState::DISCONNECTING)
            throw rig::RigError("a session is under way");
        if (sounding_.sending) throw rig::RigError("a sounding is being sent");
    }
    return tx_->test_ptt();
}

std::future<rig::RigReading> Station::read_rig() {
    if (!rig_open()) throw rig::RigError("the modem has no rig open");
    return rig_->read();
}

void Station::start() {
    if (running_) return;
    try {
        stop_ = false;
        failed_ = false;
        link_ = std::make_unique<kisslink::KissLink>(kiss_cap(a_.kiss_bw), a_.broadcast_mode.value_or(""));
        link_->senders = true;  // each burst's sender, for the KISS port's RXFROM ON clients (docs/broadcast.md §5)
        link_->busy_limit_s = a_.kiss_busy_limit;
        monitor_ = std::make_unique<MonitorThread>([this](std::uint64_t held, const monitor::Dump& d) { finish_burst(held, d); });
        arq::EngineConfig cfg;
        cfg.ptt_delay_s = a_.ptt_on_delay_ms / 1000.0;
        cfg.tx_prebuffer_s = a_.tx_prebuffer_ms / 1000.0;
        cfg.record_dir = record_path(a_);
        cfg.record_async = true;  // a slow disk must not delay a decode or an ACK
        cfg.min_header_score = a_.min_header_score;
        cfg.kiss = link_.get();
        cfg.stats_interval_s = a_.stats_interval;
        cfg.noise_rule = a_.noise_rule;
        cfg.dd_budget_s = a_.dd_budget;
        cfg.worker = a_.decode_worker;
        codes::set_ldpc_iters(a_.decoder_effort);  // process-wide: every decoder this station runs
        engine_ = std::make_unique<arq::Engine>(a_.mycall.value_or("NOCALL"), cfg);
        engine_->cw_id = a_.cw_id;
        engine_->cw_wpm = a_.cw_wpm;
        modem::set_tx_path(a_.tx_path);  // process-wide: every burst this station modulates
        engine_->channel_estimator = a_.channel_estimator;
        engine_->hand_round = a_.hand_decoder;
        engine_->pending = a_.pending;
        engine_->set_nods(a_.nods);
        engine_->set_nofront(a_.drop_fronts);
        engine_->set_single(a_.single_carrier);
        engine_->set_follow(follow_);
        engine_->set_tx_const_env(a_.tx_const_env);
        engine_->set_rate_margin(a_.rate_margin);
        engine_->set_sense(a_.busy_sense);
        host_ = std::make_unique<host::Host>(*engine_, a_.buffer_credit < 0 ? std::nullopt : std::optional<int>(a_.buffer_credit));
        host_->output_volume = a_.output_volume;
        host_->announce_ptt = false;  // the Transmitter tells the clients, as it keys and unkeys the rig
        host_->dial = [this](const host::Addr& addr) {
            const unsigned gen = ++dial_gen_;
            auto d = std::make_shared<Dial>();
            QMetaObject::invokeMethod(&ctx_, [this, addr, gen, d] { dial(addr.host, addr.port, gen, d); }, Qt::QueuedConnection);
            std::unique_lock lock(d->mu);
            // ponytail: holds the session stage up to DIAL_TIMEOUT_S; fine for a local server
            if (!d->cv.wait_for(lock, std::chrono::duration<double>(host::DIAL_TIMEOUT_S), [&] { return d->up.has_value(); })) {
                d->abandoned = true;
                logf(WARNING, "ACCEPT: no connection to %s:%d within %.1f s", addr.host.c_str(), addr.port, host::DIAL_TIMEOUT_S);
                return false;
            }
            if (*d->up) dial_live_ = gen;
            return *d->up;
        };
        engine_->set_after_block([this](bool ptt) {
            host_->after_step(ptt);
            note_link();
            flush();
        });
        engine_->set_on_preview([this](const arq::BurstPreview& p) {
            if (p.dropped) {  // the modem gave up on it, no burst to follow: lost
                std::lock_guard lock(status_mu_);
                if (constellation_ && constellation_->live) {
                    constellation_->live = false;
                    constellation_->lost = true;
                }
                live_.reset();
                return;
            }
            auto plot = rx_constellation(p);
            if (!plot_visible(plot)) return;  // nothing to show yet: keep the last plot
            std::lock_guard lock(status_mu_);
            constellation_ = plot;
            live_ = std::move(plot);
        });
        engine_->set_on_burst([this](const arq::BurstHeard& b) {
            mode_ = b.submode;
            auto plot = rx_constellation(b);
            std::lock_guard lock(status_mu_);
            if (plot && plot_visible(*plot)) constellation_ = std::move(plot);
            else if (live_) {  // lost, or nothing on the plot: the live view stays (lost ones marked)
                constellation_ = std::move(live_);
                constellation_->live = false;
                constellation_->lost = b.lost;
            }
            live_.reset();
            reading_ = {std::chrono::system_clock::now(), b.submode, b.n_cw, b.lost, b.snr_db};
            if (b.lost) log_burst();  // else once read (on_decoded)
        });
        // the monitor reads what the session read, on its own thread
        engine_->set_on_read([this](const arq::BurstHeard& b, std::shared_ptr<arq::ModemRx> rx) {
            if (rx)
                if (auto plot = rx_constellation(*rx); plot && plot_visible(*plot)) {
                    std::lock_guard lock(status_mu_);
                    constellation_ = std::move(plot);
                }
            const auto held = std::exchange(held_, 0);
            if ((rx || monitor_on_) && monitor_->push(MonitorThread::Heard{b, std::move(rx), held}, monitor_on_)) return;
            if (held) finish_burst(held, {});
        });
        engine_->set_on_send([this](const arq::TxBurstPtr& b) {
            monitor_->push(b, monitor_on_);  // always: whose sessions are ours, and with whom
        });
        engine_->set_on_nod([this](const arq::TxBurstPtr& b) {
            if (monitor_on_) monitor_->push(MonitorThread::NodHeard{b}, true);
        });
        engine_->set_on_call([this](const arq::CallHeard& c) {
            if (monitor_on_) monitor_->push(c, true);
        });
        engine_->set_on_hands([this](arq::HandRound r) {
            if (monitor_on_) monitor_->push(std::move(r), true);
        });
        engine_->set_on_decoded([this](int decoded, int failed) {
            reading_.decoded = decoded;
            reading_.failed = failed;
            std::lock_guard lock(status_mu_);
            log_burst(true);  // (on_read comes next, for the same burst)
        });
        auto post = [this](std::function<void()> f) {
            engine_->post([this, f = std::move(f)] {
                f();
                flush();  // replies at once, not after the next block (clients time out at ~2 s)
            });
        };

        {
            const QHostAddress addr = resolve(a_.listen);
            cmd_ = std::make_unique<Port>(
                addr, a_.command_port, true,
                [this, post](const QByteArray& line, std::uint64_t client) {
                    std::string text;  // ascii, as host.py decodes it (others replaced)
                    for (unsigned char c : line) text += c < 128 ? static_cast<char>(c) : '?';
                    logf(INFO, "command: %s", text.c_str());
                    post([this, text, client, peer = cmd_->peer(client)] {
                        flush();  // what was already pending goes first, to everyone
                        host_->command(text, peer);
                        if (tx_) tx_->set_gain(std::pow(10.0, host_->output_volume / 20));  // TXPOWER
                        flush(client);  // the reply goes to the client that asked
                    });
                },
                [post, this] { post([this] { host_->client_gone(); }); }, true);
            data_ = std::make_unique<Port>(addr, a_.command_port + 1, false, [this, post](const QByteArray& d, std::uint64_t) {
                arq::Bytes b(d.begin(), d.end());
                post([this, b = std::move(b)] { host_->data_in(b); });
            });
        }
        kiss_ = std::make_unique<KissServer>(
            resolve(a_.listen), a_.kiss_port,
            [this, post](int port, tnc::Bytes f, std::optional<std::int64_t> ack, int cmd) {
                post([this, port, ack, cmd, f = std::move(f)]() mutable { link_->enqueue(std::move(f), port, ack, cmd); });
            },
            [this, post](int cmd, tnc::Bytes p, int port) { post([this, cmd, port, p = std::move(p)] { link_->command(cmd, p, port); }); });

        // PTT
        rig::Keyer::Ptt ptt;
        rig::Keyer::MustRelease must_release;
        if (a_.rig && !a_.tci) {
#ifdef DATA2G_HAVE_RIG
            if (a_.rig_debug) rig::set_debug_sink([](const std::string& line) { log_line(INFO, "hamlib: " + line); });
            const bool polling = a_.rig_poll_interval > 0 && a_.rig_model != rig::MODEL_NONE;  // no CAT: no dial
            rig_ = std::make_unique<rig::RigController>(nullptr, [polling](const std::string& text, bool error) {
                // a healthy poll's readout ("Rig: 14.1000 MHz") is shown, not logged
                if (error || !polling || text.find(" MHz") == std::string::npos) log_line(error ? ERROR : INFO, "rig: " + text);
            });
            const rig::HamlibConfig hc = hamlib_config(a_);
            rig::RigConfig rc;
            rc.poll_interval_s = polling ? a_.rig_poll_interval : 0.0;  // 0: key only, as tnc.Rigctld
            auto backend = rig_factory_ ? rig_factory_(hc) : rig::make_rig_backend(hc);
            if (backend) rig_->start(std::move(backend), rc);
            else rig_.reset();  // no CAT and no PTT: nothing to open
            rig::RigController* r = rig_.get();
            if (r && hc.ptt_method != rig::PttMethod::Vox) {
                ptt = [set = r->ptt_function()](bool on) {  // no polls while keyed
                    logf(DEBUG, "PTT %s", on ? "on" : "off");
                    set(on);
                };
                must_release = [r] { return r->keyed_since_open(); };
            }
#else
            log_line(WARNING, "built without Hamlib: no PTT (rig settings ignored)");
#endif
        }

        // audio
        if (a_.realtime) {
            audio::set_thread_init([this](const char* role) {
                if (std::string_view(role) == "build") {  // one per transmission: said once, either way
                    const auto r = request_high_priority(-10);
                    if (r.ok && !build_prio_said_.exchange(true)) logf(INFO, "TX build thread: %s", r.how.c_str());
                    else if (!r.ok && !build_prio_warned_.exchange(true))
                        logf(WARNING, "TX build thread at normal priority: %s", r.how.c_str());
                    return;
                }
                const auto r = request_realtime(20);
                if (r.ok) logf(INFO, "real-time %s thread: %s", role, r.how.c_str());
                else if (!rt_warned_.exchange(true)) logf(WARNING, "no real-time scheduling for the audio threads: %s", r.how.c_str());
            });
        }
        const double lead_s = a_.tx_lead_ms / 1000.0;
        cap_ = std::make_unique<audio::CaptureFifo>(config::FS);
        const auto report = [](const std::string& s) { log_line(ERROR, s); };
        if (a_.tci) {
#ifdef DATA2G_HAVE_TCI
            rate_ = a_.sample_rate;
            play_ = std::make_unique<audio::PlaybackFifo>(rate_, lead_s);
            const auto [host, port] = tci_address(a_.tci_host).value();
            const std::string mod = a_.rig_mode == "usb" ? "usb" : a_.rig_mode == "pkt_usb" ? "digu" : "";
            tci_ = std::make_unique<Tci>(host, port, rate_, mod, *cap_, *play_);
            Tci* t = tci_.get();
            ptt = [t](bool on) {
                logf(DEBUG, "PTT %s", on ? "on" : "off");
                t->set_ptt(on);
            };
            must_release = [t] { return t->keyed(); };
            logf(INFO, "audio and PTT: TCI at %s:%d, %d Hz (Hamlib settings unused)", host.c_str(), port, rate_);
#else
            throw UsageError("--tci: built without TCI (Qt WebSockets)");
#endif
        } else if (!a_.audio_io.empty()) {
            const auto comma = a_.audio_io.find(',');
            if (!a_.audio_io.starts_with("pipe:") || comma == std::string::npos) throw UsageError("--audio-io: want pipe:IN,OUT");
            play_ = std::make_unique<audio::PlaybackFifo>(config::FS, lead_s);
            const std::string in = a_.audio_io.substr(5, comma - 5), out = a_.audio_io.substr(comma + 1);
            pipe_ = std::make_unique<audio::PipeIo>(in, out, *cap_, *play_, report);
            logf(INFO, "audio: in %s, out %s (float32 at %d Hz)", in.c_str(), out.c_str(), config::FS);
        } else {
#ifdef DATA2G_HAVE_AUDIO
            rate_ = a_.sample_rate;
            if (rate_ <= 0 || rate_ % config::FS)
                throw UsageError("--sample-rate must be a multiple of " + std::to_string(config::FS));
            play_ = std::make_unique<audio::PlaybackFifo>(rate_, lead_s);
            const auto say = [](bool error, const std::string& s) { log_line(error ? ERROR : INFO, s); };
            card_ = std::make_unique<SoundCard>();
            card_->cap = std::make_unique<audio::CaptureKeeper>(
                *cap_, "audio input",
                opener<audio::card::Capture, audio::CaptureKeeper>(audio::card::input_devices, a_.input_device.value_or(""), "input", rate_, report), say);
            card_->play = std::make_unique<audio::PlaybackKeeper>(
                *play_, "audio output",
                opener<audio::card::Playback, audio::PlaybackKeeper>(audio::card::output_devices, a_.output_device.value_or(""), "output", rate_, report), say);
            logf(INFO, "audio: in %s, out %s at %d Hz", card_->cap->description().c_str(), card_->play->description().c_str(), rate_);
#else
            throw UsageError("built without sound card audio: only --audio-io pipe:IN,OUT");
#endif
        }

        logf(INFO, "commands on %s:%d, data on %d", a_.listen.c_str(), a_.command_port, a_.command_port + 1);
        logf(INFO, "KISS on %s:%d: %d Hz cap, broadcasts in %s", a_.listen.c_str(), a_.kiss_port, a_.kiss_bw,
             link_->broadcast.c_str());
        logf(INFO, "recording to %s", cfg.record_dir.empty() ? "(off)" : cfg.record_dir.c_str());
        logf(INFO, "decode worker %s", a_.decode_worker ? "on" : "off");

        running_ = true;
        tx_ = std::make_unique<Transmitter>(*play_, rate_, std::pow(10.0, a_.output_volume / 20), std::move(ptt), std::move(must_release),
                                            a_.ptt_off_delay_ms / 1000.0, [this](bool on) { announce_ptt(on); },
                                            [this, avg = -1.0](double s) mutable {
                                                // ponytail: plain average; a burst queued behind another reads high. The input
                                                // latency is left out (a period or so). Hand timing uses it (issue #200).
                                                avg = avg < 0 ? s : 0.7 * avg + 0.3 * s;
                                                logf(DEBUG, "TX latency %.3f s (average %.3f)", s, avg);
                                                engine_->set_tx_latency(avg);
                                            });
        engine_thread_ = std::thread(&Station::engine_loop, this);
    } catch (...) {
        running_ = true;  // so stop() undoes whatever got started
        stop();
        throw;
    }
}

void Station::stop() {
    if (!running_) return;
    running_ = false;
    stop_ = true;
    // the transmitter first: PTT drops now, not after the engine's step (a long decode, a dial wait) ends
    if (tx_) tx_->stop();  // PTT is off when it returns
    if (cap_) cap_->close();
    if (engine_thread_.joinable()) engine_thread_.join();
    if (engine_) engine_->stop();
    monitor_.reset();  // after the engine: nothing pushes to it now
    {
        std::lock_guard lock(status_mu_);
        for (auto& b : bursts_) b.second = 0;  // what it had not got to
    }
    tx_.reset();  // PTT off, if the rig was ever keyed (~Keyer)
    if (rig_) {
        rig_->stop();
        rig_->wait_for_shutdown(2.0);
#ifdef DATA2G_HAVE_RIG
        if (a_.rig_debug) rig::set_debug_sink({});
#endif
    }
    if (kiss_) kiss_->close_clients();
    if (pipe_) pipe_->stop();
    tci_.reset();
    card_.reset();
    // released in reverse order of use; the ports close here, so a restart can listen again
    cmd_.reset();
    data_.reset();
    kiss_.reset();
    pipe_.reset();
    rig_.reset();
    host_.reset();
    engine_.reset();
    link_.reset();
    play_.reset();
    cap_.reset();
    audio::set_thread_init({});
    rt_warned_ = false;
    build_prio_said_ = build_prio_warned_ = false;
    rate_ = config::FS;
    overflows_ = underruns_ = late_ = dropped_ = 0;
}

}  // namespace data2g::app
