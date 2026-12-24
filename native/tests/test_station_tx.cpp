// The Station's transmit path on its own thread: with the receive loop stalled (Args::rx_stall_ms, a test hook:
// a busy machine, a slow decode) a transmission still reaches the sound card without a hole, ABORT stops one
// at once, and PTT comes up and goes down around it. Over pipe audio (no device, no rig), like the GUI test.

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QHostAddress>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QThread>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "app/station.hpp"
#include "app/transmitter.hpp"
#include "arq/sounding.hpp"
#include "arq/tx_buffer.hpp"
#include "audio/fifo.hpp"
#include "check.hpp"
#include "generated/config.hpp"

using namespace data2g;

namespace {

bool wait_for(const std::function<bool()>& cond, int ms) {
    QElapsedTimer t;
    t.start();
    while (!cond()) {
        if (t.elapsed() > ms) return false;
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
        QThread::msleep(5);
    }
    return true;
}

int free_port_triple() {
    for (int i = 0; i < 100; ++i) {
        QTcpServer a, b, c;
        if (!a.listen(QHostAddress::LocalHost, 0)) continue;
        const int p = a.serverPort();
        if (p < 65534 && b.listen(QHostAddress::LocalHost, p + 1) && c.listen(QHostAddress::LocalHost, p + 2)) return p;
    }
    return 0;
}

std::vector<float> read_floats(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::vector<float> v(static_cast<std::size_t>(f.tellg()) / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return v;
}

struct Burst {
    std::size_t first = 0, last = 0, longest_hole = 0;  // sample indices of the sound; the longest run of exact zeros inside it
    bool any = false;
};

Burst analyse(const std::vector<float>& x) {
    Burst b;
    for (std::size_t i = 0; i < x.size(); ++i)
        if (std::abs(x[i]) > 1e-4f) {
            if (!b.any) b.first = i;
            b.last = i;
            b.any = true;
        }
    std::size_t run = 0;
    for (std::size_t i = b.first; b.any && i <= b.last; ++i) {
        run = x[i] == 0.0f ? run + 1 : 0;
        b.longest_hole = std::max(b.longest_hole, run);
    }
    return b;
}

double full_seconds = 0;  // how long the whole burst plays, from the first run

// One station, one command: CQ (a burst of a couple of seconds), with the receive loop stalled 250 ms a block.
void run(bool abort_midway) {
    check::current_step = abort_midway ? "abort a transmission" : "a transmission with a stalled receive loop";
    QTemporaryDir dir;
    const std::string in = dir.filePath(QStringLiteral("in.f32")).toStdString();
    const std::string out = dir.filePath(QStringLiteral("out.f32")).toStdString();
    std::ofstream(in, std::ios::binary).close();  // no input: silence at real time

    app::Args a{};
    a.mycall = "N0TX";
    a.audio_io = "pipe:" + in + "," + out;
    a.rig = false;
    a.command_port = free_port_triple();
    a.kiss_port = a.command_port + 2;
    a.rx_stall_ms = 250;  // 2.5x a block: the old block-by-block feeding would have starved the card at once
    app::Station st(a);
    st.start();

    QTcpSocket client;
    client.connectToHost(QHostAddress::LocalHost, static_cast<quint16>(a.command_port));
    check::is_true(client.waitForConnected(5000), "client connected");
    client.write("LISTEN ON\r");
    client.write("CQFRAME N0TX 500\r");

    check::is_true(wait_for([&] { return st.ptt(); }, 20000), "PTT up");
    QElapsedTimer keyed;
    keyed.start();
    if (abort_midway) {
        // Early: the TX thread keeps up to half a second queued ahead of the card and the abort waits out a stalled
        // receive block, so a late ABORT (slow runner) finds the whole ~2 s burst already handed over.
        wait_for([] { return false; }, 400);
        QElapsedTimer t;
        t.start();
        client.write("ABORT\r");
        check::is_true(wait_for([&] { return !st.ptt(); }, 5000), "PTT down after ABORT");
        check::is_true(t.elapsed() < 2500, "ABORT released PTT within 2.5 s");
    } else {
        check::is_true(wait_for([&] { return !st.ptt(); }, 60000), "PTT down at the end");
    }
    const double keyed_s = keyed.elapsed() / 1000.0;
    wait_for([] { return false; }, 300);  // the pipe thread writes its last period
    st.stop();

    const Burst b = analyse(read_floats(out));
    check::is_true(b.any, "sound reached the output");
    const double seconds = static_cast<double>(b.last - b.first) / config::FS;
    std::printf("  %s: %.2f s of sound, PTT up %.2f s, longest zero run inside %.1f ms\n", abort_midway ? "abort" : "stalled rx", seconds,
                keyed_s, 1000.0 * static_cast<double>(b.longest_hole) / config::FS);
    if (!abort_midway) {
        full_seconds = seconds;
        check::is_true(seconds > 1.5, "a whole burst was played");
        // exact zeros inside a burst are a starved card; a modulated burst has none this long
        check::is_true(b.longest_hole < static_cast<std::size_t>(0.01 * config::FS), "no hole in the transmission");
    } else {
        check::is_true(full_seconds > 0 && seconds < 0.8 * full_seconds, "the transmission was cut short");
    }
}

// The output volume, changed while running (Station::update, as the settings dialog and the web UI do), and by
// TXPOWER: each moves the next burst's peak by its dB.
void volume() {
    check::current_step = "output volume, live";
    QTemporaryDir dir;
    const std::string in = dir.filePath(QStringLiteral("in.f32")).toStdString();
    const std::string out = dir.filePath(QStringLiteral("out.f32")).toStdString();
    std::ofstream(in, std::ios::binary).close();

    app::Args a{};
    a.mycall = "N0TX";
    a.audio_io = "pipe:" + in + "," + out;
    a.rig = false;
    a.command_port = free_port_triple();
    a.kiss_port = a.command_port + 2;
    app::Station st(a);
    st.start();

    QTcpSocket client;
    client.connectToHost(QHostAddress::LocalHost, static_cast<quint16>(a.command_port));
    check::is_true(client.waitForConnected(5000), "client connected");
    client.write("LISTEN ON\r");
    client.write("DATA2G ON\r");
    std::size_t done = 0;
    const auto burst_peak = [&](const char* what) {
        client.write("CQFRAME N0TX 500\r");
        check::is_true(wait_for([&] { return st.ptt(); }, 20000), std::string(what) + ": PTT up");
        check::is_true(wait_for([&] { return !st.ptt(); }, 60000), std::string(what) + ": PTT down");
        wait_for([] { return false; }, 300);  // the pipe thread writes its last period
        const auto x = read_floats(out);
        float peak = 0;
        for (std::size_t i = done; i < x.size(); ++i) peak = std::max(peak, std::abs(x[i]));
        done = x.size();
        const double db = 20 * std::log10(std::max(peak, 1e-9f));
        std::printf("  %s: peak %.2f dBFS\n", what, db);
        return db;
    };
    const double p0 = burst_peak("0 dB");
    app::Args b = st.args();
    b.output_volume = -12.0;
    check::is_true(st.update(b), "a volume change is live");
    const double p1 = burst_peak("-12 dB live");
    client.write("TXPOWER -6.0\r");
    wait_for([] { return false; }, 300);
    const double p2 = burst_peak("TXPOWER -6");
    st.stop();
    check::is_true(std::abs(p1 - p0 + 12) < 0.5, "a live -12 dB moves the peak 12 dB");
    check::is_true(std::abs(p2 - p0 + 6) < 0.5, "TXPOWER -6 puts the peak 6 dB down");
}

// A sounding unkeyed between bursts: PTT really drops in the gaps, and the sound still comes out where the sequence
// has it.
void sounding_unkeyed() {
    if constexpr (config::PROFILE != "hf") return;
    check::current_step = "a sounding, unkeyed between bursts";
    QTemporaryDir dir;
    const std::string in = dir.filePath(QStringLiteral("in.f32")).toStdString();
    const std::string out = dir.filePath(QStringLiteral("out.f32")).toStdString();
    std::ofstream(in, std::ios::binary).close();
    app::Args a{};
    a.mycall = "N0TX";
    a.audio_io = "pipe:" + in + "," + out;
    a.rig = false;
    a.command_port = free_port_triple();
    a.kiss_port = a.command_port + 2;
    app::Station st(a);
    st.start();
    app::Args slow = a;
    slow.ptt_on_delay_ms = 800;
    check::is_true(st.update(slow), "a PTT delay change is live");
    st.start_sounding("wide", 1, true);
    check::is_true(st.sounding().refused.find("too long") != std::string::npos, "refused when the PTT delays fill the gap");
    st.update(a);
    st.start_sounding("wide", 1, true);
    for (int i = 0; i < 4; ++i) {  // the ID and three bursts
        check::is_true(wait_for([&] { return st.ptt(); }, 20000), "keyed");
        QElapsedTimer off;
        check::is_true(wait_for([&] { return !st.ptt(); }, 20000), "unkeyed");
        off.start();
        check::is_true(st.sounding().sending, "still the same sounding");
        if (i < 3) {
            check::is_true(wait_for([&] { return st.ptt(); }, 20000), "keyed again");
            check::is_true(off.elapsed() > 250, "after a real pause: " + std::to_string(off.elapsed()) + " ms");
        }
    }
    st.cancel_sounding();
    check::is_true(wait_for([&] { return !st.sounding().sending; }, 5000), "cancelled in a gap");
    wait_for([] { return false; }, 1500);
    check::is_true(!st.ptt(), "and nothing keys after it");
    st.stop();

    // the sounds' starts in the output against the sequence's: the same spacing, to a few ms of the pipe's own clock
    const auto x = read_floats(out);
    std::vector<std::size_t> starts;
    std::size_t quiet = config::FS;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (std::abs(x[i]) <= 1e-4f) {
            ++quiet;
            continue;
        }
        if (quiet > 6 * config::FS / 10) starts.push_back(i);  // longer than a CW word gap (0.42 s at 20 wpm)
        quiet = 0;
    }
    const auto want = arq::sounding::sounds("N0TX", "wide", 1);
    check::is_true(starts.size() >= 4, "the ID and three bursts heard");
    for (std::size_t i = 1; i < std::min<std::size_t>(starts.size(), 4); ++i) {
        const double err = (static_cast<double>(starts[i] - starts[0]) - static_cast<double>(want[i].first - want[0].first)) / config::FS;
        std::printf("  burst %zu: %+.3f s off the sequence\n", i, err);
        check::is_true(std::abs(err) < 0.3, "in its place");
    }
}

// The sound card goes away mid-burst (unplugged, its driver reset) and the engine, clocked by the same card, can't
// abort: PTT must drop all the same, not stay up for good; and the bursts after it must not wedge either.
void card_stops() {
    check::current_step = "the card stops mid-burst";
    const int rate = 48000;
    audio::PlaybackFifo play(rate, 0.1);
    std::atomic<int> on{0}, off{0};
    app::Transmitter tx(play, rate, 1.0, [&](bool k) { ++(k ? on : off); }, {}, 0.0, [](bool) {});
    const auto burst = [] { return std::make_shared<const arq::TxBuffer>(std::vector<double>(20 * config::FS, 0.1)); };
    tx.submit(burst());
    std::vector<float> period(2048);
    for (int i = 0; i < 10; ++i) {  // the card plays 0.4 s, then nothing
        play.pull(period);
        QThread::msleep(43);
    }
    check::is_true(on == 1 && off == 0, "keyed while the card plays");
    check::is_true(wait_for([&] { return off >= 1 && !tx.ptt(); }, 5000), "PTT off within 5 s of the card stopping");
    tx.submit(burst());
    check::is_true(wait_for([&] { return off >= 2 && !tx.ptt(); }, 8000), "the next burst gives up too");
    play.set_stopped(true);  // the keeper has noticed (audio/keeper.hpp)
    tx.submit(burst());
    wait_for([] { return false; }, 300);
    check::is_true(on == 2 && !tx.ptt(), "and once it is known to be gone, the radio isn't keyed at all");
}

// Settings' Test PTT through the transmitter: keyed for its half second, refused while something is on the air, and
// a PTT that fails or a test that is dropped is told, never left waiting.
void ptt_test() {
    check::current_step = "Test PTT";
    const int rate = 48000;
    audio::PlaybackFifo play(rate, 0.1);
    std::atomic<bool> done{false}, fail{false};
    std::thread card([&] {
        std::vector<float> period(480);
        while (!done) {
            play.pull(period);
            QThread::msleep(10);
        }
    });
    std::atomic<int> on{0}, off{0};
    {
        app::Transmitter tx(play, rate, 1.0,
                            [&](bool k) {
                                if (fail) throw std::runtime_error("no such line");
                                ++(k ? on : off);
                            },
                            {}, 0.0, [](bool) {});
        const auto outcome = [](std::future<void> f) -> std::string {
            try {
                f.get();
                return "";
            } catch (const std::exception& e) {
                return e.what();
            }
        };
        QElapsedTimer t;
        t.start();
        check::equal(outcome(tx.test_ptt()), std::string(), "keyed and released");
        check::is_true(on == 1 && off == 1 && !tx.ptt(), "once each");
        check::is_true(t.elapsed() >= 450, "after half a second: " + std::to_string(t.elapsed()) + " ms");

        tx.submit(std::make_shared<const arq::TxBuffer>(std::vector<double>(20 * config::FS, 0.1)));
        check::is_true(wait_for([&] { return tx.ptt(); }, 5000), "a burst on the air");
        bool refused = false;
        try {
            tx.test_ptt();
        } catch (const std::exception&) {
            refused = true;
        }
        check::is_true(refused, "no test over a burst");
        tx.abort();
        check::is_true(wait_for([&] { return !tx.ptt() && !tx.active(); }, 5000), "aborted");

        auto cut = tx.test_ptt();
        check::is_true(wait_for([&] { return tx.ptt(); }, 5000), "a test on the air");
        tx.abort();
        // all of it was queued ahead already, so it may play out: what counts is that it ends, with PTT off
        check::is_true(cut.wait_for(std::chrono::seconds(5)) == std::future_status::ready && on == off && !tx.ptt(),
                       "after ABORT it still ends, unkeyed");

        fail = true;
        check::is_true(outcome(tx.test_ptt()).find("no such line") != std::string::npos, "why the PTT failed is told");
        fail = false;
        play.set_stopped(true);
        check::is_true(!outcome(tx.test_ptt()).empty(), "no audio output: told, not keyed");
    }
    done = true;
    card.join();
}

}  // namespace

int main(int argc, char** argv) {
    check::report_crashes_instead_of_prompting();
    QCoreApplication app(argc, argv);
    check::Watchdog dog(300, "test_station_tx");
    run(false);
    run(true);
    volume();
    sounding_unkeyed();
    card_stops();
    ptt_test();
    return check::report("test_station_tx");
}
