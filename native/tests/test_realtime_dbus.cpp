// Several threads asking RealtimeKit at once and being refused, as at a station start on a busy machine: the
// calls share Qt's system bus connection, whose lastError Qt writes without a lock, and that corrupted the heap
// (issue #604). A fake RealtimeKit on a private bus refuses everything; the machine's own is never asked.
// A failure is an abort from malloc. Skipped without dbus-daemon, or where threads may be real-time directly.

#include <sys/resource.h>

#include <QCoreApplication>
#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusVirtualObject>
#include <QFile>
#include <QProcess>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

#include "app/realtime.hpp"
#include "check.hpp"

using namespace data2g;

namespace {

constexpr int SKIP = 77;      // SKIP_RETURN_CODE in CMakeLists.txt
constexpr int THREADS = 4;    // capture, playback, tx and build
constexpr int ROUNDS = 5000;  // about 2 s; without the lock 8 runs of 8 aborted in about 0.1 s (Qt 6.12.1)

int skip(const char* why) {
    std::printf("skipped: %s\n", why);
    return SKIP;
}

class RefusingRtkit : public QDBusVirtualObject {
public:
    QString introspect(const QString&) const override {
        return QStringLiteral(
            "<interface name=\"org.freedesktop.RealtimeKit1\">"
            "<method name=\"MakeThreadRealtimeWithPID\"><arg type=\"t\" direction=\"in\"/><arg type=\"t\" direction=\"in\"/>"
            "<arg type=\"u\" direction=\"in\"/></method>"
            "<method name=\"MakeThreadHighPriorityWithPID\"><arg type=\"t\" direction=\"in\"/><arg type=\"t\" direction=\"in\"/>"
            "<arg type=\"i\" direction=\"in\"/></method></interface>");
    }
    bool handleMessage(const QDBusMessage& m, const QDBusConnection& c) override {
        return c.send(m.createErrorReply(QStringLiteral("org.freedesktop.DBus.Error.AccessDenied"), QStringLiteral("Operation not permitted")));
    }
};

}  // namespace

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    const QString daemon = QStandardPaths::findExecutable(QStringLiteral("dbus-daemon"));
    if (daemon.isEmpty()) return skip("no dbus-daemon");
    // no direct permission, so the requests go over D-Bus
    const rlimit none{0, 0};
    setrlimit(RLIMIT_RTPRIO, &none);
    setrlimit(RLIMIT_NICE, &none);

    QTemporaryDir dir;
    QFile conf(dir.filePath(QStringLiteral("bus.conf")));
    check::is_true(conf.open(QIODevice::WriteOnly), "bus config written");
    conf.write(("<busconfig><type>system</type><listen>unix:path=" + dir.filePath(QStringLiteral("bus")) +
                "</listen><auth>EXTERNAL</auth><policy context=\"default\"><allow send_destination=\"*\"/>"
                "<allow receive_sender=\"*\"/><allow own=\"*\"/></policy></busconfig>").toUtf8());
    conf.close();
    QProcess bus;
    bus.setProcessChannelMode(QProcess::ForwardedErrorChannel);
    bus.start(daemon, {QStringLiteral("--nofork"), QStringLiteral("--print-address"), QStringLiteral("--config-file=") + conf.fileName()});
    check::is_true(bus.waitForReadyRead(10000), "private bus started");
    const QByteArray address = bus.readLine().trimmed();
    qputenv("DBUS_SYSTEM_BUS_ADDRESS", address);  // before the first systemBus()

    RefusingRtkit rtkit;
    QDBusConnection server = QDBusConnection::connectToBus(QString::fromUtf8(address), QStringLiteral("fake-rtkit"));
    check::is_true(server.registerVirtualObject(QStringLiteral("/org/freedesktop/RealtimeKit1"), &rtkit), "fake object registered");
    check::is_true(server.registerService(QStringLiteral("org.freedesktop.RealtimeKit1")), "fake RealtimeKit on the private bus");

    std::atomic<int> refused{0}, direct{0};
    std::atomic<bool> done{false};
    std::thread load([&] {
        for (int i = 0; i < ROUNDS && !direct && check::failures == 0; ++i) {
            std::vector<std::thread> threads;
            for (int k = 0; k < THREADS; ++k)
                threads.emplace_back([&, k] {
                    const auto r = k == 0 ? app::request_high_priority(-10) : app::request_realtime(20);
                    if (r.ok) ++direct;
                    else if (r.how == "RealtimeKit refused: Operation not permitted") ++refused;
                });
            for (auto& t : threads) t.join();
        }
        done = true;
    });
    while (!done) QCoreApplication::processEvents(QEventLoop::AllEvents | QEventLoop::WaitForMoreEvents, 20);
    load.join();
    bus.kill();
    bus.waitForFinished();
    if (direct) return skip("threads may be real-time without RealtimeKit (root?)");
    check::is_true(refused == ROUNDS * THREADS, "every request was refused by the fake RealtimeKit");
    return check::report("test_realtime_dbus");
}
