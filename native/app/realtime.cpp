#include "app/realtime.hpp"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <cerrno>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <mutex>

#ifdef DATA2G_HAVE_QTDBUS
#include <QDBusConnection>
#include <QDBusError>
#include <QDBusInterface>
#include <QDBusReply>
#include <QVariant>
#endif
#endif

namespace data2g::app {

#if defined(__linux__)
namespace {

// A real-time thread may use this much CPU without blocking before the kernel kills the process (RLIMIT_RTTIME);
// RealtimeKit refuses to promote a process without one at or under its own cap (200 ms by default).
constexpr rlim_t RTTIME_US = 200000;

void limit_rttime() {
    rlimit rl{};
    if (getrlimit(RLIMIT_RTTIME, &rl) != 0) return;
    if (rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur <= RTTIME_US && rl.rlim_max != RLIM_INFINITY && rl.rlim_max <= RTTIME_US) return;
    rl.rlim_cur = rl.rlim_max = std::min<rlim_t>(RTTIME_US, rl.rlim_max == RLIM_INFINITY ? RTTIME_US : rl.rlim_max);
    setrlimit(RLIMIT_RTTIME, &rl);  // lowering a hard limit is allowed
}

#ifdef DATA2G_HAVE_QTDBUS
// One RealtimeKit exchange at a time. Every blocking call writes QDBusConnectionPrivate::lastError on the shared
// system bus connection without a lock (Qt 6.12's sendWithReply), so concurrent refusals corrupt the heap (#604).
std::mutex rtkit_mu;
#endif

}  // namespace

RealtimeResult request_realtime(int priority) {
    limit_rttime();
    sched_param sp{};
    sp.sched_priority = priority;
    const int direct_error = pthread_setschedparam(pthread_self(), SCHED_FIFO | SCHED_RESET_ON_FORK, &sp);  // an errno value
    if (direct_error == 0) return {true, "SCHED_FIFO " + std::to_string(priority)};
#ifdef DATA2G_HAVE_QTDBUS
    std::lock_guard lock(rtkit_mu);
    QDBusConnection bus = QDBusConnection::systemBus();
    if (!bus.isConnected()) return {false, "no system bus for RealtimeKit (direct: " + std::string(std::strerror(direct_error)) + ")"};
    QDBusInterface rtkit("org.freedesktop.RealtimeKit1", "/org/freedesktop/RealtimeKit1", "org.freedesktop.RealtimeKit1", bus);
    if (!rtkit.isValid()) return {false, "RealtimeKit is not running (direct: " + std::string(std::strerror(direct_error)) + ")"};
    const int cap = rtkit.property("MaxRealtimePriority").toInt();
    if (cap > 0) priority = std::min(priority, cap);
    const QDBusReply<void> reply = rtkit.call("MakeThreadRealtimeWithPID", static_cast<qulonglong>(getpid()),
                                              static_cast<qulonglong>(syscall(SYS_gettid)), static_cast<uint>(priority));
    if (!reply.isValid()) return {false, "RealtimeKit refused: " + reply.error().message().toStdString()};
    return {true, "SCHED_RR " + std::to_string(priority) + " via RealtimeKit"};  // it grants round-robin real-time
#else
    return {false, std::string("not permitted (") + std::strerror(direct_error) + "); built without D-Bus for RealtimeKit"};
#endif
}

RealtimeResult request_high_priority(int nice) {
    const auto tid = static_cast<id_t>(syscall(SYS_gettid));
    if (setpriority(PRIO_PROCESS, tid, nice) == 0) return {true, "nice " + std::to_string(nice)};
    const int direct_error = errno;
#ifdef DATA2G_HAVE_QTDBUS
    std::lock_guard lock(rtkit_mu);
    QDBusConnection bus = QDBusConnection::systemBus();
    if (!bus.isConnected()) return {false, "no system bus for RealtimeKit (direct: " + std::string(std::strerror(direct_error)) + ")"};
    QDBusInterface rtkit("org.freedesktop.RealtimeKit1", "/org/freedesktop/RealtimeKit1", "org.freedesktop.RealtimeKit1", bus);
    if (!rtkit.isValid()) return {false, "RealtimeKit is not running (direct: " + std::string(std::strerror(direct_error)) + ")"};
    const QVariant floor = rtkit.property("MinNiceLevel");
    if (floor.isValid()) nice = std::max(nice, floor.toInt());
    const QDBusReply<void> reply = rtkit.call("MakeThreadHighPriorityWithPID", static_cast<qulonglong>(getpid()),
                                              static_cast<qulonglong>(tid), nice);
    if (!reply.isValid()) return {false, "RealtimeKit refused: " + reply.error().message().toStdString()};
    return {true, "nice " + std::to_string(nice) + " via RealtimeKit"};
#else
    return {false, std::string("not permitted (") + std::strerror(direct_error) + "); built without D-Bus for RealtimeKit"};
#endif
}

#else

RealtimeResult request_realtime(int) { return {false, "real-time scheduling is not supported on this platform yet"}; }
RealtimeResult request_high_priority(int) { return {false, "thread priorities are not supported on this platform yet"}; }

#endif

}  // namespace data2g::app
