#include "tnc.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QJniEnvironment>
#include <QJniObject>
#include <QNetworkInterface>
#include <QPermissions>
#include <QSettings>
#include <QStandardPaths>
#include <QVariantMap>
#include <QtCore/qcoreapplication_platform.h>

#include <algorithm>
#include <cmath>

#include "app/log.hpp"
#include "app/log_file.hpp"
#include "app/options.hpp"
#include "app/settings.hpp"
#include "arq/modes.hpp"
#include "kisslink/kisslink.hpp"
#include "audio/card.hpp"
#include "modem.hpp"

using data2g::androidapp::Modem;
using data2g::androidapp::State;

namespace {

constexpr int MAX_LOG_LINES = 500;
const QString SYSTEM_DEFAULT = QStringLiteral("System default");

QString qs(const std::string& s) { return QString::fromStdString(s); }

void call_static(const char* cls, const char* method) {
    QJniObject ctx = QNativeInterface::QAndroidApplication::context();
    if (!ctx.isValid()) return;
    QJniObject::callStaticMethod<void>(cls, method, "(Landroid/content/Context;)V", ctx.object());
    QJniEnvironment().checkAndClearExceptions();
}

// Edits the saved settings in one place, so a field shown and a field saved
// can't be spelled two ways. A running modem takes the live ones (the transmit
// level, the callsign) at once, even with a restart-only change saved earlier;
// the rest wait for its next start.
template <typename F>
void edit(F f) {
    data2g::app::Args a = data2g::androidapp::load_args();
    f(a);
    QSettings s;
    data2g::app::save_settings(s, a);
    if (auto* st = Modem::instance().station()) {
        QVariantMap live = data2g::app::settings_map(a);
        for (auto it = live.begin(); it != live.end();) it = data2g::app::LIVE_SETTINGS.contains(it.key()) ? std::next(it) : live.erase(it);
        st->update(data2g::app::from_settings(live, st->args()));
    }
}

QStringList with_default(const std::vector<data2g::audio::DeviceInfo>& devices) {
    QStringList out{SYSTEM_DEFAULT};
    for (const auto& d : devices) out << qs(d.name);
    return out;
}

}  // namespace

Tnc::Tnc(QObject* parent) : QObject(parent) {
    refreshDevices();
    poll_.setInterval(250);
    connect(&poll_, &QTimer::timeout, this, [this] {
        std::uint64_t newest = 0;
        const auto lines = Modem::instance().log_after(log_seen_, &newest);
        log_seen_ = newest;
        if (!lines.empty()) {
            QStringList added;
            for (const auto& l : lines) added << qs(l);
            log_ << added;
            if (log_.size() > MAX_LOG_LINES) log_.remove(0, log_.size() - MAX_LOG_LINES);
            Q_EMIT logAppended(added);
        }
        Q_EMIT changed();
    });
    poll_.start();
}

bool Tnc::running() const { return Modem::instance().state() != State::Stopped; }
bool Tnc::starting() const { return Modem::instance().state() == State::Starting; }
QString Tnc::status() const { return qs(Modem::instance().status_line()); }
bool Tnc::ptt() const {
    auto* s = Modem::instance().station();
    return s && s->ptt();
}
bool Tnc::busy() const {
    auto* s = Modem::instance().station();
    return s && s->busy();
}
QString Tnc::frequency() const {
    auto* s = Modem::instance().station();
    const auto hz = s ? s->rig_frequency() : std::nullopt;
    return hz ? QStringLiteral("%1 MHz").arg(*hz / 1e6, 0, 'f', 4) : QString();
}
QString Tnc::counters() const {
    auto* s = Modem::instance().station();
    if (!s) return {};
    if (const auto trouble = s->audio_trouble(); !trouble.empty()) return QString::fromStdString(trouble);
    const auto c = s->counters();
    if (!(c.overflows || c.dropped || c.late || c.underruns || c.decode_dropped)) return {};
    // As the desktop's Audio line (gui/main_window.cpp), shown here only while something counts.
    return tr("Audio: overflows %1, dropped %2, backlog %3 s (late %4), underruns %5, decode dropped %6")
        .arg(c.overflows)
        .arg(c.dropped)
        .arg(c.backlog_s, 0, 'f', 1)
        .arg(c.late)
        .arg(c.underruns)
        .arg(c.decode_dropped);
}

// --- settings

QString Tnc::callsign() const { return qs(data2g::androidapp::load_args().mycall.value_or("")); }
void Tnc::setCallsign(const QString& c) {
    const QString call = c.trimmed().toUpper();
    edit([&](auto& a) { a.mycall = call.isEmpty() ? std::nullopt : std::optional(call.toStdString()); });
    Q_EMIT settingsChanged();
}

QString Tnc::inputDevice() const { return qs(data2g::androidapp::load_args().input_device.value_or(SYSTEM_DEFAULT.toStdString())); }
void Tnc::setInputDevice(const QString& d) {
    edit([&](auto& a) { a.input_device = d == SYSTEM_DEFAULT ? std::nullopt : std::optional(d.toStdString()); });
    Q_EMIT settingsChanged();
}
QString Tnc::outputDevice() const { return qs(data2g::androidapp::load_args().output_device.value_or(SYSTEM_DEFAULT.toStdString())); }
void Tnc::setOutputDevice(const QString& d) {
    edit([&](auto& a) { a.output_device = d == SYSTEM_DEFAULT ? std::nullopt : std::optional(d.toStdString()); });
    Q_EMIT settingsChanged();
}

double Tnc::txLevelDb() const { return data2g::androidapp::load_args().output_volume; }
void Tnc::setTxLevelDb(double db) {
    edit([&](auto& a) { a.output_volume = std::clamp(std::round(db), -30.0, 0.0); });
    Q_EMIT settingsChanged();
}

int Tnc::kissPort() const { return data2g::androidapp::load_args().kiss_port; }
int Tnc::varaPort() const { return data2g::androidapp::load_args().command_port; }

bool Tnc::listenAll() const { return data2g::androidapp::load_args().listen == "0.0.0.0"; }
void Tnc::setListenAll(bool on) {
    edit([&](auto& a) { a.listen = on ? "0.0.0.0" : "127.0.0.1"; });
    Q_EMIT settingsChanged();
}

QString Tnc::broadcastMode() const { return qs(data2g::androidapp::load_args().broadcast_mode.value_or("")); }
void Tnc::setBroadcastMode(const QString& mode) {
    edit([&](auto& a) { a.broadcast_mode = mode.isEmpty() ? std::nullopt : std::optional(mode.toStdString()); });
    Q_EMIT settingsChanged();
}

QVariantList Tnc::broadcastModes() const {
    const int cap = data2g::app::kiss_cap(data2g::androidapp::load_args().kiss_bw);
    QVariantList out{QVariantMap{{QStringLiteral("text"), tr("Default (%1)").arg(qs(std::string(data2g::kisslink::broadcast_mode(cap))))},
                                 {QStringLiteral("value"), QString()}}};
    // Narrowest first, as the host's MODES list has them.
    auto modes = data2g::arq::allowed(cap);
    std::stable_sort(modes.begin(), modes.end(),
                     [](const auto* x, const auto* y) { return data2g::arq::width_hz(*x) < data2g::arq::width_hz(*y); });
    for (const data2g::arq::Mode* m : modes) {
        // ACK modes carry a session's acknowledgements, not data.
        if (m->name.find("ack-") != std::string_view::npos) continue;
        const QString name = qs(std::string(m->name));
        out << QVariantMap{{QStringLiteral("text"), tr("%1 · %2 Hz").arg(name).arg(data2g::arq::width_hz(*m), 0, 'f', 0)},
                           {QStringLiteral("value"), name}};
    }
    return out;
}

QStringList Tnc::addresses() const {
    QStringList out;
    for (const QHostAddress& a : QNetworkInterface::allAddresses())
        if (a.protocol() == QAbstractSocket::IPv4Protocol && !a.isLoopback()) out << a.toString();
    return out;
}

void Tnc::refreshDevices() {
    try {
        inputs_ = with_default(data2g::audio::card::input_devices());
        outputs_ = with_default(data2g::audio::card::output_devices());
    } catch (const std::exception& e) {
        Q_EMIT error(qs(e.what()));
    }
    Q_EMIT devicesChanged();
}

void Tnc::clearLog() {
    Modem::instance().clear_log();
    log_.clear();
    Q_EMIT logCleared();
}

void Tnc::shareLog() {
    // One copy, replaced each time: res/xml/shared_paths.xml lends out this directory.
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + QStringLiteral("/shared");
    const QString file = dir + QStringLiteral("/data2g-log.txt");
    QDir().mkpath(dir);  // if it can't be, join_logs says so
    try {
        data2g::app::join_logs(data2g::androidapp::log_dir(), file.toStdString());
    } catch (const std::exception& e) {
        data2g::app::log_line(data2g::app::ERROR, std::string("log not shared: ") + e.what());
        Q_EMIT error(tr("The log couldn't be copied for sharing. Check that the phone has free storage."));
        return;
    }
    const QJniObject ctx = QNativeInterface::QAndroidApplication::context();
    const bool shown = QJniObject::callStaticMethod<jboolean>("org/cleverdomain/data2g/Share", "textFile",
                                                              "(Landroid/content/Context;Ljava/lang/String;)Z", ctx.object(),
                                                              QJniObject::fromString(file).object<jstring>());
    if (QJniEnvironment().checkAndClearExceptions() || !shown) Q_EMIT error(tr("Android couldn't open its share sheet."));
}

// --- start and stop

void Tnc::start() {
    const QMicrophonePermission mic;
    switch (qApp->checkPermission(mic)) {
        case Qt::PermissionStatus::Granted:
            start_service();
            return;
        case Qt::PermissionStatus::Undetermined:
            qApp->requestPermission(mic, this, [this](const QPermission& p) {
                if (p.status() == Qt::PermissionStatus::Granted) start_service();
                else Q_EMIT error(tr("The modem needs microphone access to hear the radio."));
            });
            return;
        case Qt::PermissionStatus::Denied:
            // Android stops asking after a denial: say where to fix it.
            Q_EMIT error(tr("Microphone access was denied. Allow it in Android's settings for this app."));
            return;
    }
}

void Tnc::start_service() {
    // Not awaited: without it the modem runs, only the notification is missing.
    call_static("org/cleverdomain/data2g/Permissions", "requestNotifications");
    call_static("org/cleverdomain/data2g/TncService", "startModem");
}

void Tnc::stop() { call_static("org/cleverdomain/data2g/TncService", "stopModem"); }

void Tnc::moveToBackground() { call_static("org/cleverdomain/data2g/Background", "moveToBack"); }

double Tnc::fontScale() const {
    constexpr double MIN_SCALE = 0.5, MAX_SCALE = 3.0;  // Android offers 0.85 to 2.0; anything else is a bad read
    QJniObject context = QNativeInterface::QAndroidApplication::context();
    QJniObject resources = context.callObjectMethod("getResources", "()Landroid/content/res/Resources;");
    QJniObject config = resources.isValid() ? resources.callObjectMethod("getConfiguration", "()Landroid/content/res/Configuration;") : QJniObject();
    const double scale = config.isValid() ? config.getField<jfloat>("fontScale") : 1.0;
    QJniEnvironment env;
    if (env.checkAndClearExceptions() || !(scale >= MIN_SCALE && scale <= MAX_SCALE)) return 1.0;
    return scale;
}
