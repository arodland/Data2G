#include "app/log_dir.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSettings>
#include <QStandardPaths>
#include <QTemporaryFile>

#include "app/log.hpp"
#include "app/settings.hpp"

namespace data2g::app {

namespace {

#ifndef Q_OS_MACOS
// Tried, not asked: on Windows Qt's isWritable() ignores the ACLs (Program Files).
bool can_write(const QString& dir) {
    return QDir().mkpath(dir) && QTemporaryFile(dir + QStringLiteral("/data2g-XXXXXX.tmp")).open();
}

// The folder the program's own logs would go beside; empty: an install.
QString own_folder() {
    if (!QCoreApplication::instance()) return {};
    const QString app = QCoreApplication::applicationDirPath();
    if (QDir(QFileInfo(settings_store()->fileName()).absolutePath()) == QDir(app)) return app;
    // tools/package_app.sh puts the marker at the package's top: beside the program on Windows, above bin/ on Linux
    for (const QString& d : {app, QDir::cleanPath(app + QStringLiteral("/.."))})
        if (QFile::exists(d + QStringLiteral("/data2g-portable"))) return d;
    return {};
}
#endif

QString system_log_dir() {
#if defined(Q_OS_MACOS)
    return QDir::homePath() + QStringLiteral("/Library/Logs/Data2G");
#elif defined(Q_OS_WIN)
    return QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation) + QStringLiteral("/Data2G/logs");  // beside data2g.conf
#else
    QString state = qEnvironmentVariable("XDG_STATE_HOME");  // QStandardPaths has it from Qt 6.7
    if (!QDir::isAbsolutePath(state)) state = QDir::homePath() + QStringLiteral("/.local/state");
    return state + QStringLiteral("/Data2G");
#endif
}

// The settings file's name, so two radios' logs (--config) can be told apart in one directory.
std::string log_stem() {
    const QString name = QFileInfo(settings_store()->fileName()).completeBaseName();
    return (name.startsWith(QStringLiteral("data2g")) ? name : QStringLiteral("data2g-") + name).toStdString();
}

void log_qt(QtMsgType type, const QMessageLogContext&, const QString& msg) {
    int level = WARNING;
    switch (type) {
        case QtDebugMsg: level = DEBUG; break;
        case QtInfoMsg: level = INFO; break;
        case QtWarningMsg: level = WARNING; break;
        case QtCriticalMsg: level = ERROR; break;
        case QtFatalMsg: level = CRITICAL; break;  // Qt aborts once we return
    }
    log_line(level, "qt: " + msg.toStdString());
}

}  // namespace

QString default_log_dir() {
#ifndef Q_OS_MACOS  // there, a file inside the app bundle breaks its signature
    if (const QString own = own_folder(); !own.isEmpty() && can_write(own + QStringLiteral("/logs"))) return own + QStringLiteral("/logs");
#endif
    return system_log_dir();
}

QString log_dir(const Args& a) {
    if (a.log_max_kb == 0) return {};
    return a.log_dir.empty() ? default_log_dir() : QDir(QString::fromStdString(a.log_dir)).absolutePath();
}

void open_log(const Args& a) {
    qInstallMessageHandler(log_qt);
    set_log_file(std::filesystem::path(log_dir(a).toStdU16String()), log_stem(), static_cast<std::uintmax_t>(a.log_max_kb) * 1024);
}

void update_log(const Args& from, const Args& to) {
    if (from.log_dir != to.log_dir || from.log_max_kb != to.log_max_kb) open_log(to);
}

}  // namespace data2g::app
