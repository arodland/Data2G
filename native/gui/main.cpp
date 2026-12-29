// data2g-gui: the station of data2g-host with a status window and a
// settings dialog. Settings come from the config file (app::open_config),
// then data2g-host's flags on the command line override them for this run.

#include <QApplication>
#include <QIcon>
#include <QSettings>
#include <QTimer>

#include <clocale>
#include <cstdio>

#include "app/log_dir.hpp"
#include "app/station.hpp"
#include "main_window.hpp"
#include "settings_dialog.hpp"

using namespace data2g;

int main(int argc, char** argv) {
    QApplication qapp(argc, argv);  // takes Qt's own flags out of argv first
    std::setlocale(LC_NUMERIC, "C");  // Qt set it from the environment; the protocol's numbers use "." (#164)
    QCoreApplication::setOrganizationName(QStringLiteral("Data2G"));
    QCoreApplication::setApplicationName(QStringLiteral("data2g-gui"));
    QCoreApplication::setApplicationVersion(QStringLiteral(DATA2G_VERSION));  // read back by the About box
    // Wayland's app_id: the compositor finds the icon through the .desktop file
    QGuiApplication::setDesktopFileName(QStringLiteral("org.cleverdomain.data2g"));
    QIcon icon;  // packaging/icons.qrc
    icon.addFile(QStringLiteral(":/data2g-48.png"));
    icon.addFile(QStringLiteral(":/data2g-256.png"));
    QApplication::setWindowIcon(icon);
    const auto store = app::open_config(argc, argv);  // shared with data2g-web and data2g-host
    const app::Args a = app::parse(argc, argv, gui::load_settings(*store), "data2g-gui");
    if (a.list_modes || a.list_audio_devices || a.list_rigs)
        app::usage_error("--list-modes, --list-audio-devices and --list-rigs are data2g-host's", "data2g-gui");
    const auto level = app::parse_level(a.log_level);
    if (!level) {
        std::fprintf(stderr, "data2g-gui: Unknown level: '%s'\n", a.log_level.c_str());
        return 1;
    }
    app::g_level = *level;
    app::install_arq_log();
    app::open_log(a);
    app::quit_on_signals();
    gui::MainWindow w(a, *store);
    w.show();
    QTimer quit_check;  // a signal quits like closing the window: the station stops, PTT off
    QObject::connect(&quit_check, &QTimer::timeout, [] {
        if (app::quit_requested()) QApplication::quit();
    });
    quit_check.start(100);
    return QApplication::exec();
}
