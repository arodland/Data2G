// data2g-gui's one window: the station's status over a Station runtime
// (app/station.hpp, the same one data2g-host runs), polled by a QTimer from
// its snapshots and atomics, as SSTVAE's rx_panel polls its decoder. Nothing
// here waits on the engine.
//
// Shown: the RX waterfall and input level, the last OFDM burst's constellation, link state, mode and bandwidth,
// BUSY and PTT, throughput, the received-burst log, the audio counters, and
// the dial frequency when the rig is polled.
// Monitor (a check box) decodes every burst heard and sent as a packet dump,
// into the monitor window's log whether it is open or not; Monitor... opens
// that window (and turns monitoring on).
// Settings... opens the dialog; OK saves to QSettings and applies them:
// live where the station can (app::LIVE_SETTINGS), else by a restart.
// Menus: File > Settings... (the same dialog), Sounding... (HF: every mode, for a far station to record) and
// Exit, Help > About.
#pragma once

#include <QMainWindow>
#include <QStringList>

#include <chrono>
#include <deque>
#include <memory>
#include <vector>

#include "app/station.hpp"
#include "settings_dialog.hpp"  // Announce

class QCheckBox;
class QColor;
class QMenu;
class QLabel;
class QPushButton;
class QSettings;
class QTimer;
class QTableWidget;

namespace data2g::gui {

class ConstellationPlot;
class MonitorWindow;
class SoundingDialog;
class Waterfall;

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    static constexpr int MAX_LOG_ROWS = 500;

    // Starts a station with `args`; `store` is where settings are saved.
    MainWindow(app::Args args, QSettings& store, QWidget* parent = nullptr);
    ~MainWindow() override;

    // Stops the station and starts one with `a`; a failure is shown, not thrown.
    void restart(const app::Args& a);
    void apply_settings(const app::Args& a);  // Station::update, or restart() when it can't
    void append_bursts(const std::vector<app::BurstLogEntry>& bursts);  // public so a test can drive the burst log
    const app::Station& station() const { return *station_; }
    void fill_waterfall_menu(QMenu& menu);  // its speeds and Clear CLIP; public so a test can read it
    const QString& last_announcement() const { return last_announcement_; }  // for a test
    void set_announce(Announce a);  // and saves it

    // What screen readers were last told about (docs/ui-guidelines.md section 3).
    struct Said {
        bool polled = false, running = false, busy = false, tx = false;
        QString link;
    };
    // What changed from `was` to `now` that `level` says to tell, as one
    // announcement ("" for nothing). `error`: why the modem stopped.
    static QString news(const Said& was, const Said& now, Announce level, const QString& error);

public Q_SLOTS:
    void poll();  // a slot so a test can drive it
    void open_settings();
    void open_sounding();  // HF: sends an over-the-air sounding (docs/sounding.md)
    void open_monitor();  // the Monitor window: every burst heard and sent, as a packet dump
    void show_about();
    void open_log_folder();

protected:
    void moveEvent(QMoveEvent* e) override;
    void resizeEvent(QResizeEvent* e) override;

private:
    void build_menu();
    void set_lamp(QLabel* lamp, bool lit, const QColor& color);
    // To screen readers, politely (Qt 6.8 and later; recorded either way).
    void announce(const QString& text);

    QSettings& store_;
    std::unique_ptr<app::Station> station_;
    QString error_;
    QTimer* geometry_changed_ = nullptr;  // running: the window moved or resized and that is not saved yet
    Waterfall* waterfall_;
    ConstellationPlot* constellation_;
    QLabel *link_, *mode_, *busy_, *ptt_, *rx_, *tx_, *counters_, *status_;
    QPushButton* abort_;  // enabled while a session is under way
    QLabel *dial_label_, *dial_;  // shown only with --rig-poll-interval
    QTableWidget* log_;
    QCheckBox* monitoring_;
    MonitorWindow* monitor_;  // made hidden with this window, fed while monitoring_ is checked
    SoundingDialog* sounding_;  // made hidden with this window; polled while shown
    struct Sample {
        std::chrono::steady_clock::time_point t;
        std::int64_t rx, tx;
    };
    std::deque<Sample> samples_;  // throughput over the stats interval
    Said said_;  // the link state, BUSY, TX and whether the modem runs, at the last poll
    Announce announce_level_;
    QString last_announcement_;
};

}  // namespace data2g::gui
