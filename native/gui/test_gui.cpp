// data2g-gui's window, offscreen, over a real Station with pipe audio: a CQ
// burst synthesized by a second Engine is fed in as the input file, and the
// burst log, mode, BUSY and link-state labels must follow. Also: settings
// round-trip through QSettings (a temp ini) and through the dialog.
// Saves a screenshot to DATA2G_GUI_SHOT.

#include <QApplication>
#include <QCheckBox>
#include <QDialogButtonBox>
#include <QTabBar>
#include <QDoubleSpinBox>
#include <QSpinBox>
#include <QSlider>
#include <QAbstractItemView>
#include <QComboBox>
#include <QCompleter>
#include <QFocusEvent>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QElapsedTimer>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QScrollBar>
#include <QSettings>
#include <QTabWidget>
#include <QTableWidget>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTextBlock>
#include <QTextBrowser>
#include <QTextDocument>
#include <QDesktopServices>
#include <QDialog>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QThread>
#include <QTimer>
#include <QUrl>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <functional>
#include <memory>
#include <random>

#include "arq/engine.hpp"
#include "arq/modes.hpp"
#include "check.hpp"
#include "generated/config.hpp"
#include "main_window.hpp"
#include "colors.hpp"
#include "constellation.hpp"
#include "waterfall.hpp"
#include "settings_dialog.hpp"
#include "singlecarrier/singlecarrier.hpp"
#include "app/settings.hpp"
#include "app/station.hpp"
#include "rig/controller.hpp"

using namespace data2g;
namespace check = data2g::check;

namespace {

bool wait_for(const std::function<bool()>& cond, int ms) {
    QElapsedTimer t;
    t.start();
    while (!cond()) {
        if (t.elapsed() > ms) return false;
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
        QThread::msleep(10);
    }
    return true;
}

// A port with the next two free too: VARA's command and data ports, and
// KISS's. Picked at once: macOS and Windows hand out ephemeral ports in
// sequence, so a second pick after the first was released could be its
// data port.
int free_port_triple() {
    for (int i = 0; i < 100; ++i) {
        QTcpServer a, b, c;
        if (!a.listen(QHostAddress::LocalHost, 0)) continue;
        const int p = a.serverPort();
        if (p < 65534 && b.listen(QHostAddress::LocalHost, p + 1) && c.listen(QHostAddress::LocalHost, p + 2)) return p;
    }
    return 0;
}

// A CQ frame as another station sends it, with a second of silence either side.
std::vector<float> cq_burst(std::string* mode) {
    arq::EngineConfig cfg;
    cfg.seed = 1;
    arq::Engine tx("N0CQ", cfg);
    tx.send_cq("N0CQ", 2);
    std::vector<float> out(config::FS, 0.0f);
    bool keyed = false;
    for (int i = 0; i < 400; ++i) {
        const auto o = tx.step(std::vector<double>(config::FS / 10, 0.0));
        if (o.ptt && tx.tx()) *mode = tx.tx()->burst->submode;
        if (o.ptt) out.insert(out.end(), o.audio.begin(), o.audio.end());
        if (keyed && !o.ptt) break;
        keyed = o.ptt;
    }
    out.insert(out.end(), config::FS, 0.0f);
    return out;
}

// Two stations' session, as a third hears it: from the CONNECT to 300 bytes across
std::vector<float> session_audio() {
    arq::EngineConfig ca, cb;
    ca.seed = 5, cb.seed = 6;
    arq::Engine x("W1AW", ca), y("K2XYZ", cb);
    y.listen();
    x.connect("K2XYZ", 2);
    std::mt19937 rng(4);
    std::normal_distribution<double> noise(0.0, 0.02);
    const std::size_t n = config::FS / 10;
    std::vector<double> xo(n, 0.0), yo(n, 0.0), in(n);
    std::vector<float> out;
    bool sent = false;
    std::size_t got = 0;
    for (int i = 0; i < 600 && got < 300; ++i) {
        for (std::size_t k = 0; k < n; ++k) out.push_back(static_cast<float>(0.5 * (xo[k] + yo[k]) + noise(rng)));
        for (std::size_t k = 0; k < n; ++k) in[k] = yo[k] + noise(rng);
        auto next = x.step(in).audio;
        for (std::size_t k = 0; k < n; ++k) in[k] = xo[k] + noise(rng);
        yo = y.step(in).audio;
        xo = std::move(next);
        if (!sent && x.session().state == arq::SessionState::CONNECTED) {
            x.session().write(arq::Bytes(300, 'e'));
            sent = true;
        }
        got += y.session().read().size();
    }
    check::is_true(got >= 300, "a session between two others synthesized");
    return out;
}

app::Args persisted() {
    app::Args a;
    a.mycall = "W1AW";
    a.input_device = "USB Audio";
    a.output_device = "Gone Card";  // not in the dialog's list: kept, marked
    a.tci_host = "sdr.lan:50002";
    a.sample_rate = 96000;
    a.output_volume = -6.5;
    a.ptt_on_delay_ms = 150;
    a.ptt_off_delay_ms = 70;
    a.rig_model = 3073;  // IC-7300: serial, so the serial fields show
    a.rig_device = "/dev/ttyUSB1";
    a.rig_baud = 19200;
    a.rig_data_bits = "8";
    a.rig_stop_bits = "2";
    a.rig_parity = "even";
    a.rig_handshake = "hardware";
    a.rig_dtr = "high";
    a.rig_rts = "low";
    a.ptt_method = "rts";
    a.ptt_device = "/dev/ttyUSB2";
    a.cm108_device = "9-9";  // not plugged in: kept, marked
    a.ptt_audio = "data";
    a.rig_mode = "pkt_usb";
    a.rig_timeout_ms = 750;
    a.rig_retries = 3;
    a.rig_poll_interval = 2.5;
    a.rig_debug = true;
    a.listen = "0.0.0.0";
    a.command_port = 8400;
    a.kiss_port = 8101;
    a.record = true;
    a.record_dir = "/srv/rec";
    a.log_dir = "/srv/log";
    a.log_max_kb = 2048;
    a.decode_worker = false;
    a.live_constellation = false;
    a.busy_sense = false;
    a.nods = false;
    a.drop_fronts = false;
    a.single_carrier = false;
    a.tx_const_env = true;
    a.noise_rule = 0.5;
    a.decoder_effort = 35;
    a.channel_estimator = "full";
    a.rate_margin = 2;
    return a;
}

// The noise rule's slider: 0.00-1.50, a detent at 1.00 while dragging, 0 off;
// a weight past its top (a command line's) is kept when it isn't touched.
// The letter after a lone '&' (lower case), or 0: none.
QChar mnemonic(const QString& text) {
    for (qsizetype i = 0; i + 1 < text.size(); ++i) {
        if (text[i] != QLatin1Char('&')) continue;
        if (text[i + 1] != QLatin1Char('&')) return text[i + 1].toLower();
        ++i;  // "&&" is a literal '&'
    }
    return QChar();
}

// docs/ui-guidelines.md section 2: every labelled button (push, check, radio)
// in `scope` has a mnemonic, and none is used twice there or in `taken`.
// The platform's dialog buttons (OK, Cancel) are its own business.
void check_mnemonics(const QWidget* scope, QString taken, const std::string& where) {
    for (const QAbstractButton* b : scope->findChildren<QAbstractButton*>()) {
        if (b->text().isEmpty() || b->window() != scope->window() || qobject_cast<QDialogButtonBox*>(b->parentWidget())) continue;
        const QChar m = mnemonic(b->text());
        const std::string name = where + ": " + b->text().toStdString();
        check::is_true(!m.isNull(), name + " has a mnemonic");
        if (m.isNull()) continue;
        check::is_true(!taken.contains(m), name + " has a mnemonic of its own");
        taken += m;
    }
}

// WCAG 2.2 contrast between two colours.
double contrast(const QColor& a, const QColor& b) {
    const auto lum = [](const QColor& c) {
        const auto lin = [](double v) { return v <= 0.03928 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); };
        return 0.2126 * lin(c.redF()) + 0.7152 * lin(c.greenF()) + 0.0722 * lin(c.blueF());
    };
    const double x = lum(a), y = lum(b);
    return (std::max(x, y) + 0.05) / (std::min(x, y) + 0.05);
}

// colors.hpp's promises, on the windows they were checked against.
void test_colors() {
    check::current_step = "colours: contrast";
    const QColor light_windows[] = {QColor(0xef, 0xef, 0xef), QColor(0xf0, 0xf0, 0xf0), QColor(Qt::white)};
    const QColor dark_windows[] = {QColor(0x35, 0x35, 0x35), QColor(0x32, 0x32, 0x32), QColor(0x1e, 0x1e, 0x1e)};
    for (const QColor& w : light_windows) {
        const std::string on = " on " + w.name().toStdString();
        check::is_true(contrast(gui::colors::error(false), w) >= 4.5, "error text" + on);
        check::is_true(contrast(gui::colors::own(false), w) >= 4.5, "own text" + on);
        check::is_true(contrast(gui::colors::lamp_off(), w) >= 3.0, "an unlit lamp" + on);
    }
    for (const QColor& w : dark_windows) {
        const std::string on = " on " + w.name().toStdString();
        check::is_true(contrast(gui::colors::error(true), w) >= 4.5, "error text" + on);
        check::is_true(contrast(gui::colors::lamp_off(), w) >= 3.0, "an unlit lamp" + on);
    }
    check::is_true(contrast(gui::colors::own(true), Qt::black) >= 4.5, "own text on the monitor's black");
    check::is_true(contrast(gui::colors::resent(), Qt::black) >= 4.5, "resent text on the monitor's black");
    check::is_true(contrast(Qt::black, gui::colors::busy()) >= 4.5 && contrast(Qt::black, gui::colors::tx()) >= 4.5,
                   "black text on a lit lamp");
}

// What reaches a screen reader, at each level (docs/ui-guidelines.md section 3).
void test_announcements() {
    check::current_step = "announcements";
    using gui::Announce;
    using Said = gui::MainWindow::Said;
    const Said was{true, true, false, false, QStringLiteral("Listening")};
    Said turn = was;  // a turn: BUSY and TX change, the link doesn't
    turn.busy = turn.tx = true;
    check::is_true(gui::MainWindow::news(was, turn, Announce::SESSION, {}).isEmpty(), "SESSION: a turn's BUSY and TX are quiet");
    check::equal(gui::MainWindow::news(was, turn, Announce::ALL, {}).toStdString(), std::string("BUSY on. TX on"), "ALL: they are told");
    Said linked = was;
    linked.link = QStringLiteral("Connected to W1AW (BW2300)");
    check::equal(gui::MainWindow::news(was, linked, Announce::SESSION, {}).toStdString(), std::string("Connected to W1AW (BW2300)"),
                 "SESSION: a new link state is told");
    check::is_true(gui::MainWindow::news(was, linked, Announce::OFF, {}).isEmpty(), "OFF: nothing is");
    Said stopped = was;
    stopped.running = false;
    check::equal(gui::MainWindow::news(was, stopped, Announce::SESSION, QStringLiteral("no audio")).toStdString(),
                 std::string("The modem stopped: no audio"), "SESSION: the modem stopping is told, with why");
    check::is_true(gui::MainWindow::news(Said{}, linked, Announce::ALL, {}).isEmpty(), "the first poll only sets the baseline");

    check::is_true(gui::announce_from(QString()) == Announce::SESSION, "unsaved: SESSION, the default");
    for (Announce a : {Announce::OFF, Announce::SESSION, Announce::ALL})
        check::is_true(gui::announce_from(gui::announce_name(a)) == a, "saved and read back: " + gui::announce_name(a).toStdString());
    gui::SettingsDialog d(app::Args{}, {}, {}, false);
    check::is_true(d.announce() == Announce::SESSION, "the dialog starts at the default");
    d.set_announce(Announce::ALL);
    check::is_true(d.announce() == Announce::ALL && d.findChild<QComboBox*>(QStringLiteral("announce"))->currentIndex() == 2,
                   "and shows what it is given");
}

void test_settings_mnemonics() {
    check::current_step = "settings mnemonics";
    gui::SettingsDialog d(app::Args{}, {}, {}, false);
    auto* tabs = d.findChild<QTabWidget*>();
    QString tab_keys;
    for (int i = 0; i < tabs->count(); ++i) {
        const QChar m = mnemonic(tabs->tabText(i));
        check::is_true(!m.isNull() && !tab_keys.contains(m), "tab " + tabs->tabText(i).toStdString() + ": a mnemonic of its own");
        tab_keys += m;
    }
    // The parts of docs/ui-guidelines.md section 5, and no tab taller than the
    // Radio tab: they were fewer, and too tall with their help text.
    check::equal(tabs->count(), 4, "four tabs");
    const auto page_height = [tabs](int i) { return qobject_cast<QScrollArea*>(tabs->widget(i))->widget()->sizeHint().height(); };
    for (int i : {0, 2, 3})
        check::is_true(page_height(i) <= page_height(1), tabs->tabText(i).toStdString() + " no taller than Radio (" +
                                                             std::to_string(page_height(i)) + " and " + std::to_string(page_height(1)) + " pixels)");
    check::is_true(tabs->widget(3)->findChild<QComboBox*>(QStringLiteral("announce")) &&
                       tabs->widget(3)->findChild<QLineEdit*>(QStringLiteral("web_password")) &&
                       tabs->widget(2)->findChild<QCheckBox*>(QStringLiteral("single_carrier")) &&
                       tabs->widget(2)->findChild<QSlider*>(QStringLiteral("decoder_effort")) &&
                       tabs->widget(2)->findChild<QCheckBox*>(QStringLiteral("live_constellation")) &&
                       tabs->widget(0)->findChild<QCheckBox*>(QStringLiteral("busy_sense")),
                   "settings on their tabs");
    // one tab shows at a time: its buttons and the tab bar's must differ
    for (int i = 0; i < tabs->count(); ++i) check_mnemonics(tabs->widget(i), tab_keys, "tab " + tabs->tabText(i).toStdString());

    // settings a label can't explain carry visible help, not only a tooltip
    for (const char* name : {"decoder_effort_hint", "channel_estimator_hint", "rate_margin_hint", "tx_path_hint", "noise_rule_hint", "nods_hint", "drop_fronts_hint", "single_carrier_hint", "tx_prebuffer_hint"}) {
        const auto* h = d.findChild<QLabel*>(QLatin1String(name));
        check::is_true(h && !h->text().isEmpty(), std::string(name) + ": visible help");
    }
}

void test_noise_rule_slider() {
    check::current_step = "noise rule slider";
    app::Args a;
    gui::SettingsDialog d(a, {}, {});
    auto* s = d.findChild<QSlider*>(QStringLiteral("noise_rule"));
    auto* label = d.findChild<QLabel*>(QStringLiteral("noise_rule_value"));
    check::is_true(s && label, "slider and its value shown");
    check::is_true(s->minimum() == 0 && s->maximum() == 150 && s->value() == 100, "0-150 hundredths, at the default");
    check::equal(label->text().toStdString(), std::string("1.00 (default)"), "the default named");
    Q_EMIT s->sliderMoved(97);
    check::is_true(s->value() == 100, "dragged near 1.00: the detent holds it");
    s->setValue(90);
    Q_EMIT s->sliderMoved(90);
    check::is_true(s->value() == 90, "past the detent: free");
    s->setValue(37);
    app::Args e;
    d.apply_to(e);
    check::is_true(e.noise_rule == 0.37, "0.37 applied");
    s->setValue(0);
    check::equal(label->text().toStdString(), std::string("off"), "0 is off");
    d.apply_to(e);
    check::is_true(e.noise_rule == 0.0, "0 applied");
    a.noise_rule = 2.0;
    gui::SettingsDialog high(a, {}, {});
    high.apply_to(e);
    check::is_true(e.noise_rule == 2.0, "a weight past the slider's top kept when untouched");
}

// The pages scroll, so the dialog shrinks to fit a 768-pixel screen (#170).
void test_settings_fit_small_screen() {
    check::current_step = "settings fit a small screen";
    gui::SettingsDialog d(app::Args{}, {}, {});
    check::is_true(d.minimumSizeHint().height() < 600, "minimum height under 600 px");
}

// Decoder effort's slider: 15-40 in steps of 5, 25 by default; a command line's cap off a step (or past the
// ends) is kept when it isn't touched.
void test_decoder_effort() {
    check::current_step = "decoder effort";
    app::Args a;
    gui::SettingsDialog d(a, {}, {});
    auto* s = d.findChild<QSlider*>(QStringLiteral("decoder_effort"));
    auto* label = d.findChild<QLabel*>(QStringLiteral("decoder_effort_value"));
    check::is_true(s && label, "slider and its value shown");
    check::is_true(s->minimum() == 3 && s->maximum() == 8 && s->value() == 5, "15-40 in steps of 5, at 25");
    check::equal(label->text().toStdString(), std::string("25 (default)"), "the default named");
    s->setValue(6);
    check::equal(label->text().toStdString(), std::string("30"), "30 shown");
    app::Args e;
    d.apply_to(e);
    check::is_true(e.decoder_effort == 30, "30 applied");
    for (int off : {33, 60}) {
        a.decoder_effort = off;
        gui::SettingsDialog keep(a, {}, {});
        keep.apply_to(e);
        check::is_true(e.decoder_effort == off, "a cap off the slider's steps kept when untouched");
    }
}

void test_channel_estimator() {
    check::current_step = "channel estimator";
    app::Args a, e;
    {
        gui::SettingsDialog d(a, {}, {});
        auto* box = d.findChild<QComboBox*>(QStringLiteral("channel_estimator"));
        check::is_true(box && box->count() == 3 && box->currentText() == QStringLiteral("Lite (default; Raspberry Pi 4 or better)"), "three choices, lite by default");
        box->setCurrentIndex(box->findData(QStringLiteral("off")));
        d.apply_to(e);
        check::equal(e.channel_estimator, std::string("off"), "off applied");
        check::is_true(!app::check(e), "and a value the modem takes");
    }
    a.channel_estimator = "full";
    gui::SettingsDialog d(a, {}, {});
    d.apply_to(e);
    check::equal(e.channel_estimator, std::string("full"), "kept when untouched");
}

void test_rate_margin() {
    check::current_step = "rate margin";
    app::Args a, e;
    {
        gui::SettingsDialog d(a, {}, {});
        auto* box = d.findChild<QComboBox*>(QStringLiteral("rate_margin"));
        check::is_true(box && box->count() == 3 && box->currentText() == QStringLiteral("Normal (default)"),
                       "three choices, Normal by default");
        box->setCurrentIndex(box->findData(2));
        d.apply_to(e);
        check::equal(e.rate_margin, 2, "More applied");
        check::is_true(!app::check(e), "and a value the modem takes");
    }
    a.rate_margin = 0;
    gui::SettingsDialog d(a, {}, {});
    d.apply_to(e);
    check::equal(e.rate_margin, 0, "kept when untouched");
}

// LIVE_SETTINGS change without a restart; anything else restarts, and the dialog says so while the station runs.
void test_restart_warning() {
    check::current_step = "restart warning";
    const app::Args a;
    app::Args b = a;
    b.mycall = "N0LIVE";
    b.output_volume = -3.0;
    b.noise_rule = 0.5;
    b.decoder_effort = 30;
    b.channel_estimator = "full";
    b.rate_margin = 2;
    b.cw_id = "add";
    b.busy_sense = false;
    b.nods = false;
    b.drop_fronts = false;
    b.single_carrier = false;
    b.tx_const_env = true;
    b.ptt_on_delay_ms = 200;
    check::is_true(!app::needs_restart(a, b), "live settings: no restart");
    b.record = true;
    b.record_dir = "elsewhere";
    b.log_dir = "elsewhere";
    b.log_max_kb = 0;
    check::is_true(!app::needs_restart(a, b), "recording: no restart");
    for (auto set : {+[](app::Args& x) { x.kiss_port = 9000; }, +[](app::Args& x) { x.decode_worker = false; },
                     +[](app::Args& x) { x.tci = true; }, +[](app::Args& x) { x.kiss_bw = 500; }}) {
        app::Args c = b;
        set(c);
        check::is_true(app::needs_restart(a, c), "anything else: a restart");
    }
    gui::SettingsDialog d(a, {}, {}, true);
    auto* note = d.findChild<QLabel*>(QStringLiteral("restart_warning"));
    check::is_true(note && note->isHidden(), "no warning at first");
    d.findChild<QDoubleSpinBox*>(QStringLiteral("output_volume"))->setValue(-6.0);
    check::is_true(note->isHidden(), "volume: no warning");
    auto* kiss = d.findChild<QSpinBox*>(QStringLiteral("kiss_port"));
    kiss->setValue(9000);
    check::is_true(!note->isHidden(), "KISS port: the warning");
    kiss->setValue(a.kiss_port);
    check::is_true(note->isHidden(), "changed back: no warning");
    gui::SettingsDialog stopped(a, {}, {}, false);
    stopped.findChild<QSpinBox*>(QStringLiteral("kiss_port"))->setValue(9000);
    check::is_true(stopped.findChild<QLabel*>(QStringLiteral("restart_warning"))->isHidden(), "a stopped station: no warning");
}

#ifdef DATA2G_HAVE_RIG
// #567: while the station holds the PTT port, Test PTT keys through it; Windows won't open a serial port twice. The
// port here doesn't exist, so a test that opens it itself fails on any system.
void test_ptt_while_running(const QTemporaryDir& dir) {
    check::current_step = "Test PTT while running";
    struct Fake final : rig::RigBackend {
        std::shared_ptr<std::atomic<int>> keyed;
        void open() override {}
        void close() noexcept override {}
        void set_ptt(bool on) override { *keyed += on; }
        double frequency_hz() override { return 14.1e6; }
        std::string description() const override { return "fake"; }
    };
    const std::string in = dir.filePath(QStringLiteral("ptt_in.f32")).toStdString();
    const std::vector<float> quiet(60 * config::FS, 0.0f);
    std::ofstream(in, std::ios::binary).write(reinterpret_cast<const char*>(quiet.data()),
                                               static_cast<std::streamsize>(quiet.size() * sizeof(float)));
    app::Args a;
    a.mycall = "N0GUI";
    a.audio_io = "pipe:" + in + "," + dir.filePath(QStringLiteral("ptt_out.f32")).toStdString();
    a.rig_model = rig::MODEL_NONE;
    a.rig_device.clear();
    a.ptt_method = "rts";
    a.ptt_device = "/nonexistent/data2g-ptt";
    a.command_port = free_port_triple();
    a.kiss_port = a.command_port + 2;
    app::Station st(a);
    const auto keyed = std::make_shared<std::atomic<int>>(0);
    st.set_rig_factory([keyed](const rig::HamlibConfig&) {
        auto f = std::make_unique<Fake>();
        f->keyed = keyed;
        return f;
    });
    st.start();
    check::is_true(wait_for([&] { return st.rig_open(); }, 5000), "the station holds the rig");

    // Clicks Test PTT and returns what the message box says.
    const auto test = [](gui::SettingsDialog& d) {
        QPushButton* button = nullptr;
        for (auto* b : d.findChildren<QPushButton*>())
            if (b->text().contains(QLatin1String("PTT"))) button = b;
        check::is_true(button != nullptr, "Test PTT found");
        QString said;
        QTimer closer;
        QObject::connect(&closer, &QTimer::timeout, [&said] {
            if (auto* box = qobject_cast<QMessageBox*>(QApplication::activeModalWidget())) {
                said = box->text();
                box->accept();
            }
        });
        closer.start(20);
        if (button) button->click();
        check::is_true(wait_for([&] { return !said.isEmpty(); }, 10000), "it answers");
        return said.toStdString();
    };
    {
        gui::SettingsDialog d(a, {}, {}, true);
        d.set_station(&st);
        check::equal(test(d), std::string("PTT keyed and released."), "the station's rig is keyed");
        check::equal(keyed->load(), 1, "once");
    }
    {
        app::Args b = a;
        b.rig_dtr = "high";  // the same port, another setting: only a restart takes it
        gui::SettingsDialog d(b, {}, {}, true);
        d.set_station(&st);
        const std::string said = test(d);
        check::is_true(said.find("could not open") != std::string::npos && said.find("running modem") != std::string::npos,
                       "changed settings: why the port is taken: " + said);
        check::equal(keyed->load(), 1, "and the station's rig isn't keyed");
    }
    st.stop();
}
#endif

void test_settings(const QTemporaryDir& dir) {
    check::current_step = "settings";
    const QString ini = dir.filePath(QStringLiteral("settings.ini"));
    const app::Args a = persisted();
    {
        QSettings s(ini, QSettings::IniFormat);
        app::save_settings(s, a);
    }
    QSettings s(ini, QSettings::IniFormat);
    const app::Args b = app::load_settings(s);
    check::is_true(b == a, "settings round trip through QSettings");
    // unset optionals come back unset
    const app::Args none;
    app::save_settings(s, none);
    const app::Args c = app::load_settings(s, a);
    check::is_true(c == none, "cleared callsign and devices round trip");

    gui::SettingsDialog d(a, {QStringLiteral("Built-in"), QStringLiteral("USB Audio")}, {QStringLiteral("Built-in")});
    app::Args e;
    d.apply_to(e);
    check::is_true(e == a, "settings round trip through the dialog");

    // the interface picks what shows: TCI's server, or the devices and Hamlib
    {
        app::Args t = a;
        t.tci = true;
        gui::SettingsDialog td(t, {QStringLiteral("USB Audio")}, {});
        app::Args f;
        td.apply_to(f);
        check::is_true(f == t, "TCI round trips through the dialog");
        auto* iface = td.findChild<QComboBox*>(QStringLiteral("interface"));
        auto* host = td.findChild<QLineEdit*>(QStringLiteral("tci_host"));
        auto* hamlib = td.findChild<QWidget*>(QStringLiteral("hamlib"));
        auto* tci_box = td.findChild<QWidget*>(QStringLiteral("tci"));
        check::is_true(iface && host && hamlib && tci_box, "interface, TCI server and the two boxes found");
        if (iface && host && hamlib && tci_box) {
            check::is_true(!tci_box->isHidden() && hamlib->isHidden(), "TCI: the server shows, Hamlib does not");
            iface->setCurrentIndex(0);
            check::is_true(tci_box->isHidden() && !hamlib->isHidden(), "sound card: Hamlib shows, the server does not");
            host->clear();
            iface->setCurrentIndex(1);
            td.apply_to(f);
            check::is_true(f.tci && f.tci_host == "localhost:50001", "an empty server is the default");
        }
    }

    // model 2 with no device (rigctld on localhost) stays that, and a saved
    // 'no rig' shows as no CAT and no PTT, and stays off; neither opens anything
    app::Args r;
    {
        gui::SettingsDialog rd(r, {}, {});
        app::Args f;
        rd.apply_to(f);
        check::is_true(f == r, "model 2 default round trips through the dialog");
    }
    {
        r.rig = false;
        gui::SettingsDialog rd(r, {}, {});
        app::Args f;
        rd.apply_to(f);
        check::is_true(f == r, "rig off round trips");
        app::Args n;  // the same thing, as flags spell it
        n.rig_model = rig::MODEL_NONE;
        n.ptt_method = "vox";
        gui::SettingsDialog nd(n, {}, {}, true);
        nd.apply_to(f);
        check::is_true(f == n, "no CAT and no PTT round trips");
        check::is_true(nd.findChild<QLabel*>(QStringLiteral("restart_warning"))->isHidden(), "...and is no change to restart for");
        r.rig = true;
    }
    // CAT and PTT: picking a rig makes CAT the PTT, dropping it the reverse;
    // each PTT method shows only its own fields
    {
        gui::SettingsDialog rd(r, {}, {});
        auto* model = rd.findChild<QComboBox*>(QStringLiteral("rig_model"));
        auto* method = rd.findChild<QComboBox*>(QStringLiteral("ptt_method"));
        auto* port = rd.findChild<QLineEdit*>(QStringLiteral("ptt_device"));
        auto* cm108 = rd.findChild<QComboBox*>(QStringLiteral("cm108_device"));
        auto* ptt = rd.findChild<QWidget*>(QStringLiteral("ptt"));
        check::is_true(model && method && port && cm108 && ptt, "rig, PTT method, port, CM108 and the PTT box found");
        if (model && method && port && cm108 && ptt) {
            const auto pick = [](QComboBox* c, const QVariant& v) { c->setCurrentIndex(c->findData(v)); };
            check::is_true(!ptt->isHidden(), "sound card: the PTT box shows");
            pick(model, rig::MODEL_NONE);
            app::Args f;
            rd.apply_to(f);
            check::is_true(f.rig_model == rig::MODEL_NONE && f.ptt_method == "vox" && !f.rig, "no rig: CAT PTT becomes none");
            pick(method, QStringLiteral("rts"));
            check::is_true(port->isVisibleTo(ptt) && !cm108->isVisibleTo(ptt), "RTS: the port shows, not the CM108");
            pick(method, QStringLiteral("cm108"));
            check::is_true(!port->isVisibleTo(ptt) && cm108->isVisibleTo(ptt), "CM108: the interface shows, not the port");
            if (auto* refresh = rd.findChild<QPushButton*>(QStringLiteral("cm108_refresh"))) {
                cm108->addItem(QStringLiteral("stale"), QStringLiteral("5-5"));
                cm108->setCurrentIndex(cm108->count() - 1);
                refresh->click();
                check::is_true(cm108->currentData().toString() == QStringLiteral("5-5") && cm108->currentText().contains("not found"),
                               "refresh: re-listed, the choice kept (marked: not plugged in)");
            } else {
                check::is_true(false, "a CM108 refresh button");
            }
            pick(method, QStringLiteral("vox"));
            pick(model, 3073);
            rd.apply_to(f);
            check::is_true(f.rig && f.rig_model == 3073 && f.ptt_method == "cat", "a rig picked: CAT PTT");
        }
    }
    // rows that appear after it opens, and long device names: the window
    // widens, so no page scrolls sideways (it hid the dropdowns' arrows)
    {
        const QString name = QString(120, QLatin1Char('W'));
        app::Args w;
        w.rig = false;
        w.cm108_device = name.toStdString();
        gui::SettingsDialog rd(w, {name}, {name});
        auto* model = rd.findChild<QComboBox*>(QStringLiteral("rig_model"));
        auto* method = rd.findChild<QComboBox*>(QStringLiteral("ptt_method"));
        auto* tabs = rd.findChild<QTabWidget*>();
        check::is_true(model && method && tabs, "rig, PTT method and tabs found");
        if (model && method && tabs) {
            rd.show();
            tabs->setCurrentIndex(1);
            for (const char* m : {"vox", "rts", "cm108"}) {
                model->setCurrentIndex(model->findData(m == std::string("vox") ? rig::MODEL_NONE : 3073));
                method->setCurrentIndex(method->findData(QString::fromLatin1(m)));
                for (int i = 0; i < 5; ++i) QApplication::processEvents();
                auto* area = qobject_cast<QScrollArea*>(tabs->currentWidget());
                check::is_true(area && area->horizontalScrollBar()->maximum() == 0, std::string(m) + ": the Rig tab fits its width");
                check::is_true(rd.width() < 1000, std::string(m) + ": a long name doesn't stretch the window");
            }
        }
    }
    // the rig box: a click empties it and lists every rig; a search that picks
    // nothing is still the rig there was, and one picked after that isn't lost
    {
        gui::SettingsDialog rd(r, {}, {});
        auto* model = rd.findChild<QComboBox*>(QStringLiteral("rig_model"));
        auto* tabs = rd.findChild<QTabWidget*>();
        check::is_true(model && tabs, "rig and tabs found");
        if (model && tabs) {
            rd.show();
            tabs->setCurrentIndex(1);
            rd.activateWindow();
            model->setFocus();
            const auto settle = [] { for (int i = 0; i < 5; ++i) QApplication::processEvents(); };
            settle();
            auto* edit = model->lineEdit();
            auto* list = model->completer()->popup();
            const auto click = [&] {
                const QPointF at = edit->rect().center();
                QMouseEvent down(QEvent::MouseButtonPress, at, edit->mapToGlobal(at), Qt::LeftButton, Qt::LeftButton, {});
                QMouseEvent up(QEvent::MouseButtonRelease, at, edit->mapToGlobal(at), Qt::LeftButton, Qt::NoButton, {});
                QApplication::sendEvent(edit, &down);
                QApplication::sendEvent(edit, &up);
                settle();
            };
            const auto key = [&](QWidget* w, int k, const QString& text = {}) {
                QKeyEvent down(QEvent::KeyPress, k, Qt::NoModifier, text);
                QApplication::sendEvent(w, &down);
                settle();
            };
            const auto type = [&](const char* s) { for (; *s; ++s) key(model, 0, QString(QLatin1Char(*s))); };
            const auto leave = [&](Qt::FocusReason why) {
                list->hide();
                QFocusEvent out(QEvent::FocusOut, why);
                QApplication::sendEvent(model, &out);
                settle();
            };
            const auto chosen = [&] { app::Args f; rd.apply_to(f); return f.rig_model; };
            const QString rigctld = model->itemText(model->findData(2)), icom = model->itemText(model->findData(3073));
            click();
            check::is_true(edit->text().isEmpty() && edit->placeholderText() == rigctld, "a click empties it, the rig its placeholder");
            check::is_true(list->isVisible() && list->model()->rowCount() == model->count(), "...and lists every rig");
            check::equal(chosen(), 2, "emptied: still the rig there was");
            type("7300");
            check::is_true(list->isVisible() && list->model()->rowCount() > 0 && list->model()->rowCount() < 20, "typing narrows the list");
            check::equal(chosen(), 2, "a search, not model 7300");
            leave(Qt::PopupFocusReason);
            check::is_true(edit->text() == QStringLiteral("7300"), "its own list opening isn't leaving");
            leave(Qt::TabFocusReason);
            check::is_true(edit->text() == rigctld && edit->placeholderText().isEmpty(), "left: the rig there was");
            click();
            type("IC-7300");
            key(list, Qt::Key_Down);
            key(list, Qt::Key_Return);
            check::is_true(edit->text() == icom && chosen() == 3073, "picked from the list");
            click();
            check::is_true(edit->text().isEmpty() && edit->placeholderText() == icom, "a click after a pick: empty again");
            type("zzz");
            check::equal(chosen(), 3073, "a search after a pick: the pick");
            key(model, Qt::Key_Escape);
            check::is_true(rd.isVisible() && edit->text() == icom, "Esc: the pick back, the dialog still open");
            click();
            key(list, Qt::Key_Down);
            key(list, Qt::Key_Escape);
            check::is_true(!list->isVisible() && edit->text() == icom && chosen() == 3073, "Esc in the list: the pick back");
            click();
            type("1");
            leave(Qt::TabFocusReason);
            check::equal(chosen(), 1, "a whole model number typed is a pick");
        }
    }
    // older settings: rigctld's address apart, "host" for --listen
    QSettings legacy(dir.filePath(QStringLiteral("legacy.ini")), QSettings::IniFormat);
    legacy.setValue("rigctld_host", QStringLiteral("old.lan"));
    legacy.setValue("rigctld_port", 4534);
    legacy.setValue("host", QStringLiteral("0.0.0.0"));
    const app::Args l = app::load_settings(legacy);
    check::is_true(l.rig && l.rig_device == "old.lan:4534" && l.listen == "0.0.0.0", "older settings: rigctld's address, host");
    legacy.setValue("rigctld_port", 0);
    check::is_true(!app::load_settings(legacy).rig, "older settings: rigctld port 0 is no rig");
    app::save_settings(legacy, l);
    check::is_true(!legacy.contains("rigctld_port") && !legacy.contains("host"), "...and saving drops the old keys");
}

// The profile's settings file name (app/settings.cpp): data2g.conf, FM's data2g-fm.conf.
QString conf_name() {
    return config::PROFILE == "hf" ? QStringLiteral("data2g.conf") : QStringLiteral("data2g-fm.conf");
}

// open_config: a data2g.conf beside the program before the config dir's, and
// --config's before both.
void test_config_beside_program(const QTemporaryDir& dir) {
    check::current_step = "config file beside the program";
    const QString beside = QCoreApplication::applicationDirPath() + QStringLiteral("/") + conf_name();
    if (QFile::exists(beside)) {
        check::is_true(false, "no data2g.conf beside the test before it runs");
        return;
    }
    struct Remove {
        QString path;
        ~Remove() { QFile::remove(path); }
    } cleanup{beside};
    QFile made(beside);
    check::is_true(made.open(QIODevice::WriteOnly), "the test can write beside itself");
    made.close();
    char prog[] = "data2g-gui";
    char* bare[] = {prog};
    const QString other = dir.filePath(QStringLiteral("beside-other.conf"));
    QByteArray other_arg = ("--config=" + other).toLocal8Bit();
    char* with[] = {prog, other_arg.data()};
    check::is_true(QFileInfo(app::open_config(1, bare)->fileName()) == QFileInfo(beside), "a data2g.conf beside the program is the one used");
    check::is_true(QFileInfo(app::settings_store()->fileName()) == QFileInfo(beside), "...by settings_store() too");
    check::is_true(QFileInfo(app::open_config(2, with)->fileName()) == QFileInfo(other), "--config over it");
}

// open_config: data2g.conf in the config dir, the old store moved to it once;
// --config's file instead, with nothing moved.
void test_config_file(const QTemporaryDir& dir) {
#ifdef Q_OS_LINUX  // the old store an ini file renamed; XDG_CONFIG_HOME the config dir
    check::current_step = "config file";
    QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope, dir.filePath(QStringLiteral("old")));
    qputenv("XDG_CONFIG_HOME", dir.filePath(QStringLiteral("new")).toUtf8());
    QString old_file;
    {
        QSettings old(QStringLiteral("Data2G"), QStringLiteral("data2g-gui"));
        old.setValue("mycall", QStringLiteral("OLD1"));
        old_file = old.fileName();
    }
    const QString conf = dir.filePath(QStringLiteral("new/Data2G/") + conf_name());
    char prog[] = "data2g-gui";
    char* bare[] = {prog};
    const QString other = dir.filePath(QStringLiteral("other.conf"));
    QByteArray other_arg = ("--config=" + other).toLocal8Bit();
    char* with[] = {prog, other_arg.data()};
    check::is_true(app::open_config(2, with)->fileName() == other && QFile::exists(old_file) && !QFile::exists(conf),
                   "--config: its file, nothing moved");
    const auto s = app::open_config(1, bare);
    if (config::PROFILE == "hf")
        check::is_true(s->fileName() == conf && s->value("mycall").toString() == "OLD1" && !QFile::exists(old_file),
                       "data2g-gui.conf moved to data2g.conf");
    else  // the old store was HF's: FM starts its own file and leaves it be
        check::is_true(s->fileName() == conf && !s->contains("mycall") && QFile::exists(old_file),
                       "FM: its own file, the old HF store left alone");
    check::is_true(app::settings_store()->fileName() == conf, "settings_store() opens the same file");
#else
    (void)dir;
#endif
}

void test_window(const QTemporaryDir& dir) {
    check::current_step = "window: synthesize a CQ";
    std::string cq_mode;
    auto burst = cq_burst(&cq_mode);
    if (config::PROFILE == "hf") {  // 4 s on, a burst of someone's session, without its front
        std::mt19937 rng(3);
        std::normal_distribution<float> noise(0.0f, 0.005f);
        Mat<std::uint8_t> coded(2, static_cast<std::size_t>(singlecarrier::mode("sc24-8-r2/3")->coded_bits));
        for (auto& bit : coded.data) bit = rng() & 1;
        const auto x = singlecarrier::modulate_coded(coded, *singlecarrier::mode("sc24-8-r2/3"), false);
        for (int i = 0; i < 4 * config::FS; ++i) burst.push_back(noise(rng));
        for (const double v : x) burst.push_back(static_cast<float>(0.1 * v) + noise(rng));
        for (int i = 0; i < 2 * config::FS; ++i) burst.push_back(noise(rng));
        const auto others = session_audio();
        burst.insert(burst.end(), others.begin(), others.end());
        for (int i = 0; i < 2 * config::FS; ++i) burst.push_back(noise(rng));
    }
    check::is_true(!cq_mode.empty() && burst.size() > 2u * config::FS, "a CQ burst synthesized");
    const std::string in = dir.filePath(QStringLiteral("in.f32")).toStdString();
    const std::string out = dir.filePath(QStringLiteral("out.f32")).toStdString();
    std::ofstream(in, std::ios::binary).write(reinterpret_cast<const char*>(burst.data()),
                                               static_cast<std::streamsize>(burst.size() * sizeof(float)));

    app::Args a;
    a.mycall = "N0GUI";
    a.audio_io = "pipe:" + in + "," + out;
    a.rig = false;
    a.command_port = free_port_triple();
    a.kiss_port = a.command_port + 2;  // KISS always runs: a port of its own
    QSettings store(dir.filePath(QStringLiteral("window.ini")), QSettings::IniFormat);
    // Heights: the offscreen screen is narrower than the window can be.
    const auto saved_height = [&store] {
        QWidget probe;
        probe.restoreGeometry(store.value(QStringLiteral("gui/geometry")).toByteArray());
        return probe.height();
    };
    {
        QWidget last;  // where the window was left by the run before
        last.resize(760, 600);
        store.setValue(QStringLiteral("gui/geometry"), last.saveGeometry());
    }
    check::current_step = "window: start the station";
    gui::MainWindow w(a, store);
    w.show();
    check::is_true(w.station().running(), "station running");
    check::equal(w.height(), 600, "the window opens at the size it was left at");
    {
        // macOS: any other role and Qt moves the entry to the application menu, emptying File
        QStringList seen;
        for (const QAction* m : w.menuBar()->actions())
            for (const QAction* e : m->menu()->actions())
                if (!e->isSeparator()) {
                    seen << m->text() + QLatin1Char('>') + e->text();
                    check::is_true(e->menuRole() == QAction::NoRole, "menu entries keep NoRole");
                }
#ifdef Q_OS_WIN
        const std::string exit = "E&xit";
#else
        const std::string exit = "&Quit";
#endif
        check::equal(seen.join(QLatin1Char(' ')).toStdString(),
                     std::string("&File>&Settings\xE2\x80\xA6 ") + (config::PROFILE == "hf" ? "&File>S&ounding\xE2\x80\xA6 " : "") + "&File>" + exit + " &Help>Open &log folder &Help>&About Data2G", "File and Help menus");
        QString menus;
        for (const QAction* m : w.menuBar()->actions()) menus += mnemonic(m->text());
        check_mnemonics(&w, menus, "main window");
        check_mnemonics(w.findChild<QWidget*>(QStringLiteral("monitor")), QString(), "monitor window");
        QMenu wf_menu;
        w.fill_waterfall_menu(wf_menu);
        const auto acts = wf_menu.actions();
        const auto clear = std::find_if(acts.begin(), acts.end(), [](const QAction* x) { return x->text() == QStringLiteral("Clear CLIP"); });
        check::is_true(clear != acts.end(), "the waterfall menu can clear CLIP (no mouse needed)");
    }
    auto* link = w.findChild<QLabel*>(QStringLiteral("link_state"));
    auto* mode = w.findChild<QLabel*>(QStringLiteral("mode"));
    auto* busy = w.findChild<QLabel*>(QStringLiteral("busy"));
    auto* log = w.findChild<QTableWidget*>(QStringLiteral("burst_log"));
    check::is_true(link && mode && busy && log, "labels found");
    if (!(link && mode && busy && log)) return;
    w.poll();
    check::equal(link->text().toStdString(), std::string("Not listening"), "link idle at start");
    check::equal(busy->accessibleName().toStdString(), std::string("BUSY: off"), "a lamp's state is in its accessible name");
    check::equal(w.findChild<QLabel*>(QStringLiteral("ptt"))->accessibleName().toStdString(), std::string("TX: off"), "TX's too");
    auto* dial = w.findChild<QLabel*>(QStringLiteral("dial"));
    check::is_true(dial && dial->isHidden(), "no dial frequency unless the rig is polled");
    // monitoring on before the CQ arrives (after a second of silence), its window still closed
    auto* monitoring = w.findChild<QCheckBox*>(QStringLiteral("monitoring"));
    auto* monitor = w.findChild<QPlainTextEdit*>(QStringLiteral("monitor_text"));
    auto* monitor_format = w.findChild<QComboBox*>(QStringLiteral("monitor_format"));
    check::is_true(monitoring && !monitoring->isChecked(), "monitoring off at first");
    check::is_true(monitor && monitor_format && !monitor->isVisible(), "monitor window closed");
    if (!(monitoring && monitor && monitor_format)) return;
    monitoring->setChecked(true);
    check::is_true(store.value(QStringLiteral("gui/monitoring")).toBool(), "monitoring saved");
    auto* follow = w.findChild<QCheckBox*>(QStringLiteral("follow"));
    check::is_true(follow && !follow->isChecked() && follow->isEnabled(), "following off at first, and offered while monitoring");
    if (!follow) return;
    monitoring->setChecked(false);
    check::is_true(!follow->isEnabled(), "not offered without monitoring");
    monitoring->setChecked(true);

    check::current_step = "window: VARA client";
    QTcpSocket client;
    client.connectToHost(QHostAddress::LocalHost, static_cast<quint16>(a.command_port));
    check::is_true(client.waitForConnected(5000), "VARA client connected");
    client.write("LISTEN ON\r");
    check::is_true(wait_for([&] { return link->text() == QStringLiteral("Listening"); }, 5000), "link listening");
    check::is_true(w.last_announcement().contains(QStringLiteral("Listening")), "the new link state is announced");

    // a second client on the command port joins the first; neither is dropped, a reply goes to the asker only
    check::current_step = "window: second client";
    QTcpSocket second;
    second.connectToHost(QHostAddress::LocalHost, static_cast<quint16>(a.command_port));
    check::is_true(second.waitForConnected(5000), "second client connected");
    second.write("VERSION\r");
    QByteArray first_heard, second_heard;
    check::is_true(wait_for([&] {
                       first_heard += client.readAll();
                       second_heard += second.readAll();
                       return second_heard.contains("VERSION");
                   }, 5000),
                   "the asker got the reply");
    wait_for([] { return false; }, 300);
    first_heard += client.readAll();
    check::is_true(!first_heard.contains("VERSION"), "the other client did not");
    check::is_true(client.state() == QAbstractSocket::ConnectedState, "the first client is still connected");
    second.disconnectFromHost();
    wait_for([&] { return second.state() == QAbstractSocket::UnconnectedState; }, 2000);
    wait_for([] { return false; }, 200);
    check::is_true(link->text() == QStringLiteral("Listening"), "one client gone, the session stays");

    check::current_step = "window: hear the CQ";
    bool busy_seen = false;
    const bool heard = wait_for(
        [&] {
            busy_seen |= busy->property("lit").toBool();
            return log->rowCount() > 0;
        },
        30000);
    check::is_true(heard, "a burst in the log");
    check::is_true(busy_seen, "BUSY lit while it arrived");
    if (heard) {
        check::is_true(log->item(0, 2)->text().startsWith(QString::fromStdString(cq_mode)), "logged in the CQ's mode");
        check::equal(log->item(0, 4)->text().toStdString(), std::string("OK"), "logged ok");
        check::equal(log->item(0, 1)->text().toStdString(), std::string("N0CQ"), "logged with who sent it");
        check::is_true(log->item(0, 3)->text() != QStringLiteral("-"), "an SNR logged");
        // The row can be a poll ahead of the label and the plot: the station gives out the mode only once the
        // engine's block is done, and poll() reads both before it takes the bursts.
        check::is_true(wait_for([&] { return mode->text().startsWith(QString::fromStdString(cq_mode)); }, 5000), "mode label shows it");
        const auto& plot = w.findChild<gui::ConstellationPlot*>(QStringLiteral("constellation"))->shown();
        wait_for([&] { return plot.mode == cq_mode && !plot.live; }, 5000);
        check::equal(plot.mode, cq_mode, "constellation plot shows the CQ");
        check::is_true(!plot.live && !plot.lost, "the decoded burst's plot, not the live view");
        check::is_true(!plot.symbols.empty() && !plot.points.empty(), "with symbols and the mode's points");
        // a clean loopback, but our TX clipping spreads each point: 0.5 is half QPSK's spacing
        std::size_t near = 0;
        for (const auto& z : plot.symbols) {
            float d = 1e9f;
            for (const auto& q : plot.points) d = std::min(d, std::abs(z - q));
            near += d < 0.5f;
        }
        check::is_true(near > plot.symbols.size() * 9 / 10, "symbols land on the constellation");
    }
    check::is_true(wait_for([&] { return monitor->toPlainText().contains(QStringLiteral("CQ N0CQ bw 2")); }, 5000),
                   "the monitor dumped the CQ, its window closed");
    w.open_monitor();
    check::is_true(monitor->isVisible() && monitor->toPlainText().contains(QStringLiteral("CQ N0CQ bw 2")),
                   "opened, the CQ in its scrollback");
    monitor_format->setCurrentIndex(1);
    check::is_true(monitor->toPlainText().contains(QStringLiteral("CQ N0CQ bw 2")), "re-rendered as hex, the CQ kept");
    QByteArray said;
    check::is_true(wait_for([&] {
                       said += client.readAll();
                       return said.contains(QByteArray::fromStdString("CQFRAME N0CQ " + arq::bw_name(2)));
                   }, 5000),
                   "the client heard CQFRAME");
    // on for the bursts that need it alone: the search is heavy, and on a slow machine (CI's emulated ARM) the audio falls
    // behind under it, too late for what the checks before and after this look for while a burst is on the air
    follow->setChecked(true);
    check::is_true(store.value(QStringLiteral("gui/follow_sessions")).toBool(), "following saved");
    if (config::PROFILE == "hf")
        check::is_true(wait_for([&] { return monitor->toPlainText().contains(QStringLiteral("sc24-8-r2/3")); }, 15000),
                       "following: a burst without its front is in the monitor");
    if (config::PROFILE == "hf") {
        const auto result = [&](const QString& r) { return !log->findItems(r, Qt::MatchExactly).isEmpty(); };
        check::is_true(wait_for([&] { return result(QStringLiteral("Undecoded")); }, 5000), "nobody's: undecoded");
        check::is_true(wait_for([&] { return result(QStringLiteral("Another session")); }, 60000), "a session of others', named by the monitor");
        const auto named = [&](const QString& call) {
            const auto rows = log->findItems(QStringLiteral("Another session"), Qt::MatchExactly);
            return std::any_of(rows.begin(), rows.end(), [&](const QTableWidgetItem* x) { return log->item(x->row(), 1)->text() == call; });
        };
        check::is_true(wait_for([&] { return named(QStringLiteral("W1AW")) && named(QStringLiteral("K2XYZ")); }, 60000), "each side of it by its callsign");
        wait_for([&] { return !busy->property("lit").toBool(); }, 20000);
    }
    follow->setChecked(false);
    wait_for([&] { return w.station().counters().backlog_s < 0.2; }, 20000);  // caught up: what is sent next shows as it goes
    const app::AudioCounters c = w.station().counters();
    check::is_true(c.overflows == 0 && c.dropped == 0 && c.underruns == 0 && c.decode_dropped == 0, "no audio faults");

    // our own CQ: its audio goes on the waterfall (TX colours) while PTT is up
    check::current_step = "window: transmit";
    auto* ptt = w.findChild<QLabel*>(QStringLiteral("ptt"));
    client.write("CQFRAME N0GUI 500\r");
    bool keyed = false, tapped_tx = false;
    const bool sent = wait_for(
        [&] {
            if (ptt && ptt->property("lit").toBool()) {
                keyed = true;
                bool tx = false;
                w.station().input_tail(1, nullptr, &tx);
                tapped_tx |= tx;
            }
            return keyed && ptt && !ptt->property("lit").toBool();
        },
        30000);
    check::is_true(sent, "PTT up for our CQ, then down");
    check::is_true(tapped_tx, "the waterfall was fed our TX audio while keyed");
    monitor_format->setCurrentIndex(0);
    check::is_true(wait_for([&] { return monitor->toPlainText().contains(QStringLiteral("CQ N0GUI bw 0")); }, 5000),
                   "the monitor dumped our CQ");
    {
        // ours in a colour of its own, what was heard in the view's
        const auto colour = [&](const QString& line) {
            for (QTextBlock b = monitor->document()->begin(); b.isValid(); b = b.next())
                if (b.text().contains(line)) return b.charFormat().foreground().color();
            return QColor();
        };
        const QColor ours = colour(QStringLiteral("CQ N0GUI bw 0")), theirs = colour(QStringLiteral("CQ N0CQ bw 2"));
        check::is_true(ours.isValid() && ours != theirs, "our CQ in a colour of its own");
        check::is_true(monitor->toPlainText().contains(QStringLiteral(" TX ")), "marked TX");
    }

    check::current_step = "window: screenshot";
    check::is_true(w.grab().save(QStringLiteral(DATA2G_GUI_SHOT)), "screenshot saved");

    // a restart on new settings listens again on the same ports
    check::current_step = "window: restart";
    a.mycall = "N1GUI";
    const auto cqs = [&] { return log->findItems(QStringLiteral("N0CQ"), Qt::MatchExactly).size(); };
    const auto cqs_before = cqs();
    monitoring->setChecked(false);
    w.restart(a);
    check::is_true(w.station().running(), "station restarted");
    check::is_true(wait_for([&] { return cqs() > cqs_before; }, 30000), "the CQ again: named without monitoring");
    QTcpSocket again;
    again.connectToHost(QHostAddress::LocalHost, static_cast<quint16>(a.command_port));
    check::is_true(again.waitForConnected(5000), "command port open after the restart");

    // live settings: the client stays; anything else is the caller's restart
    check::current_step = "window: live update";
    app::Args live = w.station().args();
    live.output_volume -= 3.0;
    live.mycall = "N2GUI";
    w.apply_settings(live);
    check::is_true(w.station().args() == live, "the station's args are the new ones");
    wait_for([] { return false; }, 300);  // a dropped client would show by now
    check::is_true(again.state() == QAbstractSocket::ConnectedState, "the command client kept");
    // recording on: a run folder of its own, started where the engine is (its start event)
    live.record = true;
    live.record_dir = dir.filePath(QStringLiteral("live-rec")).toStdString();
    w.apply_settings(live);
    const auto runs = [&] {
        const QDir d(QString::fromStdString(live.record_dir));
        const auto l = d.entryList(QDir::Dirs | QDir::NoDotAndDotDot);
        return l.isEmpty() ? QString() : d.filePath(l.first());
    };
    check::is_true(wait_for([&] { return QFile::exists(runs() + QStringLiteral("/events.jsonl")); }, 5000),
                   "recording started live");
    check::is_true(again.state() == QAbstractSocket::ConnectedState, "the command client kept through it");
    live.record = false;
    live.log_dir = dir.filePath(QStringLiteral("live-log")).toStdString();
    w.apply_settings(live);
    const auto log_files = [&] { return QDir(QString::fromStdString(live.log_dir)).entryList({QStringLiteral("data2g*.log")}).size(); };
    check::equal(static_cast<int>(log_files()), 1, "a log folder set live: a file in it");
    check::is_true(again.state() == QAbstractSocket::ConnectedState, "the command client kept through that too");
    {
        // Help > Open log folder, with the desktop's file manager stood in for.
        // A QTextBrowser because the handler must be a slot taking a QUrl, and this file has no moc.
        struct Opener : QTextBrowser {
            QUrl url;
            void doSetSource(const QUrl& u, QTextDocument::ResourceType) override { url = u; }
        } opener;
        QDesktopServices::setUrlHandler(QStringLiteral("file"), &opener, "setSource");
        QMenu* help = w.menuBar()->actions().last()->menu();
        auto* open_logs = w.findChild<QAction*>(QStringLiteral("open_log_folder"));
        Q_EMIT help->aboutToShow();
        check::is_true(open_logs->isEnabled(), "the log folder can be opened while logging to files");
        open_logs->trigger();
        check::equal(opener.url.toLocalFile().toStdString(), live.log_dir, "the log folder opened");
        app::Args off = live;
        off.log_max_kb = 0;
        w.apply_settings(off);
        Q_EMIT help->aboutToShow();
        check::is_true(!open_logs->isEnabled(), "not while logging to files is off");
        QDesktopServices::unsetUrlHandler(QStringLiteral("file"));
    }
    live.log_max_kb = 0;  // off again: closed before the temporary folder goes
    w.apply_settings(live);
    live.kiss_port += 1;
    w.apply_settings(live);
    check::is_true(wait_for([&] { return again.state() != QAbstractSocket::ConnectedState; }, 5000),
                   "a port change restarts: the client dropped");
    check::is_true(w.station().running() && w.station().args() == live, "running on the new port");
    check::current_step = "window: resize";
    w.resize(w.width(), 620);
    check::is_true(wait_for([&] { return saved_height() == 620; }, 3000), "a resize is saved without closing the window");
    check::current_step = "window: settings with no working audio";
    qputenv("DATA2G_AUDIO_BACKEND", "no-such-backend");  // miniaudio's device list throws (the Qt backend ignores it)
    bool opened = false;
    QTimer::singleShot(200, [&] {
        if (auto* d = qobject_cast<QDialog*>(QApplication::activeModalWidget())) {
            opened = true;
            d->reject();
        }
    });
    w.menuBar()->actions().first()->menu()->actions().first()->trigger();  // File > Settings...
    qunsetenv("DATA2G_AUDIO_BACKEND");
    check::is_true(opened, "the settings dialog opens when the audio devices can't be listed");
    check::current_step = "window: close";
}

// The Sounding dialog: the note follows the choice, the button starts it and cancels it, a refusal is said.
void test_sounding(const QTemporaryDir& dir) {
    check::current_step = "sounding dialog";
    if constexpr (config::PROFILE != "hf") return;
    const std::string in = dir.filePath(QStringLiteral("sounding.f32")).toStdString();
    std::ofstream(in, std::ios::binary).close();  // silence
    app::Args a;
    a.audio_io = "pipe:" + in + "," + dir.filePath(QStringLiteral("sounding-out.f32")).toStdString();
    a.rig = false;
    a.command_port = free_port_triple();
    a.kiss_port = a.command_port + 2;
    QSettings store(dir.filePath(QStringLiteral("sounding.ini")), QSettings::IniFormat);
    gui::MainWindow w(a, store);
    w.open_sounding();
    auto* dialog = w.findChild<QDialog*>(QStringLiteral("sounding"));
    auto* bands = w.findChild<QComboBox*>(QStringLiteral("sounding_bands"));
    auto* duration = w.findChild<QLabel*>(QStringLiteral("sounding_duration"));
    auto* state = w.findChild<QLabel*>(QStringLiteral("sounding_state"));
    auto* send = w.findChild<QPushButton*>(QStringLiteral("sounding_send"));
    check::is_true(dialog && bands && duration && state && send, "the dialog's widgets");
    if (!(dialog && bands && duration && state && send)) return;
    check::is_true(dialog->isVisible() && bands->count() == 3, "open, with three choices");
    check_mnemonics(dialog, QString(), "sounding dialog");

    send->click();
    check::is_true(wait_for([&] { return state->text().contains(QStringLiteral("no callsign")); }, 5000), "no callsign: refused, and said so");
    check::is_true(!w.station().ptt(), "nothing sent");
    app::Args b = w.station().args();
    b.mycall = "N0GUI";
    w.apply_settings(b);

    QStringList notes;
    for (int i = 0; i < 3; ++i) {
        bands->setCurrentIndex(i);
        notes << duration->text();
    }
    auto* repeats = w.findChild<QSpinBox*>(QStringLiteral("sounding_repeats"));
    auto* unkey = w.findChild<QCheckBox*>(QStringLiteral("sounding_unkey"));
    check::is_true(repeats && unkey && repeats->value() == 2 && !unkey->isChecked(), "2 repeats on one PTT by default");
    if (!(repeats && unkey)) return;
    repeats->setValue(3);
    check::is_true(duration->text() != notes[2], "the duration follows the repeats");
    unkey->setChecked(true);
    std::printf("  soundings: %s\n", notes.join(QStringLiteral(", ")).toStdString().c_str());
    check::is_true(notes[0] != notes[1] && notes[1] != notes[2] && !notes[0].startsWith(QStringLiteral("0 min")), "each choice's duration");

    send->click();
    check::is_true(wait_for([&] { return w.station().ptt() && state->text().startsWith(QStringLiteral("Sending")); }, 10000), "sending");
    check_mnemonics(dialog, QString(), "sounding dialog, sending");
    check::is_true(send->text().remove(QLatin1Char('&')) == QStringLiteral("Cancel") && !bands->isEnabled() && !repeats->isEnabled() && !unkey->isEnabled(), "the button cancels now");
    const QString shot = qEnvironmentVariable("DATA2G_GUI_SOUNDING_SHOT");
    if (!shot.isEmpty()) dialog->grab().save(shot);
    send->click();
    check::is_true(wait_for([&] { return !w.station().ptt() && state->text() == QStringLiteral("Not sending"); }, 5000), "cancelled");
}

// TX audio goes on the waterfall in its own colours and stays off the meter:
// full-scale noise as TX, then as RX.
void test_waterfall_tx() {
    check::current_step = "waterfall TX";
    gui::Waterfall wf(nullptr, 1);
    wf.resize(200, 100);
    std::uint64_t total = 0;
    bool as_tx = true;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    wf.set_source([&](std::size_t n, std::uint64_t* t, bool* tx) {
        std::vector<double> x(n);
        for (auto& v : x) v = u(rng);
        total += config::FS / 10;
        *t = total;
        *tx = as_tx;
        return x;
    });
    const auto top_pixel = [&] { return wf.grab().toImage().pixelColor(50, 0); };

    wf.tick();
    const QColor tx = top_pixel();
    check::is_true(tx.red() > tx.green() + 50 && tx.blue() > tx.green(), "TX row in TX colours (magenta, not RX's ramp)");
    check::equal(wf.peak(), 0.0, "TX audio stays off the input meter");
    check::is_true(!wf.clip_latched(), "full-scale TX audio doesn't latch CLIP");

    as_tx = false;
    wf.tick();
    const QColor rx = top_pixel();
    check::is_true(rx.green() > rx.blue() + 100, "RX row back on the RX ramp");
    check::is_true(wf.peak() > 0.9 && wf.clip_latched(), "full-scale input does latch CLIP");

    check::current_step = "waterfall: keyboard and screen reader";
    check::is_true(!wf.accessibleName().isEmpty(), "the waterfall has an accessible name");
    check::is_true(wf.accessibleDescription().contains(QStringLiteral("Receive level 0 dBFS")) &&
                       wf.accessibleDescription().contains(QStringLiteral("CLIP")),
                   "its description gives the level and CLIP as text");
    wf.clear_clip();
    check::is_true(!wf.accessibleDescription().contains(QStringLiteral("CLIP")), "and drops CLIP once cleared");
    check::is_true(wf.focusPolicy() & Qt::TabFocus, "it takes focus from the keyboard");
    int asked = 0;
    QObject::connect(&wf, &QWidget::customContextMenuRequested, [&asked](const QPoint&) { ++asked; });
    QKeyEvent shift_f10(QEvent::KeyPress, Qt::Key_F10, Qt::ShiftModifier);
    QApplication::sendEvent(&wf, &shift_f10);
    QKeyEvent menu_key(QEvent::KeyPress, Qt::Key_Menu, Qt::NoModifier);
    QApplication::sendEvent(&wf, &menu_key);
    QKeyEvent f10(QEvent::KeyPress, Qt::Key_F10, Qt::NoModifier);
    QApplication::sendEvent(&wf, &f10);
    check::equal(asked, 2, "Shift+F10 and the menu key ask for its menu, plain F10 doesn't");

    const auto edge = [&wf] { return wf.grab().toImage().pixelColor(1, wf.height() / 2); };
    wf.show();
    wf.activateWindow();
    wf.setFocus();
    wait_for([&wf] { return wf.hasFocus(); }, 2000);
    check::is_true(wf.hasFocus() && edge() == wf.palette().color(QPalette::Highlight), "focused: a ring in the highlight colour");
    wf.clearFocus();
    check::is_true(edge() != wf.palette().color(QPalette::Highlight), "no ring without focus");
}

// The plot's width as its window resizes. (Its points: tests/test_rx_plot.cpp.)
void test_constellation_plot() {
    check::current_step = "constellation: square";
    QWidget host;
    auto* row = new QHBoxLayout(&host);
    row->addWidget(new QWidget, 1);
    auto* c = new gui::ConstellationPlot;
    row->addWidget(c);
    host.show();
    // wide windows: as wide as the row is tall; narrow ones: 30% of the window wide, the height spare
    for (const QSize s : {QSize(900, 200), QSize(700, 320), QSize(400, 150), QSize(400, 300), QSize(300, 400)}) {
        host.resize(s);
        wait_for([] { return false; }, 50);
        const std::string at = " at " + std::to_string(s.width()) + "x" + std::to_string(s.height());
        check::equal(c->width(), std::min(c->height(), s.width() * 3 / 10), "as wide as tall, up to 30%" + at);
    }
    check::is_true(!c->accessibleName().isEmpty(), "the plot has an accessible name");
    app::RxConstellation rc;
    rc.mode = "qpsk-r1/2";
    rc.live = true;
    c->set(rc);
    check::is_true(c->accessibleDescription().contains(QStringLiteral("qpsk-r1/2 burst, still arriving")),
                   "its description names the mode, and that it is live");
    // a faded symbol's dot is dimmer than a strong one's, and still there
    rc.live = false;
    rc.points = {{1, 1}};  // sets the scale; the dots sit clear of its cross
    rc.symbols = {{-0.5f, -0.5f}, {0.5f, -0.5f}};
    rc.weights = {1.0f, 0.0f};
    c->set(rc);
    const QImage shot = c->grab().toImage();
    int left = 0, right = 0;  // the greenest pixel in each lower quadrant, off the axes
    for (int y = shot.width() / 2 + 3; y < shot.width(); ++y)
        for (int x = 0; x < shot.width(); ++x) {
            if (std::abs(x - shot.width() / 2) < 3) continue;
            int& g = x < shot.width() / 2 ? left : right;
            g = std::max(g, shot.pixelColor(x, y).green());
        }
    check::is_true(right > 10 && left > 2 * right, "the faded dot dimmer, but visible");
    // a failed codeword's symbol is amber (more red than green), one that decoded isn't; the count is in words too
    rc.weights = {1.0f, 1.0f};
    rc.failed = {1, 0};
    rc.n_failed = 2;
    rc.n_cw = 6;
    c->set(rc);
    const QImage marked = c->grab().toImage();
    int red[2] = {0, 0};  // the most red over green in each lower quadrant, off the axes and the crosses
    for (int y = marked.width() / 2 + 3; y < marked.width(); ++y)
        for (int x = 0; x < marked.width(); ++x)
            if (std::abs(x - marked.width() / 2) >= 3) {
                const QColor q = marked.pixelColor(x, y);
                int& r = red[x > marked.width() / 2];
                r = std::max(r, q.red() - q.green());
            }
    check::is_true(red[0] > 30 && red[1] <= 0, "the failed codeword's dot amber, the other green");
    check::is_true(c->accessibleDescription().contains(QStringLiteral("4 of 6 codewords decoded")), "its description counts them");
}

// The burst log stays pinned to the top (newest) by default even when a
// previously selected row ages past MAX_LOG_ROWS and is trimmed (#294), and
// keeps the visible row stationary when the user has scrolled down.
void test_burst_log_scroll(const QTemporaryDir& dir) {
    for (const auto mode : {QAbstractItemView::ScrollPerItem, QAbstractItemView::ScrollPerPixel}) {
        const std::string tag = mode == QAbstractItemView::ScrollPerPixel ? "pixel" : "item";
        check::current_step =
            mode == QAbstractItemView::ScrollPerPixel ? "burst log scroll (pixel)" : "burst log scroll (item)";
        app::Args a;
        a.sample_rate = 1;  // rejected by app::check: no audio device or ports opened
        QSettings store(dir.filePath(QStringLiteral("scroll-%1.ini").arg(QString::fromStdString(tag))), QSettings::IniFormat);
        gui::MainWindow w(a, store);
        w.resize(720, 560);
        w.show();
        QCoreApplication::processEvents();
        auto* log = w.findChild<QTableWidget*>(QStringLiteral("burst_log"));
        check::is_true(log != nullptr, "burst_log found");
        if (!log) return;
        log->setVerticalScrollMode(mode);
        QScrollBar* bar = log->verticalScrollBar();

        int next_id = 0;
        const auto make_bursts = [&](int n) {
            std::vector<app::BurstLogEntry> out;
            out.reserve(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                app::BurstLogEntry e;
                e.when = std::chrono::system_clock::now();
                e.mode = "b" + std::to_string(next_id++);
                e.n_cw = 1;
                e.decoded = 1;
                e.snr_db = 5.0;
                out.push_back(std::move(e));
            }
            return out;
        };
        const auto top_text = [&] {
            const int r = log->rowAt(0);
            return r >= 0 && log->item(r, 2) ? log->item(r, 2)->text().toStdString() : std::string();
        };

        // 1. Growing (< MAX_LOG_ROWS): default stays pinned at the top (newest).
        w.append_bursts(make_bursts(30));
        QCoreApplication::processEvents();
        check::equal(bar->value(), bar->minimum(), tag + ": starts pinned at top");
        check::equal(top_text(), std::string("b29 x1"), tag + ": newest at top");

        // 2. Scrolled down while still below MAX_LOG_ROWS: stays anchored on the same burst.
        bar->setValue(bar->maximum());
        QCoreApplication::processEvents();
        const std::string anchored_grow = top_text();
        check::is_true(!anchored_grow.empty() && bar->value() > bar->minimum(), tag + ": scrolled to bottom");
        w.append_bursts(make_bursts(3));
        QCoreApplication::processEvents();
        check::equal(top_text(), anchored_grow, tag + ": scrolled view stays anchored while growing");

        // 3. Regression #294: click row 0, let it drift to the oldest row and be trimmed at MAX_LOG_ROWS.
        bar->setValue(bar->minimum());
        log->setCurrentCell(0, 0);
        QCoreApplication::processEvents();
        w.append_bursts(make_bursts(gui::MainWindow::MAX_LOG_ROWS - log->rowCount()));
        QCoreApplication::processEvents();
        // Now the table is full; put currentIndex on the very last row, scroll to top, and append.
        log->setCurrentCell(log->rowCount() - 1, 0);
        bar->setValue(bar->minimum());
        QCoreApplication::processEvents();
        w.append_bursts(make_bursts(1));
        QCoreApplication::processEvents();
        check::equal(log->rowCount(), gui::MainWindow::MAX_LOG_ROWS, tag + ": capped at MAX_LOG_ROWS");
        check::equal(bar->value(), bar->minimum(), tag + ": trimming current row at bottom does not yank to bottom");
        check::equal(log->currentRow(), -1, tag + ": trimmed currentIndex cleared");
        check::equal(top_text(), "b" + std::to_string(next_id - 1) + " x1", tag + ": newest still visible at top");

        // 4. Mid-scroll when full + currentRow trimmed: stays anchored on the same burst.
        log->setCurrentCell(log->rowCount() - 1, 0);
        bar->setValue(bar->maximum() / 2);
        QCoreApplication::processEvents();
        const std::string anchored_full = top_text();
        w.append_bursts(make_bursts(3));
        QCoreApplication::processEvents();
        check::equal(top_text(), anchored_full, tag + ": mid-scroll stays anchored across trim");
    }
}

}  // namespace

// The TX audio path is FM's: HF ignores it, so its row is hidden there.
void test_tx_path_fm_only() {
    gui::SettingsDialog d(app::Args{}, {}, {}, false);
    auto* path = d.findChild<QComboBox*>(QStringLiteral("tx_path"));
    check::is_true(path && path->isHidden() == (config::PROFILE != "fm"), "tx_path: shown on FM only");
}

int main(int argc, char** argv) {
    qputenv("QT_QPA_PLATFORM", "offscreen");  // never on the user's display
    qputenv("QT_FORCE_STDERR_LOGGING", "1");   // Windows: a qFatal to stderr, not OutputDebugString
    check::report_crashes_instead_of_prompting();
    check::Watchdog dog(100, "gui");  // under ctest's TIMEOUT 120, so it names the step
    check::current_step = "QApplication";
    QApplication app(argc, argv);
    QTemporaryDir dir;
    test_settings(dir);
    test_config_beside_program(dir);
    test_config_file(dir);
    test_noise_rule_slider();
    test_settings_mnemonics();
    test_announcements();
    test_colors();
    test_decoder_effort();
    test_channel_estimator();
    test_rate_margin();
    test_settings_fit_small_screen();
    test_restart_warning();
    test_tx_path_fm_only();
    test_waterfall_tx();
    test_sounding(dir);
#ifdef DATA2G_HAVE_RIG
    test_ptt_while_running(dir);
#endif
    test_constellation_plot();
    test_burst_log_scroll(dir);
    test_window(dir);
    return check::report("gui");
}
