#include "main_window.hpp"

#include <QAccessible>
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QCoreApplication>
#include <QDateTime>
#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileInfo>
#include <QFontDatabase>
#include <QFormLayout>
#include <QGridLayout>
#include <QHeaderView>
#include <QKeySequence>
#include <QLabel>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScrollBar>
#include <QSettings>
#include <QSpinBox>
#include <QStatusBar>
#include <QTableWidget>
#include <QTextCharFormat>
#include <QTextCursor>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include <algorithm>
#include <functional>
#include <initializer_list>
#include <utility>

#include "app/log_dir.hpp"
#include "arq/modes.hpp"
#include "generated/config.hpp"
#include "arq/session.hpp"
#include "arq/sounding.hpp"
#include "monitor/monitor.hpp"
#ifdef DATA2G_HAVE_RIG
#include "rig/hamlib/hamlib.hpp"  // hamlib_version
#endif
#include "colors.hpp"
#include "settings_dialog.hpp"
#include "constellation.hpp"
#include "waterfall.hpp"

namespace data2g::gui {

namespace {

QString qs(const std::string& s) { return QString::fromStdString(s); }

QString link_text(const app::LinkStatus& l) {
    using arq::SessionState;
    const QString peer = qs(l.peer);
    switch (l.state) {
        case SessionState::LISTEN: return QObject::tr("Listening");
        case SessionState::CONNECTING: return QObject::tr("Connecting to %1").arg(peer);
        case SessionState::CONNECTED:
            return QObject::tr("Connected to %1 (BW%2)").arg(peer, qs(arq::bw_name(std::clamp(l.cap, 0, 2))));
        case SessionState::DISCONNECTING: return QObject::tr("Disconnecting from %1").arg(peer);
        default: return QObject::tr("Not listening");  // idle, closed
    }
}

QString bytes_text(std::int64_t n) {
    return n < 10000 ? QObject::tr("%1 B").arg(n) : QObject::tr("%1 kB").arg(static_cast<double>(n) / 1000.0, 0, 'f', 1);
}

QStringList names(const std::vector<audio::DeviceInfo>& devs) {
    QStringList out;
    for (const auto& d : devs) out << qs(d.name);
    return out;
}

}  // namespace

// Every burst heard, and every one we send (in colors::own), as a packet dump,
// in a terminal-style scrolling view. It stays dark in a light theme, as the
// waterfall does, on purpose: grey on black is 14.7:1, our orange 9.8:1. Data sent
// again (ours or theirs) is a darker grey, 6.2:1, and labelled resent. Made with the main window and fed
// while monitoring is on, shown or not: opened, its scrollback is complete.
class MonitorWindow : public QWidget {
public:
    static constexpr std::size_t MAX_DUMPS = 1000;  // kept to re-render on a format change

    explicit MonitorWindow(QWidget* parent) : QWidget(parent, Qt::Window) {
        setWindowTitle(tr("Data2G monitor"));
        setObjectName(QStringLiteral("monitor"));
        auto* top = new QVBoxLayout(this);
        auto* bar = new QHBoxLayout;
        format_ = new QComboBox;
        format_->setObjectName(QStringLiteral("monitor_format"));
        format_->addItems({tr("Text"), tr("Hex dump")});
        auto* clear = new QPushButton(tr("&Clear"));
        auto* payloads = new QLabel(tr("&Payloads:"));
        payloads->setBuddy(format_);
        follow = new QCheckBox(tr("&Follow other stations' sessions"));
        follow->setObjectName(QStringLiteral("follow"));
        follow->setToolTip(tr("Also look for the bursts that other stations' sessions send without a start signal. Uses much more CPU. Paused during your own session."));
        follow->setVisible(config::PROFILE == "hf");  // FM bursts have no start signal to leave out
        bar->addWidget(payloads);
        bar->addWidget(format_);
        bar->addWidget(follow);
        bar->addStretch();
        bar->addWidget(clear);
        top->addLayout(bar);
        view_ = new QPlainTextEdit;
        view_->setObjectName(QStringLiteral("monitor_text"));
        view_->setReadOnly(true);
        view_->setLineWrapMode(QPlainTextEdit::NoWrap);
        view_->setMaximumBlockCount(50000);
        view_->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
        view_->setStyleSheet(QStringLiteral("QPlainTextEdit { background: black; color: #d8d8d8; }"));
        top->addWidget(view_);
        connect(format_, &QComboBox::currentIndexChanged, this, [this] {
            view_->clear();
            for (const auto& d : dumps_) append(d);
            view_->moveCursor(QTextCursor::End);
        });
        connect(clear, &QPushButton::clicked, this, [this] {
            dumps_.clear();
            view_->clear();
        });
        resize(780, 560);
    }

    QCheckBox* follow;  // MainWindow's to wire: it has the station

    void add(std::vector<monitor::Dump> dumps) {
        for (auto& d : dumps) {
            append(d);
            dumps_.push_back(std::move(d));
            if (dumps_.size() > MAX_DUMPS) dumps_.pop_front();
        }
    }

private:
    // As appendPlainText: a block of its own after the last, the view
    // following the end while it is scrolled there.
    void append(const monitor::Dump& d) {
        QScrollBar* bar = view_->verticalScrollBar();
        const bool at_end = bar->value() == bar->maximum();
        QTextCursor c(view_->document());
        c.movePosition(QTextCursor::End);
        if (!view_->document()->isEmpty()) c.insertBlock();
        const auto fmt = format_->currentIndex() == 1 ? monitor::Format::HEX : monitor::Format::TEXT;
        for (const auto& p : monitor::render_parts(d, fmt)) {
            QTextCharFormat f;
            if (p.resent) f.setForeground(colors::resent());
            else if (d.tx) f.setForeground(colors::own(true));  // on the view's black
            c.insertText(qs(p.text), f);
        }
        if (at_end) bar->setValue(bar->maximum());
    }

    QComboBox* format_;
    QPlainTextEdit* view_;
    std::deque<monitor::Dump> dumps_;
};

// Sends an over-the-air sounding (docs/sounding.md) on the running station. Modeless, so the waterfall and TX lamp
// stay in view; closing it leaves a sounding on the air, and it says so when opened again.
class SoundingDialog : public QDialog {
public:
    using Station = std::function<app::Station&()>;

    SoundingDialog(Station station, QWidget* parent) : QDialog(parent), station_(std::move(station)) {
        setWindowTitle(tr("Sounding"));
        setObjectName(QStringLiteral("sounding"));
        auto* top = new QVBoxLayout(this);
        auto* about = new QLabel(tr("Sends every mode of the chosen bands, with a CW ID before and after, for another station to "
                                    "record and analyze. Choose a clear frequency."));
        about->setWordWrap(true);
        top->addWidget(about);
        auto* form = new QFormLayout;
        bands_ = new QComboBox;
        bands_->setObjectName(QStringLiteral("sounding_bands"));
        bands_->addItem(tr("Narrow (n4, n10, c8r50, c16r25, c8w50)"), QStringLiteral("narrow"));
        bands_->addItem(tr("Wide (w, w48, c32r62)"), QStringLiteral("wide"));
        bands_->addItem(tr("All"), QStringLiteral("all"));
        form->addRow(tr("&Bands"), bands_);
        repeats_ = new QSpinBox;
        repeats_->setObjectName(QStringLiteral("sounding_repeats"));
        repeats_->setRange(1, arq::sounding::MAX_ROUNDS);
        repeats_->setValue(arq::sounding::ROUNDS);
        form->addRow(tr("&Repeats"), repeats_);
        unkey_ = new QCheckBox(tr("&Unkey between bursts"));
        unkey_->setObjectName(QStringLiteral("sounding_unkey"));
        form->addRow(unkey_);
        auto* hint = new QLabel(tr("For a radio that can't stay keyed for the whole sounding."));
        hint->setWordWrap(true);
        form->addRow(hint);
        duration_ = new QLabel;
        duration_->setObjectName(QStringLiteral("sounding_duration"));
        form->addRow(tr("Duration"), duration_);
        top->addLayout(form);
        state_ = new QLabel;
        state_->setObjectName(QStringLiteral("sounding_state"));
        state_->setWordWrap(true);
        top->addWidget(state_);
        auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
        send_ = buttons->addButton(tr("&Send"), QDialogButtonBox::ActionRole);
        send_->setObjectName(QStringLiteral("sounding_send"));
        top->addWidget(buttons);
        connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
        connect(bands_, &QComboBox::currentIndexChanged, this, [this] { refresh(); });
        connect(repeats_, &QSpinBox::valueChanged, this, [this] { refresh(); });
        connect(send_, &QPushButton::clicked, this, [this] {
            if (sending_) station_().cancel_sounding();
            else station_().start_sounding(bands_->currentData().toString().toStdString(), repeats_->value(), unkey_->isChecked());
        });
    }

    void refresh() {
        const auto s = station_().sounding();
        sending_ = s.sending && station_().running();
        send_->setText(sending_ ? tr("Ca&ncel") : tr("&Send"));
        for (QWidget* w : std::initializer_list<QWidget*>{bands_, repeats_, unkey_}) w->setEnabled(!sending_);
        const int n = qRound(station_().sounding_seconds(bands_->currentData().toString().toStdString(), repeats_->value()));
        duration_->setText(tr("%1 min %2 s").arg(n / 60).arg(n % 60));
        state_->setText(sending_              ? tr("Sending: %1 of %2").arg(clock(s.elapsed_s), clock(s.total_s))
                        : s.refused.empty() ? tr("Not sending")
                                            : tr("Not sent: %1.").arg(qs(s.refused)));
    }

private:
    static QString clock(double s) {
        const int n = qRound(s);
        return QStringLiteral("%1:%2").arg(n / 60).arg(n % 60, 2, 10, QLatin1Char('0'));
    }
    Station station_;
    QComboBox* bands_;
    QSpinBox* repeats_;
    QCheckBox* unkey_;
    QLabel *duration_, *state_;
    QPushButton* send_;
    bool sending_ = false;
};

MainWindow::MainWindow(app::Args args, QSettings& store, QWidget* parent)
    : QMainWindow(parent), store_(store), announce_level_(announce_from(store.value(QStringLiteral("gui/announce")).toString())) {
    setWindowTitle(config::PROFILE == "hf" ? tr("Data2G") : tr("Data2G FM"));
    build_menu();
    auto* central = new QWidget;
    auto* top = new QVBoxLayout(central);

    waterfall_ = new Waterfall;
    waterfall_->set_source([this](std::size_t n, std::uint64_t* total, bool* tx) {
        return station_ ? station_->input_tail(n, total, tx) : std::vector<double>{};
    });
    // Audio arrives in 0.1 s engine blocks, so 10 fps is the most rows there are.
    waterfall_->set_fps(store_.value(QStringLiteral("gui/waterfall_fps"), 10).toInt());
    waterfall_->setContextMenuPolicy(Qt::CustomContextMenu);
    // A right-click, or the menu key or Shift+F10 with the waterfall focused.
    connect(waterfall_, &QWidget::customContextMenuRequested, this, [this](const QPoint& at) {
        QMenu menu;
        fill_waterfall_menu(menu);
        menu.exec(waterfall_->mapToGlobal(at));
    });
    constellation_ = new ConstellationPlot;
    constellation_->setObjectName(QStringLiteral("constellation"));
    auto* scope = new QHBoxLayout;
    scope->addWidget(waterfall_, 1);
    scope->addWidget(constellation_);
    top->addLayout(scope, 2);

    auto* grid = new QGridLayout;
    const auto value = [&](const char* name, int row, int col, const QString& label) {
        grid->addWidget(new QLabel(label), row, col);
        auto* v = new QLabel(QStringLiteral("-"));
        v->setObjectName(QLatin1String(name));
        v->setTextInteractionFlags(Qt::TextSelectableByMouse);
        grid->addWidget(v, row, col + 1);
        return v;
    };
    link_ = value("link_state", 0, 0, tr("Link:"));
    mode_ = value("mode", 1, 0, tr("Mode:"));
    rx_ = value("throughput_rx", 0, 2, tr("Received:"));
    tx_ = value("throughput_tx", 1, 2, tr("Sent:"));
    counters_ = value("audio_counters", 2, 0, tr("Audio:"));
    grid->addWidget(counters_, 2, 1, 1, 3);
    dial_ = value("dial", 3, 0, tr("Dial:"));
    dial_label_ = qobject_cast<QLabel*>(grid->itemAtPosition(3, 0)->widget());
    const auto lamp = [&](const char* name, const QString& text) {
        auto* l = new QLabel(text);
        l->setObjectName(QLatin1String(name));
        l->setAlignment(Qt::AlignCenter);
        l->setMinimumWidth(60);
        set_lamp(l, false, QColor());
        return l;
    };
    busy_ = lamp("busy", tr("BUSY"));
    ptt_ = lamp("ptt", tr("TX"));
    auto* lamps = new QHBoxLayout;
    lamps->addWidget(busy_);
    lamps->addWidget(ptt_);
    lamps->addStretch();
    abort_ = new QPushButton(tr("&Abort"));
    abort_->setObjectName(QStringLiteral("abort"));
    abort_->setToolTip(tr("Drop the session at once, without a disconnect handshake; the application is told DISCONNECTED"));
    abort_->setEnabled(false);
    connect(abort_, &QPushButton::clicked, this, [this] { station_->abort_session(); });
    lamps->addWidget(abort_);
    monitoring_ = new QCheckBox(tr("Monitor &packets"));
    monitoring_->setObjectName(QStringLiteral("monitoring"));
    monitoring_->setToolTip(tr("Decode every burst heard and sent, whoever it is for, into the monitor window's log, open or not"));
    monitoring_->setChecked(store_.value(QStringLiteral("gui/monitoring"), false).toBool());
    connect(monitoring_, &QCheckBox::toggled, this, [this](bool on) {
        store_.setValue(QStringLiteral("gui/monitoring"), on);
        monitor_->follow->setEnabled(on);
        station_->set_monitor(on, monitor_->follow->isChecked());
    });
    lamps->addWidget(monitoring_);
    auto* monitor = new QPushButton(tr("&Monitor\xE2\x80\xA6"));  // U+2026, as in build_menu
    monitor->setObjectName(QStringLiteral("open_monitor"));
    connect(monitor, &QPushButton::clicked, this, &MainWindow::open_monitor);
    lamps->addWidget(monitor);
    monitor_ = new MonitorWindow(this);
    monitor_->follow->setChecked(store_.value(QStringLiteral("gui/follow_sessions"), false).toBool());
    monitor_->follow->setEnabled(monitoring_->isChecked());
    connect(monitor_->follow, &QCheckBox::toggled, this, [this](bool on) {
        store_.setValue(QStringLiteral("gui/follow_sessions"), on);
        station_->set_monitor(monitoring_->isChecked(), on);
    });
    sounding_ = new SoundingDialog([this]() -> app::Station& { return *station_; }, this);
    auto* settings = new QPushButton(tr("&Settings\xE2\x80\xA6"));
    connect(settings, &QPushButton::clicked, this, &MainWindow::open_settings);
    lamps->addWidget(settings);
    grid->setColumnStretch(1, 1);
    grid->setColumnStretch(3, 1);
    top->addLayout(grid);
    top->addLayout(lamps);

    log_ = new QTableWidget(0, 5);
    log_->setObjectName(QStringLiteral("burst_log"));
    log_->setHorizontalHeaderLabels({tr("Time"), tr("From"), tr("Mode"), tr("SNR (dB)"), tr("Result")});
    log_->horizontalHeader()->setStretchLastSection(true);
    {
        // Each column as wide as its widest cell (the longest mode name), Result taking what is left.
        const QFontMetrics fm = log_->fontMetrics();
        const int pad = 2 * fm.horizontalAdvance(QLatin1Char('M'));
        int mode_w = 0;
        for (const arq::Mode& m : arq::modes()) mode_w = std::max(mode_w, fm.horizontalAdvance(tr("%1 x%2").arg(qs(std::string(m.name))).arg(99)));
        const auto fit = [&](int col, int text_w) {
            const int header_w = log_->horizontalHeader()->fontMetrics().horizontalAdvance(log_->horizontalHeaderItem(col)->text());
            log_->setColumnWidth(col, std::max(text_w, header_w) + pad);
        };
        fit(0, fm.horizontalAdvance(QStringLiteral("00:00:00")));
        fit(1, fm.horizontalAdvance(QStringLiteral("WA1WWW-15")));
        fit(2, mode_w);
        fit(3, fm.horizontalAdvance(QStringLiteral("-00.0")));
    }
    log_->verticalHeader()->setVisible(false);
    log_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    log_->setSelectionBehavior(QAbstractItemView::SelectRows);
    top->addWidget(log_, 3);

    setCentralWidget(central);
    status_ = new QLabel;
    status_->setObjectName(QStringLiteral("station_state"));
    statusBar()->addWidget(status_, 1);
    resize(720, 560);
    restoreGeometry(store_.value(QStringLiteral("gui/geometry")).toByteArray());
    // Saved soon after each move or resize, not at close: the client that
    // started the modem may end it without closing the window.
    geometry_changed_ = new QTimer(this);
    geometry_changed_->setSingleShot(true);
    geometry_changed_->setInterval(500);
    connect(geometry_changed_, &QTimer::timeout, this, [this] {
        store_.setValue(QStringLiteral("gui/geometry"), saveGeometry());
        store_.sync();
    });

    auto* timer = new QTimer(this);
    connect(timer, &QTimer::timeout, this, &MainWindow::poll);
    timer->start(200);
    restart(args);
}

MainWindow::~MainWindow() = default;

void MainWindow::moveEvent(QMoveEvent* e) {
    QMainWindow::moveEvent(e);
    if (geometry_changed_ && isVisible()) geometry_changed_->start();
}

void MainWindow::resizeEvent(QResizeEvent* e) {
    QMainWindow::resizeEvent(e);
    if (geometry_changed_ && isVisible()) geometry_changed_->start();
}

void MainWindow::fill_waterfall_menu(QMenu& menu) {
    menu.addSection(tr("Waterfall speed"));
    const int now = store_.value(QStringLiteral("gui/waterfall_fps"), 10).toInt();
    for (int fps : {1, 2, 5, 10}) {
        QAction* a = menu.addAction(tr("%n fps", nullptr, fps));
        a->setCheckable(true);
        a->setChecked(fps == now);
        connect(a, &QAction::triggered, this, [this, fps] {
            store_.setValue(QStringLiteral("gui/waterfall_fps"), fps);
            waterfall_->set_fps(fps);
        });
    }
    menu.addSeparator();
    QAction* clear = menu.addAction(tr("Clear CLIP"));  // as clicking it: a way there without a mouse
    clear->setEnabled(waterfall_->clip_latched());
    connect(clear, &QAction::triggered, waterfall_, &Waterfall::clear_clip);
}

void MainWindow::build_menu() {
    // NoRole on all three is load-bearing on macOS (as in SSTVAE): Qt's Cocoa
    // plugin moves anything whose text looks like Settings, Exit or About into
    // the application menu, which would empty File, and macOS hides an empty
    // menu. The shortcuts are the platform's own (Cmd+, and Cmd+Q on macOS,
    // Ctrl+Q elsewhere), so Settings stays reachable whatever the menu bar does.
    // "\xE2\x80\xA6" is the ellipsis (U+2026) as UTF-8 bytes: MSVC builds without
    // /utf-8, so a literal one would only survive by luck of the code page.
    QMenu* file = menuBar()->addMenu(tr("&File"));
    QAction* settings = file->addAction(tr("&Settings\xE2\x80\xA6"));
    settings->setMenuRole(QAction::NoRole);
    settings->setShortcut(QKeySequence::Preferences);
    connect(settings, &QAction::triggered, this, &MainWindow::open_settings);
    if constexpr (config::PROFILE == "hf") {
        QAction* sounding = file->addAction(tr("S&ounding\xE2\x80\xA6"));
        sounding->setMenuRole(QAction::NoRole);
        connect(sounding, &QAction::triggered, this, &MainWindow::open_sounding);
    }
    file->addSeparator();
#ifdef Q_OS_WIN
    QAction* exit = file->addAction(tr("E&xit"));  // each platform's own word
#else
    QAction* exit = file->addAction(tr("&Quit"));
#endif
    exit->setMenuRole(QAction::NoRole);
    exit->setShortcut(QKeySequence::Quit);
    connect(exit, &QAction::triggered, this, &MainWindow::close);

    QMenu* help = menuBar()->addMenu(tr("&Help"));
    QAction* logs = help->addAction(tr("Open &log folder"));
    logs->setObjectName(QStringLiteral("open_log_folder"));
    logs->setMenuRole(QAction::NoRole);
    connect(logs, &QAction::triggered, this, &MainWindow::open_log_folder);
    connect(help, &QMenu::aboutToShow, logs, [this, logs] { logs->setEnabled(station_->args().log_max_kb != 0); });
    QAction* about = help->addAction(tr("&About Data2G"));
    about->setMenuRole(QAction::NoRole);
    connect(about, &QAction::triggered, this, &MainWindow::show_about);
}

void MainWindow::open_log_folder() {
    const QString dir = app::log_dir(station_->args());
    if (dir.isEmpty()) return;  // not saving the log to files
    if (!QFileInfo(dir).isDir() || !QDesktopServices::openUrl(QUrl::fromLocalFile(dir)))
        QMessageBox::warning(this, tr("Open log folder"), tr("Can't open the log folder:\n%1").arg(QDir::toNativeSeparators(dir)));
}

void MainWindow::show_about() {
    // Our version first: the number a bug report needs. Hamlib's too, as
    // "which Hamlib" is the first question a rig problem raises.
    QString text = tr("<b>Data2G %1</b><br>"
                      "by Andrew Rodland, KC2G<br>"
                      "An HF data modem.<br><br>"
                      "<a href=\"https://github.com/arodland/Data2G\">GitHub</a>"
                      " &middot; "
                      "<a href=\"https://discord.gg/JJgNszRMce\">Discord</a>"
                      "<br><br>")
                       .arg(QCoreApplication::applicationVersion());
#ifdef DATA2G_HAVE_RIG
    text += tr("Hamlib %1<br>").arg(qs(rig::hamlib_version()));
#endif
    text += tr("Qt %1").arg(QString::fromLatin1(qVersion()));
    QMessageBox::about(this, tr("About Data2G"), text);
}

void MainWindow::restart(const app::Args& args) {
    station_.reset();  // stops it: PTT down, ports closed
    samples_.clear();
    error_.clear();
    station_ = std::make_unique<app::Station>(args);
    if (const auto bad = app::check(args)) {
        error_ = qs(*bad);
    } else {
        try {
            station_->start();
        } catch (const std::exception& e) {
            error_ = qs(e.what());
            app::log_line(app::ERROR, std::string("station: ") + e.what());
        }
    }
    poll();
}

void MainWindow::set_lamp(QLabel* lamp, bool lit, const QColor& color) {
    lamp->setProperty("lit", lit);
    // Its state in its name, so a screen reader can look a lamp up whenever,
    // announcements of it on or off. Set only on a change: each set is an event.
    const QString name = lit ? tr("%1: on").arg(lamp->text()) : tr("%1: off").arg(lamp->text());
    if (lamp->accessibleName() != name) lamp->setAccessibleName(name);
    lamp->setStyleSheet(lit ? QStringLiteral("QLabel { background: %1; color: black; border-radius: 3px; padding: 2px; }").arg(color.name())
                            : QStringLiteral("QLabel { color: %1; border: 1px solid %1; border-radius: 3px; padding: 2px; }").arg(colors::lamp_off().name()));
}

void MainWindow::announce(const QString& text) {
    last_announcement_ = text;
#if QT_CONFIG(accessibility) && QT_VERSION >= QT_VERSION_CHECK(6, 8, 0)
    QAccessibleAnnouncementEvent event(this, text);
    event.setPoliteness(QAccessible::AnnouncementPoliteness::Polite);
    QAccessible::updateAccessibility(&event);
#endif
}

QString MainWindow::news(const Said& was, const Said& now, Announce level, const QString& error) {
    if (!was.polled || level == Announce::OFF) return {};  // the first poll only sets the baseline
    QStringList n;
    if (was.running && !now.running) n << tr("The modem stopped: %1").arg(error);
    if (now.link != was.link) n << now.link;
    if (level == Announce::ALL) {
        if (now.busy != was.busy) n << (now.busy ? tr("BUSY on") : tr("BUSY off"));
        if (now.tx != was.tx) n << (now.tx ? tr("TX on") : tr("TX off"));
    }
    return n.join(QStringLiteral(". "));
}

void MainWindow::set_announce(Announce a) {
    announce_level_ = a;
    store_.setValue(QStringLiteral("gui/announce"), announce_name(a));
}

void MainWindow::poll() {
    auto& s = *station_;
    if (s.failed() && s.running()) {
        s.stop();
        error_ = tr("the engine stopped (see the log)");
    }
    const app::Args& a = s.args();
    const QString call = qs(a.mycall.value_or("NOCALL"));
    if (!s.running()) {
        status_->setText(tr("%1: stopped: %2").arg(call, error_));
    } else {
        QStringList on;
        on << tr("VARA %1:%2").arg(qs(a.listen)).arg(a.command_port);
        on << tr("KISS %1:%2").arg(qs(a.listen)).arg(a.kiss_port);
        on << qs(app::audio_text(a));
        const std::string trouble = s.audio_trouble();
        status_->setText(trouble.empty() ? tr("%1 on %2").arg(call, on.join(QStringLiteral(", "))) : tr("%1: %2").arg(call, qs(trouble)));
    }

    const app::LinkStatus l = s.link();
    abort_->setEnabled(s.running() && (l.state == arq::SessionState::CONNECTING || l.state == arq::SessionState::CONNECTED ||
                                       l.state == arq::SessionState::DISCONNECTING));
    link_->setText(link_text(l));
    if (l.mode.empty()) {
        mode_->setText(QStringLiteral("-"));
    } else if (const auto* m = arq::mode(l.mode)) {
        mode_->setText(tr("%1, %2 Hz").arg(qs(l.mode)).arg(arq::width_hz(*m), 0, 'f', 0));
    } else {
        mode_->setText(qs(l.mode));
    }
    const bool polled = s.running() && ((a.rig_poll_interval > 0 && a.rig_model != rig::MODEL_NONE) || a.tci);  // TCI reports the dial unasked
    dial_label_->setVisible(polled);
    dial_->setVisible(polled);
    if (polled) {
        const auto hz = s.rig_frequency();
        dial_->setText(hz ? tr("%1 MHz").arg(*hz / 1e6, 0, 'f', 4) : QStringLiteral("-"));
    }
    set_lamp(busy_, s.busy(), colors::busy());
    set_lamp(ptt_, s.ptt(), colors::tx());

    // throughput: bytes this connection, and their rate over the stats interval
    const auto now = std::chrono::steady_clock::now();
    if (!samples_.empty() && (l.rx_bytes < samples_.back().rx || l.tx_bytes < samples_.back().tx)) samples_.clear();  // a new connection
    samples_.push_back({now, l.rx_bytes, l.tx_bytes});
    const double window = a.stats_interval > 0 ? a.stats_interval : 60.0;
    while (samples_.size() > 2 && std::chrono::duration<double>(now - samples_[1].t).count() >= window) samples_.pop_front();
    const double dt = std::chrono::duration<double>(now - samples_.front().t).count();
    const auto bps = [&](std::int64_t d) { return dt > 0 ? 8.0 * static_cast<double>(d) / dt : 0.0; };
    rx_->setText(tr("%1, %2 bps").arg(bytes_text(l.rx_bytes)).arg(bps(l.rx_bytes - samples_.front().rx), 0, 'f', 0));
    tx_->setText(tr("%1, %2 bps").arg(bytes_text(l.tx_bytes)).arg(bps(l.tx_bytes - samples_.front().tx), 0, 'f', 0));

    const app::AudioCounters c = s.counters();
    counters_->setText(tr("overflows %1, dropped %2, backlog %3 s (late %4), underruns %5, decode dropped %6")
                           .arg(c.overflows)
                           .arg(c.dropped)
                           .arg(c.backlog_s, 0, 'f', 1)
                           .arg(c.late)
                           .arg(c.underruns)
                           .arg(c.decode_dropped));
    counters_->setStyleSheet(c.overflows || c.dropped || c.late || c.underruns || c.decode_dropped
                                 ? QStringLiteral("color: %1").arg(colors::error(colors::dark_background(palette())).name())
                                 : QString());

    // Screen readers hear what changed since the last poll, as the operator chose.
    const Said now_said{true, s.running(), s.busy(), s.ptt(), link_->text()};
    if (const QString n = news(said_, now_said, announce_level_, error_); !n.isEmpty()) announce(n);
    said_ = now_said;

    if (auto c = s.take_constellation()) constellation_->set(std::move(*c));
    append_bursts(s.take_bursts());

    if (sounding_->isVisible()) sounding_->refresh();
    s.set_monitor(monitoring_->isChecked(), monitor_->follow->isChecked());  // a restarted station's too
    monitor_->add(s.take_dumps());
}

void MainWindow::append_bursts(const std::vector<app::BurstLogEntry>& bursts) {
    if (bursts.empty()) return;
    QScrollBar* bar = log_->verticalScrollBar();
    const int old_value = bar->value();
    const bool at_top = old_value == bar->minimum();
    int added_px = 0;
    for (const auto& b : bursts) {
        log_->insertRow(0);  // newest first
        const auto when = QDateTime::fromMSecsSinceEpoch(
            std::chrono::duration_cast<std::chrono::milliseconds>(b.when.time_since_epoch()).count());
        const QStringList cells = {when.toString(QStringLiteral("HH:mm:ss")), b.from.empty() ? QStringLiteral("-") : qs(b.from), tr("%1 x%2").arg(qs(b.mode)).arg(b.n_cw),
                                   b.snr_db ? QString::number(*b.snr_db, 'f', 1) : QStringLiteral("-"),
                                   b.lost             ? tr("Lost")
                                   : b.another        ? tr("Another session")  // named by the monitor
                                   : b.decoded == 0   ? tr("Undecoded")  // none of it ours, or none of it decoded
                                   : b.failed         ? tr("Incomplete data (%1/%2)").arg(b.n_cw - b.failed).arg(b.n_cw)
                                                      : tr("OK")};
        for (int i = 0; i < cells.size(); ++i) log_->setItem(0, i, new QTableWidgetItem(cells[i]));
        added_px += log_->rowHeight(0);
    }
    // Dropping the current row makes QItemSelectionModel move currentIndex to the
    // last surviving row, which triggers QAbstractItemView's autoScroll and snaps
    // the view to the oldest rows at the bottom (#294). Clear it before trimming.
    if (log_->currentRow() >= MAX_LOG_ROWS) log_->setCurrentIndex(QModelIndex());
    while (log_->rowCount() > MAX_LOG_ROWS) log_->removeRow(log_->rowCount() - 1);
    if (!at_top) {
        // Keep the rows the user scrolled to stationary in the viewport; doItemsLayout()
        // updates bar->maximum() synchronously when the table grew.
        log_->doItemsLayout();
        const int delta = log_->verticalScrollMode() == QAbstractItemView::ScrollPerPixel
                              ? added_px
                              : static_cast<int>(bursts.size());
        bar->setValue(std::min(old_value + delta, bar->maximum()));
    }
}

void MainWindow::open_sounding() {
    sounding_->refresh();
    sounding_->show();
    sounding_->raise();
    sounding_->activateWindow();
}

void MainWindow::open_monitor() {
    monitoring_->setChecked(true);  // the window is for watching
    monitor_->show();
    monitor_->raise();
    monitor_->activateWindow();
    poll();
}

void MainWindow::open_settings() {
    QStringList inputs, outputs;
    try {
        const auto devices = app::audio_devices();
        inputs = names(devices.inputs);
        outputs = names(devices.outputs);
    } catch (const std::exception& e) {  // the sound server gone: the dialog still opens, the saved devices "(not found)"
        app::log_line(app::ERROR, e.what());
    }
    SettingsDialog d(station_->args(), inputs, outputs, station_->running(), this);
    d.set_station(station_.get());
    d.set_announce(announce_level_);
    if (d.exec() != QDialog::Accepted) return;
    set_announce(d.announce());
    app::Args a = station_->args();
    d.apply_to(a);
    save_settings(store_, a);
    apply_settings(a);
}

void MainWindow::apply_settings(const app::Args& a) {
    app::update_log(station_->args(), a);
    if (station_->update(a)) {  // live: sessions and clients kept
        poll();
        return;
    }
    restart(a);
}

}  // namespace data2g::gui
