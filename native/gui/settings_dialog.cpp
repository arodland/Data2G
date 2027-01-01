#include "settings_dialog.hpp"

#include <QCheckBox>
#include <QAbstractItemView>
#include <QComboBox>
#include <QCompleter>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QEvent>
#include <QFileDialog>
#include <QFocusEvent>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPushButton>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QSettings>
#include <QSlider>
#include <QSpinBox>
#include <QStandardItemModel>
#include <QStyle>
#include <QTabWidget>
#include <QThread>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <future>
#include <initializer_list>
#include <memory>
#include <utility>

#include "app/log_dir.hpp"
#include "app/station.hpp"
#include "app/web_password.hpp"
#include "colors.hpp"
#include "rig/cm108.hpp"
#include "rig/controller.hpp"

#ifdef DATA2G_HAVE_RIG
#include "rig/hamlib/hamlib.hpp"
#endif

namespace data2g::gui {

namespace {

constexpr int MAX_LOG_KB = 1024 * 1024;  // the size limit box's top, 1 GB

std::optional<std::string> opt(const QString& s) {
    return s.trimmed().isEmpty() ? std::nullopt : std::optional(s.trimmed().toStdString());
}
QString qs(const std::optional<std::string>& s) { return QString::fromStdString(s.value_or("")); }
QString qs(const std::string& s) { return QString::fromStdString(s); }

// "(system default)" first; a saved device that isn't there now is kept, marked.
void fill_devices(QComboBox* c, const QStringList& names, const std::optional<std::string>& current) {
    c->addItem(QObject::tr("(system default)"), QString());
    for (const auto& n : names) c->addItem(n, n);
    if (!current) return;
    const QString cur = qs(current);
    int i = c->findData(cur);
    if (i < 0) {
        c->addItem(QObject::tr("%1 (not found)").arg(cur), cur);
        i = c->count() - 1;
    }
    c->setCurrentIndex(i);
}

QSpinBox* spin(int lo, int hi, int v, const QString& suffix = {}) {
    auto* s = new QSpinBox;
    s->setRange(lo, hi);
    s->setValue(v);
    s->setSuffix(suffix);
    return s;
}

// One of app::rig_choices(field), shown as `labels` (same order; a value
// without one shows as itself). A saved value that isn't a choice is kept,
// so check() reports it rather than the dialog quietly changing it.
QComboBox* choice(const char* field, const std::string& current, const QStringList& labels) {
    auto* c = new QComboBox;
    const auto& values = app::rig_choices(field);
    for (std::size_t i = 0; i < values.size(); ++i) c->addItem(labels.value(static_cast<int>(i), qs(values[i])), qs(values[i]));
    if (c->findData(qs(current)) < 0) c->addItem(qs(current), qs(current));
    c->setCurrentIndex(c->findData(qs(current)));
    return c;
}
std::string chosen(const QComboBox* c) { return c->currentData().toString().toStdString(); }

// A visible line of help under a setting whose label can't explain it
// (docs/ui-guidelines.md section 3: a tooltip explains, but touch, keyboard
// and screen-reader users may never see it). The normal text colour, since
// dimmed text fails contrast. Under a checkbox it lines up with the box's text.
QLabel* hint(const char* name, const QString& text, bool under_checkbox = false) {
    auto* l = new QLabel(text);
    l->setObjectName(QLatin1String(name));
    l->setWordWrap(true);
    if (under_checkbox) {
        const QStyle* st = l->style();
        l->setIndent(st->pixelMetric(QStyle::PM_IndicatorWidth) + st->pixelMetric(QStyle::PM_CheckBoxLabelSpacing));
    }
    return l;
}

QWidget* row(std::initializer_list<QWidget*> ws) {
    auto* w = new QWidget;
    auto* l = new QHBoxLayout(w);
    l->setContentsMargins(0, 0, 0, 0);
    for (auto* x : ws) l->addWidget(x);
    l->addStretch();
    return w;
}

// A tab page that scrolls, so the dialog fits a short screen (768 pixels, #170).
// QScrollArea's own hint is capped well short of the page; this one asks for all of it.
// It scrolls only vertically: rows come and go, so it keeps its minimum width at
// the page's, and the dialog's layout widens the window to suit.
class Scroll : public QScrollArea {
public:
    explicit Scroll(QWidget* page) {
        setWidget(page);
        setWidgetResizable(true);
        setFrameShape(QFrame::NoFrame);
    }
    QSize sizeHint() const override { return widget()->sizeHint() + QSize(verticalScrollBar()->sizeHint().width(), 0); }

protected:
    bool eventFilter(QObject* o, QEvent* e) override {  // QScrollArea filters its widget's events already
        const bool out = QScrollArea::eventFilter(o, e);
        if (o == widget() && (e->type() == QEvent::LayoutRequest || e->type() == QEvent::Show || e->type() == QEvent::StyleChange))
            setMinimumWidth(widget()->minimumSizeHint().width() + verticalScrollBar()->sizeHint().width());
        return out;
    }
};

// A list of names from elsewhere (devices, radios): it takes the width there
// is and cuts a long one short, where by default the longest would set the window's.
void elide(QComboBox* c) {
    constexpr int MIN_CHARS = 24;
    c->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    c->setMinimumContentsLength(MIN_CHARS);
    c->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
}

void set_row_visible(QFormLayout* form, QWidget* field, bool visible) {
    field->setVisible(visible);
    if (QWidget* label = form->labelForField(field)) label->setVisible(visible);
}

}  // namespace

// The noise rule's slider, in hundredths.
constexpr int NOISE_RULE_MAX = 150, NOISE_RULE_DEFAULT = 100, NOISE_RULE_DETENT = 5;
constexpr int EFFORT_MIN = 15, EFFORT_MAX = 40, EFFORT_DEFAULT = 25;  // decoder effort's slider, in iterations

SettingsDialog::SettingsDialog(const app::Args& a, const QStringList& inputs, const QStringList& outputs, bool running, QWidget* parent)
    : QDialog(parent), base_(a) {
    setWindowTitle(tr("Data2G settings"));
    auto* outer = new QVBoxLayout(this);
    auto* tabs = new QTabWidget;
    outer->addWidget(tabs);
    // Four tabs, from the air inward (docs/ui-guidelines.md section 5): Station
    // (who is on the air), Radio (the hardware), Modem (what trades speed, reach
    // and CPU: the session's modes and decoding), Computer (this computer and its
    // programs: the main window, ports, recording). The Radio tab is the tallest.
    auto* general = new QWidget;
    auto* top = new QVBoxLayout(general);
    auto* modem = new QWidget;
    auto* modem_top = new QVBoxLayout(modem);
    auto* machine = new QWidget;
    auto* machine_top = new QVBoxLayout(machine);
    tabs->addTab(new Scroll(general), tr("&Station"));
    tabs->addTab(new Scroll(rig_tab(a, inputs, outputs)), tr("&Radio"));
    tabs->addTab(new Scroll(modem), tr("&Modem"));
    tabs->addTab(new Scroll(machine), tr("Comp&uter"));
    const auto group = [](QVBoxLayout* page, const QString& title) {
        auto* g = new QGroupBox(title);
        auto* f = new QFormLayout(g);
        page->addWidget(g);
        return f;
    };

    auto* station = group(top, tr("Station"));
    auto* link = group(modem_top, tr("Session"));
    auto* decoding = group(modem_top, tr("Decoding"));
    auto* main_window = group(machine_top, tr("Main window"));
    mycall_ = new QLineEdit(qs(a.mycall));
    mycall_->setPlaceholderText(QStringLiteral("NOCALL"));
    station->addRow(tr("Callsign"), mycall_);
    worker_ = new QCheckBox(tr("Decode on a &worker thread"));
    worker_->setChecked(a.decode_worker);
    worker_->setToolTip(tr("Keeps preamble search and BUSY running during a burst's decode"));
    decoding->addRow(worker_);
    live_ = new QCheckBox(tr("&Live constellation"));
    live_->setObjectName(QStringLiteral("live_constellation"));
    live_->setChecked(a.live_constellation);
    live_->setToolTip(tr("Fills the constellation plot in as a burst arrives, not only once it is decoded. "
                         "Costs a little CPU on the receive thread"));
    busy_sense_ = new QCheckBox(tr("Mid-burst &BUSY"));
    busy_sense_->setObjectName(QStringLiteral("busy_sense"));
    busy_sense_->setChecked(a.busy_sense);
    busy_sense_->setToolTip(tr("Detect ongoing Data2G transmissions whose start was missed: light BUSY and hold KISS broadcasts. "
                               "Turn off if interference keeps BUSY stuck on."));
    station->addRow(busy_sense_);
    // Decoder effort, the LDPC iteration cap: 15-40 in steps of 5 (the slider counts steps).
    effort_ = new QSlider(Qt::Horizontal);
    effort_->setObjectName(QStringLiteral("decoder_effort"));
    effort_->setRange(EFFORT_MIN / 5, EFFORT_MAX / 5);
    effort_->setPageStep(1);
    effort_->setTickPosition(QSlider::TicksBelow);
    effort_->setTickInterval(1);
    effort_->setValue(std::clamp(static_cast<int>(std::lround(a.decoder_effort / 5.0)), EFFORT_MIN / 5, EFFORT_MAX / 5));
    effort_->setToolTip(tr("The LDPC decoder's iteration cap. More decodes a little further into a fade and "
                           "spends longer on a burst that fails; lower it on a slow machine."));
    auto* effort_label = new QLabel;
    effort_label->setObjectName(QStringLiteral("decoder_effort_value"));
    effort_label->setMinimumWidth(effort_label->fontMetrics().horizontalAdvance(tr("25 (default)")));
    const auto show_effort = [effort_label](int v) {
        effort_label->setText(5 * v == EFFORT_DEFAULT ? tr("%1 (default)").arg(5 * v) : QString::number(5 * v));
    };
    show_effort(effort_->value());
    connect(effort_, &QSlider::valueChanged, effort_label, show_effort);
    auto* effort_row = new QHBoxLayout;
    effort_row->addWidget(effort_, 1);
    effort_row->addWidget(effort_label);
    decoding->addRow(tr("Decoder effort"), effort_row);
    decoding->addRow(QString(), hint("decoder_effort_hint", tr("How hard the decoder works on each burst. Lower it on a slow computer.")));
    estimator_ = new QComboBox;
    estimator_->setObjectName(QStringLiteral("channel_estimator"));
    estimator_->addItem(tr("Off"), QStringLiteral("off"));
    estimator_->addItem(tr("Lite (default; Raspberry Pi 4 or better)"), QStringLiteral("lite"));
    estimator_->addItem(tr("Full (desktop computers)"), QStringLiteral("full"));
    estimator_->setCurrentIndex(std::max(0, estimator_->findData(qs(a.channel_estimator))));
    estimator_->setToolTip(tr("A small neural network corrects the receiver's estimate of the path, burst by burst, so more of"
                              " a burst decodes in fast fading, such as polar and near-vertical paths. On a Raspberry Pi 4, "
                              "Lite adds about 0.25 s to a long burst's decode; Full takes seconds, too long to reply in time."
                              " HF only."));
    decoding->addRow(tr("Channel estimator"), estimator_);
    decoding->addRow(QString(), hint("channel_estimator_hint", tr("Helps when HF signals fade fast.")));
    rate_margin_ = new QComboBox;
    rate_margin_->setObjectName(QStringLiteral("rate_margin"));
    rate_margin_->addItem(tr("Off"), 0);
    rate_margin_->addItem(tr("Normal (default)"), 1);
    rate_margin_->addItem(tr("More"), 2);
    rate_margin_->setCurrentIndex(std::max(0, rate_margin_->findData(a.rate_margin)));
    rate_margin_->setToolTip(tr("Leaves more headroom when recommending fast modes (16QAM and above, and single-carrier), "
                                "so fewer bursts need expensive fallback decoding. Takes effect immediately."));
    decoding->addRow(tr("Rate margin"), rate_margin_);
    decoding->addRow(QString(), hint("rate_margin_hint", tr("Leaves more headroom on fast modes so bursts decode with less CPU. Set to More on a slow computer.")));
    decoding->addRow(live_);
    cw_id_ = new QComboBox;
    cw_id_->setObjectName(QStringLiteral("cw_id"));
    cw_id_->addItem(tr("Off (ID frames only)"), QStringLiteral("off"));
    cw_id_->addItem(tr("With the ID frames"), QStringLiteral("add"));
    cw_id_->addItem(tr("In place of the ID frames"), QStringLiteral("only"));
    cw_id_->setCurrentIndex(std::max(0, cw_id_->findData(qs(a.cw_id))));
    cw_id_->setToolTip(tr("A CW (Morse) ID on 1500 Hz: ahead of the station's turn every 10 minutes in a "
                          "session and once after it, and after KISS or CQ transmissions. Peers need "
                          "session version 5 to wait it out."));
    cw_wpm_ = spin(15, 40, static_cast<int>(std::lround(a.cw_wpm)));
    cw_wpm_->setObjectName(QStringLiteral("cw_wpm"));
    cw_wpm_->setSuffix(tr(" wpm"));
    auto* cw_row = new QHBoxLayout;
    cw_row->addWidget(cw_id_, 1);
    cw_row->addWidget(cw_wpm_);
    station->addRow(tr("CW ID"), cw_row);
    tx_path_ = new QComboBox;
    tx_path_->setObjectName(QStringLiteral("tx_path"));
    tx_path_->addItem(tr("Mic input"), QStringLiteral("mic"));
    tx_path_->addItem(tr("Flat (9600 port)"), QStringLiteral("flat"));
    tx_path_->setCurrentIndex(std::max(0, tx_path_->findData(qs(a.tx_path))));
    tx_path_->setToolTip(tr("The radio's TX audio path, on the FM profile. Mic: the mic input (pre-emphasis and the radio's limiter); the top modes go out quieter. Flat: a 9600 data port; a fixed tilt and no clipping. Mic is safe on either; flat on a mic input overdrives the limiter."));
    station->addRow(tr("TX audio path"), tx_path_);
    auto* tx_path_hint = hint("tx_path_hint", tr("Flat for a 9600 or data port, Mic for a microphone input."));
    station->addRow(QString(), tx_path_hint);
    for (QWidget* w : {static_cast<QWidget*>(tx_path_), static_cast<QWidget*>(tx_path_hint)}) set_row_visible(station, w, config::PROFILE == "fm");  // HF ignores it
    announce_ = new QComboBox;  // Announce, in order; the GUI's own, so last in the group
    announce_->setObjectName(QStringLiteral("announce"));
    announce_->addItems({tr("Off"), tr("Session and errors"), tr("Session, errors, BUSY and TX")});
    announce_->setCurrentIndex(static_cast<int>(Announce::SESSION));
    main_window->addRow(tr("Screen reader announcements"), announce_);
    main_window->addRow(QString(), hint("announce_hint", tr("What a screen reader is told as it happens. BUSY and TX change every turn.")));

    // The noise rule's weight, 0.00-1.50 in 0.01 steps: a detent at the
    // default (1.00) while dragging; 0 is off.
    noise_rule_ = new QSlider(Qt::Horizontal);
    noise_rule_->setObjectName(QStringLiteral("noise_rule"));
    noise_rule_->setRange(0, NOISE_RULE_MAX);
    noise_rule_->setSingleStep(1);
    noise_rule_->setPageStep(10);
    noise_rule_->setTickPosition(QSlider::TicksBelow);
    noise_rule_->setTickInterval(50);
    noise_rule_->setValue(static_cast<int>(std::lround(std::min(a.noise_rule, NOISE_RULE_MAX / 100.0) * 100)));
    noise_rule_->setToolTip(tr("A mode whose band is noisier in the receiver's noise profile than the band last "
                               "measured is predicted at a lower SNR. The weight is how much its often-loud "
                               "moments count. 0: off; 1.00: the default."));
    auto* noise_label = new QLabel;
    noise_label->setObjectName(QStringLiteral("noise_rule_value"));
    noise_label->setMinimumWidth(noise_label->fontMetrics().horizontalAdvance(tr("1.00 (default)")));
    const auto show_noise = [noise_label](int v) {
        noise_label->setText(v == 0 ? tr("off") : v == NOISE_RULE_DEFAULT ? tr("1.00 (default)")
                                                                          : QString::number(v / 100.0, 'f', 2));
    };
    show_noise(noise_rule_->value());
    connect(noise_rule_, &QSlider::valueChanged, noise_label, show_noise);
    connect(noise_rule_, &QSlider::sliderMoved, noise_rule_, [this](int v) {
        if (v != NOISE_RULE_DEFAULT && std::abs(v - NOISE_RULE_DEFAULT) <= NOISE_RULE_DETENT)
            noise_rule_->setValue(NOISE_RULE_DEFAULT);  // the detent: dragging only, so the arrow keys still step through
    });
    nods_ = new QCheckBox(tr("&Nods"));
    nods_->setObjectName(QStringLiteral("nods"));
    nods_->setChecked(a.nods);
    nods_->setToolTip(tr("Short replies used in the slowest modes. Turn off if they keep going unheard. "
                         "Unsteady audio timing at either station can cause that. Takes effect at the next "
                         "session."));
    drop_fronts_ = new QCheckBox(tr("Drop &fronts in sessions"));
    drop_fronts_->setObjectName(QStringLiteral("drop_fronts"));
    drop_fronts_->setChecked(a.drop_fronts);
    drop_fronts_->setToolTip(tr("Lets the station you are connected to send most of its bursts without the short tone sequence (front) ahead of them, saving 0.32 s a burst. This station then searches every band during the session, which costs more CPU. HF only. Takes effect at the next session."));
    single_carrier_ = new QCheckBox(tr("Sin&gle-carrier modes"));
    single_carrier_->setObjectName(QStringLiteral("single_carrier"));
    single_carrier_->setChecked(a.single_carrier);
    single_carrier_->setToolTip(tr("Faster modes on most paths, used when both stations have them on. They take more work to receive. HF only. Takes effect at the next session."));
    tx_const_env_ = new QCheckBox(tr("Constant-&envelope TX only (QDX / QMX DIGI)"));
    tx_const_env_->setObjectName(QStringLiteral("tx_const_env"));
    tx_const_env_->setChecked(a.tx_const_env);
    tx_const_env_->setToolTip(tr("Transmit constant-envelope (FSK/CPM) modes only, for Class-E/direct-synthesis radios such as the QDX or QMX in DIGI mode. Still receives OFDM from the other station and asks it to recommend only constant-envelope modes. HF only. Takes effect at the next session."));
    auto* noise_row = new QHBoxLayout;
    noise_row->addWidget(noise_rule_, 1);
    noise_row->addWidget(noise_label);
    link->addRow(tr("Noise rule"), noise_row);
    link->addRow(QString(), hint("noise_rule_hint", tr("How far the mode choice keeps away from parts of the band where you hear interference. 0 turns it off.")));
    link->addRow(nods_);
    link->addRow(hint("nods_hint", tr("Very short replies on the slowest modes. Turn off if they keep going unheard."), true));
    link->addRow(drop_fronts_);
    link->addRow(hint("drop_fronts_hint", tr("The other station's bursts get shorter, and this computer works harder. Turn off on a slow computer."), true));
    link->addRow(single_carrier_);
    link->addRow(hint("single_carrier_hint", tr("Faster on most paths, if the other station has them on too. Turn off on a slow computer."), true));
    link->addRow(tx_const_env_);

    auto* net = group(machine_top, tr("Ports"));
    listen_ = new QLineEdit(qs(a.listen));
    listen_->setToolTip(tr("The address the VARA and KISS ports listen on: 127.0.0.1 for this machine only, "
                           "0.0.0.0 for any"));
    net->addRow(tr("Listen address"), listen_);
    cmd_port_ = spin(1, 65534, a.command_port);
    auto* data_port = new QLabel;
    const auto show_data = [data_port](int p) { data_port->setText(tr("data on %1").arg(p + 1)); };
    show_data(a.command_port);
    connect(cmd_port_, &QSpinBox::valueChanged, data_port, show_data);
    auto* port_row = new QHBoxLayout;
    port_row->addWidget(cmd_port_);
    port_row->addWidget(data_port);
    net->addRow(tr("VARA command port"), port_row);
    kiss_port_ = spin(1, 65535, a.kiss_port);
    kiss_port_->setObjectName(QStringLiteral("kiss_port"));
    net->addRow(tr("KISS port"), kiss_port_);

    auto* rec = group(machine_top, tr("Recording"));
    record_ = new QCheckBox(tr("Re&cord every burst heard and sent"));
    record_->setObjectName(QStringLiteral("record"));
    record_->setChecked(a.record);
    record_->setToolTip(tr("For replaying a session offline; each run in a timestamped folder of its own"));
    rec->addRow(record_);
    record_dir_ = new QLineEdit(qs(a.record_dir));
    record_dir_->setObjectName(QStringLiteral("record_dir"));
    auto* browse = new QPushButton(tr("&Browse\xE2\x80\xA6"));  // U+2026 as UTF-8 bytes: MSVC builds without /utf-8
    connect(browse, &QPushButton::clicked, this, [this] {
        const QString d = QFileDialog::getExistingDirectory(this, tr("Recording folder"), record_dir_->text());
        if (!d.isEmpty()) record_dir_->setText(d);
    });
    auto* dir_row = new QHBoxLayout;
    dir_row->addWidget(record_dir_, 1);
    dir_row->addWidget(browse);
    rec->addRow(tr("Folder"), dir_row);
    const auto sync_record = [this, browse](bool on) {
        record_dir_->setEnabled(on);
        browse->setEnabled(on);
    };
    sync_record(a.record);
    connect(record_, &QCheckBox::toggled, this, sync_record);

    auto* logs = group(machine_top, tr("Log"));
    log_files_ = new QCheckBox(tr("Save the lo&g to files"));
    log_files_->setObjectName(QStringLiteral("log_files"));
    log_files_->setChecked(a.log_max_kb != 0);
    log_files_->setToolTip(tr("The program's messages, for a problem report. A new file starts each day"));
    log_max_ = spin(app::MIN_LOG_MAX_KB, MAX_LOG_KB, a.log_max_kb != 0 ? a.log_max_kb : app::DEFAULT_LOG_MAX_KB, tr(" KB"));
    log_max_->setObjectName(QStringLiteral("log_max_kb"));
    log_max_->setToolTip(tr("The oldest log files are deleted to stay under this"));
    log_max_->setAccessibleName(tr("Log size limit"));
    auto* log_files_row = new QHBoxLayout;  // one row: this tab may not outgrow the Radio tab
    log_files_row->addWidget(log_files_);
    log_files_row->addStretch();
    log_files_row->addWidget(new QLabel(tr("Size limit")));
    log_files_row->addWidget(log_max_);
    logs->addRow(log_files_row);
    log_dir_ = new QLineEdit(qs(a.log_dir));
    log_dir_->setObjectName(QStringLiteral("log_dir"));
    log_dir_->setPlaceholderText(QDir::toNativeSeparators(app::default_log_dir()));
    auto* browse_log = new QPushButton(tr("Br&owse\xE2\x80\xA6"));
    connect(browse_log, &QPushButton::clicked, this, [this] {
        const QString from = log_dir_->text().isEmpty() ? log_dir_->placeholderText() : log_dir_->text();
        const QString d = QFileDialog::getExistingDirectory(this, tr("Log folder"), from);
        if (!d.isEmpty()) log_dir_->setText(d);
    });
    auto* log_row = new QHBoxLayout;
    log_row->addWidget(log_dir_, 1);
    log_row->addWidget(browse_log);
    logs->addRow(tr("Folder"), log_row);
    const auto sync_log = [this, browse_log](bool on) {
        log_max_->setEnabled(on);
        log_dir_->setEnabled(on);
        browse_log->setEnabled(on);
    };
    sync_log(a.log_max_kb != 0);
    connect(log_files_, &QCheckBox::toggled, this, sync_log);

    // data2g-web's password, in its store (app/web_password.hpp): not an Arg,
    // so saved here on OK, and only when typed. Nothing shows the old one.
    auto* web = group(machine_top, tr("Web UI password (data2g-web)"));
    web_pw_ = new QLineEdit;
    web_pw_->setObjectName(QStringLiteral("web_password"));
    web_pw_->setEchoMode(QLineEdit::Password);
    web_pw_->setPlaceholderText(app::has_web_password(*app::settings_store()) ? tr("(set; type to change)") : tr("(not set)"));
    web_pw_->setToolTip(tr("The password data2g-web's page asks for. Setting a new one logs every browser out."));
    web_pw_->setAccessibleName(tr("New password"));
    web_pw2_ = new QLineEdit;
    web_pw2_->setObjectName(QStringLiteral("web_password_again"));
    web_pw2_->setEchoMode(QLineEdit::Password);
    web_pw2_->setAccessibleName(tr("New password again"));
    auto* web_row = new QHBoxLayout;  // one row, as the log's: this tab may not outgrow the Radio tab
    web_row->addWidget(web_pw_, 1);
    web_row->addWidget(new QLabel(tr("Again")));
    web_row->addWidget(web_pw2_, 1);
    web->addRow(tr("New password"), web_row);
    top->addStretch();
    modem_top->addStretch();
    machine_top->addStretch();

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    connect(buttons, &QDialogButtonBox::accepted, this, [this] {
        if (web_pw_->text() != web_pw2_->text()) {
            QMessageBox::warning(this, tr("Web UI password"), tr("The two passwords don't match."));
            return;
        }
        if (!web_pw_->text().isEmpty()) app::set_web_password(*app::settings_store(), web_pw_->text());
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    restart_note_ = new QLabel(tr("These changes restart the modem: the session will end and applications will be disconnected."));
    restart_note_->setObjectName(QStringLiteral("restart_warning"));
    restart_note_->setStyleSheet(QStringLiteral("color: %1").arg(colors::error(colors::dark_background(palette())).name()));
    restart_note_->setWordWrap(true);
    auto* bar = new QHBoxLayout;
    bar->addWidget(restart_note_, 1);
    bar->addWidget(buttons);
    outer->addLayout(bar);
    const auto note = [this, running] {
        app::Args b = base_;
        apply_to(b);
        restart_note_->setVisible(running && app::needs_restart(base_, b));
    };
    // every editor's change; a few (the password boxes, the Test buttons) can't move it, which is harmless
    for (auto* w : findChildren<QLineEdit*>()) connect(w, &QLineEdit::textChanged, this, note);
    for (auto* w : findChildren<QComboBox*>()) connect(w, &QComboBox::currentIndexChanged, this, note);
    for (auto* w : findChildren<QCheckBox*>()) connect(w, &QCheckBox::toggled, this, note);
    for (auto* w : findChildren<QSpinBox*>()) connect(w, &QSpinBox::valueChanged, this, note);
    for (auto* w : findChildren<QDoubleSpinBox*>()) connect(w, &QDoubleSpinBox::valueChanged, this, note);
    for (auto* w : findChildren<QSlider*>()) connect(w, &QSlider::valueChanged, this, note);
    note();
    if (const QScreen* s = screen()) resize(sizeHint().boundedTo(s->availableGeometry().size() * 0.9));
}

Announce announce_from(const QString& saved) {
    if (saved == QLatin1String("off")) return Announce::OFF;
    if (saved == QLatin1String("all")) return Announce::ALL;
    return Announce::SESSION;
}

QString announce_name(Announce a) {
    switch (a) {
        case Announce::OFF: return QStringLiteral("off");
        case Announce::ALL: return QStringLiteral("all");
        default: return QStringLiteral("session");
    }
}

void SettingsDialog::set_announce(Announce a) { announce_->setCurrentIndex(static_cast<int>(a)); }
Announce SettingsDialog::announce() const { return static_cast<Announce>(announce_->currentIndex()); }

// SSTVAE's Rig tab (gui/settings_dialog.cpp rig_tab), in a plain form.
QWidget* SettingsDialog::rig_tab(const app::Args& a, const QStringList& inputs, const QStringList& outputs) {
    auto* page = new QWidget;
    auto* top = new QVBoxLayout(page);
    const auto box = [top](const QString& title) {
        auto* g = new QGroupBox(title);
        top->addWidget(g);
        return g;
    };

    auto* choose = new QFormLayout;
    top->addLayout(choose);
    interface_ = new QComboBox;
    interface_->setObjectName(QStringLiteral("interface"));
    interface_->addItem(tr("Sound card"), false);
    interface_->addItem(tr("TCI"), true);
    interface_->setCurrentIndex(a.tci ? 1 : 0);
    choose->addRow(tr("Radio interface"), interface_);

    tci_box_ = box(tr("TCI"));
    tci_box_->setObjectName(QStringLiteral("tci"));
    auto* tci = new QFormLayout(tci_box_);
    tci_host_ = new QLineEdit(qs(a.tci_host));
    tci_host_->setObjectName(QStringLiteral("tci_host"));
    tci_host_->setPlaceholderText(qs(app::Args{}.tci_host));
    tci_host_->setToolTip(tr("host:port of the SDR program's TCI server"));
    tci->addRow(tr("Server"), tci_host_);

    auto* audio_box = box(tr("Audio"));
    auto* audio = audio_form_ = new QFormLayout(audio_box);
    input_ = new QComboBox;
    fill_devices(input_, inputs, a.input_device);
    elide(input_);
    audio->addRow(tr("Input"), input_);
    output_ = new QComboBox;
    fill_devices(output_, outputs, a.output_device);
    elide(output_);
    audio->addRow(tr("Output"), output_);
    rate_ = new QComboBox;
    for (int r : {8000, 16000, 24000, 32000, 48000, 96000}) rate_->addItem(QString::number(r), r);
    if (rate_->findData(a.sample_rate) < 0) rate_->addItem(QString::number(a.sample_rate), a.sample_rate);
    rate_->setCurrentIndex(rate_->findData(a.sample_rate));
    rate_->setToolTip(tr("TCI: 8000, 24000 or 48000"));
    audio->addRow(tr("Sample rate (Hz)"), rate_);
    volume_ = new QDoubleSpinBox;
    volume_->setObjectName(QStringLiteral("output_volume"));
    volume_->setRange(-60.0, 0.0);  // 0 dB is full scale: above it only clips
    volume_->setDecimals(1);
    volume_->setSuffix(tr(" dB"));
    volume_->setValue(a.output_volume);
    volume_->setToolTip(tr("0 dB puts a burst's peak at full scale"));
    audio->addRow(tr("Transmit level"), volume_);
    if (!a.audio_io.empty())
        audio->addRow(new QLabel(tr("Audio is --audio-io %1 for this run.").arg(qs(a.audio_io))));

    hamlib_box_ = box(tr("Rig control (CAT)"));
    hamlib_box_->setObjectName(QStringLiteral("hamlib"));
    auto* form = rig_form_ = new QFormLayout(hamlib_box_);

    // Editable: the list may be missing (no Hamlib) or lack a saved model,
    // and the number must still be typeable and survive a round trip.
    // "None" first: PTT only (a serial line or a CM108), or VOX.
    rig_model_ = new QComboBox;
    rig_model_->setObjectName(QStringLiteral("rig_model"));
    rig_model_->setEditable(true);
    rig_model_->setInsertPolicy(QComboBox::NoInsert);
    rig_model_->addItem(tr("None (no CAT)"), rig::MODEL_NONE);
#ifdef DATA2G_HAVE_RIG
    for (const rig::RigModel& m : rig::list_models())
        rig_model_->addItem(tr("%1 (%2)").arg(qs(m.label())).arg(m.model), m.model);
#endif
    // 300-odd "<mfg> <model>" entries: match what is typed anywhere ("7300").
    // Entering the box empties it and lists them all (open_rig_search).
    constexpr int SEARCH_ROWS = 15;
    rig_model_->completer()->setCompletionMode(QCompleter::PopupCompletion);
    rig_model_->completer()->setMaxVisibleItems(SEARCH_ROWS);
    rig_model_->completer()->popup()->installEventFilter(this);
    rig_model_->lineEdit()->installEventFilter(this);
    rig_model_->installEventFilter(this);  // the line edit's focus and keys come through here
    rig_model_->completer()->setCaseSensitivity(Qt::CaseInsensitive);
    rig_model_->completer()->setFilterMode(Qt::MatchContains);
    picked_model_ = a.rig ? a.rig_model : rig::MODEL_NONE;  // no rig at all: no CAT and no PTT
    if (const int i = rig_model_->findData(picked_model_); i >= 0) rig_model_->setCurrentIndex(i);
    else rig_model_->setEditText(QString::number(picked_model_));
    elide(rig_model_);
    form->addRow(tr("Radio"), rig_model_);

    rig_device_ = new QLineEdit(qs(a.rig_device));
    form->addRow(tr("Device"), rig_device_);

    baud_ = new QComboBox;
    baud_->addItem(tr("Default"), 0);
    for (int b : {1200, 2400, 4800, 9600, 19200, 38400, 57600, 115200}) baud_->addItem(QString::number(b), b);
    if (baud_->findData(a.rig_baud) < 0) baud_->addItem(QString::number(a.rig_baud), a.rig_baud);
    baud_->setCurrentIndex(baud_->findData(a.rig_baud));
    data_bits_ = choice("rig_data_bits", a.rig_data_bits, {tr("Default")});
    stop_bits_ = choice("rig_stop_bits", a.rig_stop_bits, {tr("Default")});
    parity_ = choice("rig_parity", a.rig_parity, {tr("Default"), tr("None"), tr("Odd"), tr("Even")});
    handshake_ = choice("rig_handshake", a.rig_handshake, {tr("Default"), tr("None"), tr("XON/XOFF"), tr("Hardware")});
    serial_row_ = row({new QLabel(tr("Baud")), baud_, new QLabel(tr("Data")), data_bits_, new QLabel(tr("Stop")), stop_bits_});
    form->addRow(tr("Serial"), serial_row_);
    serial_row2_ = row({new QLabel(tr("Parity")), parity_, new QLabel(tr("Handshake")), handshake_});
    form->addRow(QString(), serial_row2_);
    timeout_ = spin(1, 60000, a.rig_timeout_ms, tr(" ms"));
    retries_ = spin(0, 10, a.rig_retries);
    hamlib_row_ = row({new QLabel(tr("Timeout")), timeout_, new QLabel(tr("Retries")), retries_});
    form->addRow(tr("Hamlib"), hamlib_row_);
    poll_ = new QDoubleSpinBox;
    poll_->setRange(0.0, 3600.0);
    poll_->setDecimals(1);
    poll_->setSuffix(tr(" s"));
    poll_->setSpecialValueText(tr("off (key only)"));
    poll_->setValue(a.rig_poll_interval);
    poll_->setToolTip(tr("Read the dial frequency this often, for the main window"));
    form->addRow(tr("Frequency poll"), poll_);
    rig_debug_ = new QCheckBox(tr("Hamlib's &trace in the log"));
    rig_debug_->setChecked(a.rig_debug);
    form->addRow(rig_debug_);
    // They act at once, on a radio that may be on an antenna. The running
    // station holds the rig, so a serial one may report busy here.
    test_cat_ = new QPushButton(tr("Test &CAT"));
    connect(test_cat_, &QPushButton::clicked, this, [this] { test_rig(false); });
    form->addRow(test_cat_);

    ptt_box_ = box(tr("PTT"));
    ptt_box_->setObjectName(QStringLiteral("ptt"));
    auto* pf = ptt_form_ = new QFormLayout(ptt_box_);
    ptt_method_ = choice("ptt_method", a.rig ? a.ptt_method : "vox", {tr("None (VOX or the application)"), tr("CAT"), tr("DTR"), tr("RTS"), tr("CM108")});
    ptt_method_->setObjectName(QStringLiteral("ptt_method"));
    ptt_method_->setToolTip(tr("None: Data2G never keys. The radio keys itself on the audio (VOX), or the application keys it on "
                               "PTT ON and PTT OFF. CAT: a command to the radio above. "
                               "DTR, RTS: a serial port's control line. CM108: a GPIO pin of a CM108 USB sound "
                               "interface (DRA, AIOC, TOADs DI...)"));
    pf->addRow(tr("Keyed by"), ptt_method_);
    ptt_device_ = new QLineEdit(qs(a.ptt_device));
    ptt_device_->setObjectName(QStringLiteral("ptt_device"));
    pf->addRow(tr("Port"), ptt_device_);
    const QStringList levels = {tr("Neither"), tr("High"), tr("Low")};
    dtr_ = choice("rig_dtr", a.rig_dtr, levels);
    rts_ = choice("rig_rts", a.rig_rts, levels);
    dtr_label_ = new QLabel(tr("DTR"));
    rts_label_ = new QLabel(tr("RTS"));
    lines_row_ = row({dtr_label_, dtr_, rts_label_, rts_});
    lines_row_->setToolTip(tr("Held for the whole session, on the PTT port (DTR/RTS PTT) or else the CAT port: "
                              "how an interface powered from the control lines stays fed"));
    pf->addRow(tr("Hold"), lines_row_);
    cm108_ = new QComboBox;
    cm108_->setObjectName(QStringLiteral("cm108_device"));
    cm108_->setToolTip(tr("Saved by the USB port it is plugged into"));
    fill_cm108(qs(a.cm108_device));
    auto* rescan = new QPushButton(tr("Re&fresh"));
    rescan->setObjectName(QStringLiteral("cm108_refresh"));
    rescan->setToolTip(tr("List the CM108 interfaces plugged in now"));
    connect(rescan, &QPushButton::clicked, this, [this] { fill_cm108(cm108_->currentData().toString()); });
    cm108_row_ = row({cm108_, rescan});
    elide(cm108_);
    static_cast<QHBoxLayout*>(cm108_row_->layout())->setStretchFactor(cm108_, 1);
    pf->addRow(tr("Interface"), cm108_row_);
    ptt_gpio_ = spin(1, rig::MAX_CM108_GPIO, a.ptt_gpio);
    ptt_gpio_->setPrefix(tr("GPIO"));
    ptt_gpio_->setToolTip(tr("The CM108's pin that keys the radio: GPIO3 on nearly every interface"));
    pf->addRow(tr("Pin"), ptt_gpio_);
    ptt_audio_ = choice("ptt_audio", a.ptt_audio, {tr("Mic / front"), tr("Data / rear")});
    ptt_audio_->setToolTip(tr("The input CAT keying selects, on radios with two"));
    pf->addRow(tr("Transmit audio"), ptt_audio_);
    test_ptt_ = new QPushButton(tr("Test &PTT (0.5 s)"));
    connect(test_ptt_, &QPushButton::clicked, this, [this] { test_rig(true); });
    pf->addRow(test_ptt_);
#ifndef DATA2G_HAVE_RIG
    test_cat_->setEnabled(false);
    test_ptt_->setEnabled(false);
#endif
    had_cat_ = rig_model() != rig::MODEL_NONE;

    // both interfaces
    auto* tx = tx_form_ = new QFormLayout(box(tr("Transmit")));
    rig_mode_ = choice("rig_mode", a.rig_mode, {tr("None"), tr("USB"), tr("Data/Pkt")});
    tx->addRow(tr("Mode on connect"), rig_mode_);
    ptt_on_ = spin(0, 2000, a.ptt_on_delay_ms, tr(" ms"));
    ptt_off_ = spin(0, 2000, a.ptt_off_delay_ms, tr(" ms"));
    tx->addRow(tr("PTT delays"), row({new QLabel(tr("On")), ptt_on_, new QLabel(tr("Off")), ptt_off_}));
    tx_prebuffer_ = spin(0, 10000, a.tx_prebuffer_ms, tr(" ms"));
    tx_prebuffer_->setToolTip(tr("How much of a long burst is built before keying; the rest is built while it "
                                 "plays. Raise it if the log reports the build falling behind; 0 builds every "
                                 "burst whole first."));
    tx->addRow(tr("Build ahead"), tx_prebuffer_);
    tx->addRow(QString(), hint("tx_prebuffer_hint", tr("How much of a long burst is ready before keying. Raise it if the log says the build fell behind.")));
    top->addStretch();

    connect(interface_, &QComboBox::currentIndexChanged, this, [this] { sync_interface(); });
    sync_interface();
    // Picks, not what is typed on the way to one. activated too: picking the
    // current item again (over a half-typed search) doesn't change the index.
    const auto picked = [this](int i) {
        if (i >= 0) picked_model_ = rig_model_->itemData(i).toInt();
        sync_rig();
    };
    connect(rig_model_, &QComboBox::currentIndexChanged, this, picked);
    connect(rig_model_, &QComboBox::activated, this, picked);
    connect(ptt_method_, &QComboBox::currentIndexChanged, this, [this] { sync_rig(); });
    sync_rig();
    return page;
}

int SettingsDialog::rig_model() const {
    // An item carries its number; typed text is a label, a bare number (one
    // Hamlib knows, if it's here to ask: "7300" is a search), or a label ending
    // "(N)". Anything else is a search: the rig is still the last one picked.
    const QString text = rig_model_->currentText().trimmed();
    if (const int i = rig_model_->findText(text, Qt::MatchFixedString); i >= 0) return rig_model_->itemData(i).toInt();
    bool ok = false;
    const bool listed = rig_model_->count() > 1;  // more than "None"
    if (const int n = text.toInt(&ok); ok) return !listed || rig_model_->findData(n) >= 0 ? n : picked_model_;
    const int open = text.lastIndexOf(QLatin1Char('(')), close = text.lastIndexOf(QLatin1Char(')'));
    if (open >= 0 && close > open)
        if (const int n = text.mid(open + 1, close - open - 1).toInt(&ok); ok) return n;
    return picked_model_;
}

QString SettingsDialog::picked_label() const {
    const int i = rig_model_->findData(picked_model_);
    return i >= 0 ? rig_model_->itemText(i) : QString::number(picked_model_);
}

// The rig box, entered: emptied, with the rig as its placeholder and every rig
// listed under it. Not over a search under way.
void SettingsDialog::open_rig_search() {
    const QString text = rig_model_->currentText();
    if (!text.isEmpty() && text != picked_label()) return;
    rig_model_->lineEdit()->setPlaceholderText(picked_label());
    rig_model_->clearEditText();
    rig_model_->completer()->setCompletionPrefix(QString());
    rig_model_->completer()->complete();
}

// ...and left: the rig picked, or the one there was.
void SettingsDialog::close_rig_search(bool take_typed) {
    if (take_typed) picked_model_ = rig_model();
    rig_model_->setEditText(picked_label());
    rig_model_->lineEdit()->setPlaceholderText(QString());
    sync_rig();
}

bool SettingsDialog::eventFilter(QObject* o, QEvent* e) {
    const auto escape = [e] { return e->type() == QEvent::KeyPress && static_cast<QKeyEvent*>(e)->key() == Qt::Key_Escape; };
    if (o == rig_model_->lineEdit() && e->type() == QEvent::MouseButtonRelease) {
        if (static_cast<QMouseEvent*>(e)->button() == Qt::LeftButton)
            QMetaObject::invokeMethod(this, &SettingsDialog::open_rig_search, Qt::QueuedConnection);
    } else if (o == rig_model_ && e->type() == QEvent::FocusIn) {
        const auto why = static_cast<QFocusEvent*>(e)->reason();  // a click opens it on release, above
        if (why == Qt::TabFocusReason || why == Qt::BacktabFocusReason || why == Qt::ShortcutFocusReason)
            QMetaObject::invokeMethod(this, &SettingsDialog::open_rig_search, Qt::QueuedConnection);
    } else if (o == rig_model_ && e->type() == QEvent::FocusOut) {
        const auto why = static_cast<QFocusEvent*>(e)->reason();  // its own list, or another window: not left
        if (why != Qt::PopupFocusReason && why != Qt::ActiveWindowFocusReason) close_rig_search(true);
    } else if (o == rig_model_ && escape() && rig_model_->currentText() != picked_label()) {
        close_rig_search(false);
        return true;  // the next one closes the dialog
    } else if (o == rig_model_->completer()->popup() && escape()) {
        close_rig_search(false);  // the completer hides its list
    }
    return QDialog::eventFilter(o, e);
}

void SettingsDialog::sync_interface() {
    const bool tci = interface_->currentData().toBool();
    tci_box_->setVisible(tci);
    hamlib_box_->setVisible(!tci);
    ptt_box_->setVisible(!tci);
    set_row_visible(audio_form_, input_, !tci);
    set_row_visible(audio_form_, output_, !tci);
    sync_rig();
}

// CAT and PTT are separate choices; each shows only what it needs.
void SettingsDialog::sync_rig() {
    const int model = rig_model();
    const bool cat = model != rig::MODEL_NONE;
    // Without Hamlib to ask: model 2 is a network client, anything else may be serial.
    rig::PortType port = model == rig::MODEL_NET_RIGCTL ? rig::PortType::Network : rig::PortType::Serial;
    bool micdata = false;
#ifdef DATA2G_HAVE_RIG
    if (const auto info = rig::model_info(model)) port = info->port;
    micdata = rig::supports_ptt_audio_source(model);
#endif
    const bool serial = cat && port == rig::PortType::Serial;
    set_row_visible(rig_form_, rig_device_, cat && port != rig::PortType::None);
    rig_device_->setPlaceholderText(serial                               ? tr("/dev/ttyUSB0 or COM5")
                                    : model == rig::MODEL_NET_RIGCTL ? tr("localhost:4532")
                                    : port == rig::PortType::Network ? tr("host:port")
                                                                     : tr("(Hamlib's default)"));
    for (QWidget* w : {serial_row_, serial_row2_}) set_row_visible(rig_form_, w, serial);
    for (QWidget* w : std::initializer_list<QWidget*>{hamlib_row_, poll_, rig_debug_, test_cat_}) set_row_visible(rig_form_, w, cat);

    // Picking a rig makes CAT the PTT if nothing keyed; dropping it, the reverse.
    const int cat_index = ptt_method_->findData(QStringLiteral("cat"));
    if (cat != had_cat_) {
        had_cat_ = cat;
        const std::string m = chosen(ptt_method_);
        if (cat && m == "vox") ptt_method_->setCurrentIndex(cat_index);
        if (!cat && m == "cat") ptt_method_->setCurrentIndex(ptt_method_->findData(QStringLiteral("vox")));
    }
    if (auto* items = qobject_cast<QStandardItemModel*>(ptt_method_->model()))
        if (QStandardItem* item = items->item(cat_index)) item->setEnabled(cat);

    const std::string method = chosen(ptt_method_);
    const bool line = method == "dtr" || method == "rts", cm108 = method == "cm108";
    set_row_visible(ptt_form_, ptt_device_, line);
    ptt_device_->setPlaceholderText(serial ? tr("(the CAT port)") : tr("/dev/ttyUSB0 or COM5"));
    // The PTT line is the keying's; the other is held on its port. With no
    // serial PTT, both are held on a serial CAT port.
    set_row_visible(ptt_form_, lines_row_, line || serial);
    dtr_label_->setVisible(method != "dtr");
    dtr_->setVisible(method != "dtr");
    rts_label_->setVisible(method != "rts");
    rts_->setVisible(method != "rts");
    set_row_visible(ptt_form_, cm108_row_, cm108);
    set_row_visible(ptt_form_, ptt_gpio_, cm108);
    set_row_visible(ptt_form_, ptt_audio_, method == "cat" && micdata);
    set_row_visible(ptt_form_, test_ptt_, method != "vox");
    set_row_visible(tx_form_, rig_mode_, cat || interface_->currentData().toBool());  // TCI sets the mode too
}

// The CM108s plugged in now, keeping `current` chosen (marked if it isn't).
void SettingsDialog::fill_cm108(const QString& current) {
    cm108_->clear();
    cm108_->addItem(tr("(the only one plugged in)"), QString());
    for (const auto& d : rig::find_cm108_devices()) cm108_->addItem(qs(d.label()), qs(d.id));
    if (cm108_->findData(current) < 0) cm108_->addItem(tr("%1 (not found)").arg(current), current);
    cm108_->setCurrentIndex(cm108_->findData(current));
}

#ifdef DATA2G_HAVE_RIG
namespace {

// The serial ports `c` opens: the CAT rig's and the DTR/RTS line's.
QStringList serial_ports(const rig::HamlibConfig& c) {
    QStringList out;
    const auto info = rig::model_info(c.model);
    if (c.model != rig::MODEL_NONE && info && info->port == rig::PortType::Serial) out << qs(c.device);
    if (c.ptt_method == rig::PttMethod::Dtr || c.ptt_method == rig::PttMethod::Rts) out << qs(c.ptt_device);
    out.removeAll(QString());  // "the CAT port", already there
    return out;
}

// One both open. Windows port names are caseless.
bool share_a_port(const rig::HamlibConfig& a, const rig::HamlibConfig& b) {
    const QStringList theirs = serial_ports(b);
    for (const QString& p : serial_ports(a))
        if (theirs.contains(p, Qt::CaseInsensitive)) return true;
    return false;
}

}  // namespace
#endif

void SettingsDialog::test_rig(bool key_ptt) {
#ifdef DATA2G_HAVE_RIG
    app::Args a = base_;
    apply_to(a);
    a.rig = true;
    if (const auto bad = app::check(a)) {
        QMessageBox::warning(this, tr("Rig control"), qs(*bad));
        return;
    }
    const rig::HamlibConfig config = app::hamlib_config(a);
    // The running modem's rig, if these are its settings; else one of our own, which fails where the modem holds the port.
    std::shared_future<void> keyed;
    std::shared_future<rig::RigReading> reading;
    bool port_held = false;
    if (station_ && station_->rig_open()) {
        const rig::HamlibConfig live = app::hamlib_config(station_->args());
        if (config == live) {
            try {
                if (key_ptt) keyed = station_->test_ptt().share();
                else reading = station_->read_rig().share();
            } catch (const std::exception& e) {
                QMessageBox::warning(this, tr("Rig control"), tr("Can't test now: %1.").arg(QString::fromUtf8(e.what())));
                return;
            }
        } else {
            port_held = share_a_port(config, live);
        }
    }
    test_cat_->setEnabled(false);
    test_ptt_->setEnabled(false);
    // A worker thread: a rig that is off costs the timeout, and the GUI never
    // waits on one. The answer reaches the dialog only if it still exists.
    auto result = std::make_shared<std::pair<bool, QString>>();
    QThread* t = QThread::create([config, key_ptt, keyed, reading, port_held, result] {
        const auto connected = [](const std::string& description, double hz) {
            return tr("Connected to %1.\nDial frequency: %2 MHz").arg(qs(description)).arg(hz / 1e6, 0, 'f', 4);
        };
        try {
            if (keyed.valid()) {
                keyed.get();
                *result = {true, tr("PTT keyed and released.")};
                return;
            }
            if (reading.valid()) {
                const rig::RigReading r = reading.get();
                *result = {true, connected(r.description, r.frequency_hz)};
                return;
            }
            auto backend = rig::make_rig_backend(config);
            if (!backend) throw rig::RigError("no CAT rig and no PTT: nothing to test");
            backend->open();
            if (key_ptt) {
                backend->set_ptt(true);
                QThread::msleep(500);
                backend->set_ptt(false);
                *result = {true, tr("PTT keyed and released.")};
            } else {
                *result = {true, connected(backend->description(), backend->frequency_hz())};
            }
            backend->close();
        } catch (const std::future_error&) {
            *result = {false, tr("The test was interrupted.")};
        } catch (const std::exception& e) {
            QString why = QString::fromUtf8(e.what());
            if (port_held)
                why += QLatin1String("\n\n") + tr("The running modem has this serial port open with its current settings. "
                                                   "Press OK to apply the new ones, then test again.");
            *result = {false, why};
        }
    });
    connect(t, &QThread::finished, this, [this, result] {
        test_cat_->setEnabled(true);
        test_ptt_->setEnabled(true);
        if (result->first) QMessageBox::information(this, tr("Rig control"), result->second);
        else QMessageBox::warning(this, tr("Rig control"), result->second);
    });
    connect(t, &QThread::finished, t, &QObject::deleteLater);
    t->start();
#else
    (void)key_ptt;
#endif
}

void SettingsDialog::apply_to(app::Args& a) const {
    a.mycall = opt(mycall_->text());
    a.tci = interface_->currentData().toBool();
    a.tci_host = tci_host_->text().trimmed().isEmpty() ? app::Args{}.tci_host : tci_host_->text().trimmed().toStdString();
    a.input_device = opt(input_->currentData().toString());
    a.output_device = opt(output_->currentData().toString());
    a.sample_rate = rate_->currentData().toInt();
    a.output_volume = volume_->value();
    a.rig_model = rig_model();
    a.ptt_method = chosen(ptt_method_);
    const auto unused = [](const app::Args& x) { return !x.rig || (x.rig_model == rig::MODEL_NONE && x.ptt_method == "vox"); };
    a.rig = true;
    a.rig = !unused(a);  // neither: no rig at all
    if (!a.rig && unused(base_)) {  // nor was there: kept as it was spelled, not a change (needs_restart)
        a.rig = base_.rig;
        a.rig_model = base_.rig_model;
        a.ptt_method = base_.ptt_method;
    }
    a.rig_device = rig_device_->text().trimmed().toStdString();
    a.rig_baud = baud_->currentData().toInt();
    a.rig_data_bits = chosen(data_bits_);
    a.rig_stop_bits = chosen(stop_bits_);
    a.rig_parity = chosen(parity_);
    a.rig_handshake = chosen(handshake_);
    a.rig_dtr = chosen(dtr_);
    a.rig_rts = chosen(rts_);
    a.ptt_device = ptt_device_->text().trimmed().toStdString();
    a.cm108_device = cm108_->currentData().toString().toStdString();
    a.ptt_gpio = ptt_gpio_->value();
    a.ptt_audio = chosen(ptt_audio_);
    a.rig_mode = chosen(rig_mode_);
    a.rig_timeout_ms = timeout_->value();
    a.rig_retries = retries_->value();
    a.rig_poll_interval = poll_->value();
    a.rig_debug = rig_debug_->isChecked();
    a.ptt_on_delay_ms = ptt_on_->value();
    a.ptt_off_delay_ms = ptt_off_->value();
    a.tx_prebuffer_ms = tx_prebuffer_->value();
    a.listen = listen_->text().trimmed().toStdString();
    a.command_port = cmd_port_->value();
    a.kiss_port = kiss_port_->value();
    a.record = record_->isChecked();
    a.record_dir = record_dir_->text().trimmed().toStdString();
    a.log_max_kb = log_files_->isChecked() ? log_max_->value() : 0;
    a.log_dir = log_dir_->text().trimmed().toStdString();
    a.decode_worker = worker_->isChecked();
    a.live_constellation = live_->isChecked();
    a.busy_sense = busy_sense_->isChecked();
    a.nods = nods_->isChecked();
    a.drop_fronts = drop_fronts_->isChecked();
    a.single_carrier = single_carrier_->isChecked();
    a.tx_const_env = tx_const_env_->isChecked();
    // left where it opened: the cap it came with (a command line's need not be on a step)
    const int effort_shown = std::clamp(static_cast<int>(std::lround(base_.decoder_effort / 5.0)), EFFORT_MIN / 5, EFFORT_MAX / 5);
    a.decoder_effort = effort_->value() == effort_shown ? base_.decoder_effort : 5 * effort_->value();
    a.channel_estimator = estimator_->currentData().toString().toStdString();
    a.rate_margin = rate_margin_->currentData().toInt();
    a.cw_id = cw_id_->currentData().toString().toStdString();
    a.tx_path = tx_path_->currentData().toString().toStdString();
    if (cw_wpm_->value() != static_cast<int>(std::lround(base_.cw_wpm))) a.cw_wpm = cw_wpm_->value();
    // left where it opened: the value it came with (a command line may set more than the slider's top)
    const int shown = static_cast<int>(std::lround(std::min(base_.noise_rule, NOISE_RULE_MAX / 100.0) * 100));
    a.noise_rule = noise_rule_->value() == shown ? base_.noise_rule : noise_rule_->value() / 100.0;
}

}  // namespace data2g::gui
