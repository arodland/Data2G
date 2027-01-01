// The settings dialog, and the QSettings store behind it. The values are
// data2g-host's options (app::Args): what is saved is overridden by the
// same flags on data2g-gui's command line. The dialog edits a copy and
// writes back only through apply_to (on OK), so Cancel cancels.
//
// Devices are stored by name, which select_device() matches as a
// substring: indices renumber when a USB card comes or goes.
//
// The Computer tab also sets data2g-web's password (app/web_password.hpp),
// saved on OK when one is typed, and the GUI's own screen reader
// announcements (Announce), which the main window saves: not an Arg.
//
// The Radio tab picks the radio interface first: a sound card, or TCI; only
// that interface's settings show. With a sound card, CAT and PTT are two
// choices: a rig (Hamlib; "None" first) and what keys (none, CAT, DTR/RTS,
// a CM108), each showing only the fields it needs (rig/ptt_switch.hpp says
// who keys). The CAT part is SSTVAE's (WSJT-X's Radio tab): a model picker
// with search, the device and serial fields only where the model's port
// type uses them, and Test CAT / Test PTT on a worker thread.
#pragma once

#include <QDialog>
#include <QStringList>

#include "app/options.hpp"
#include "app/settings.hpp"

class QCheckBox;
class QComboBox;
class QString;
class QDoubleSpinBox;
class QFormLayout;
class QGroupBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSettings;
class QSlider;
class QSpinBox;

namespace data2g::app {
class Station;
}

namespace data2g::gui {

// How much the main window tells screen readers unprompted
// (docs/ui-guidelines.md section 3). Screen readers have no switch for one
// app's announcements, so the app has one. SESSION: the link state and the
// modem stopping, which are rare. ALL adds BUSY and TX, which change every
// turn. Saved as "off", "session", "all".
enum class Announce { OFF, SESSION, ALL };
Announce announce_from(const QString& saved);  // anything else: SESSION, the default
QString announce_name(Announce a);

// app/settings.hpp's, under the GUI's names too.
using app::load_settings;
using app::save_settings;

class SettingsDialog : public QDialog {
    Q_OBJECT

public:
    // Device lists from the audio backend (empty without one). `running`: the
    // station is, so OK on a change it can't take live (app::needs_restart)
    // drops its sessions and clients; a note by the buttons says so.
    SettingsDialog(const app::Args& a, const QStringList& inputs, const QStringList& outputs, bool running = false,
                   QWidget* parent = nullptr);
    // The main window's station, which must outlive the dialog's use: while it holds the rig with the settings shown,
    // Test CAT and Test PTT go through it, as its ports can't be opened twice on Windows (#567).
    void set_station(app::Station* s) { station_ = s; }
    void apply_to(app::Args& a) const;
    void set_announce(Announce a);  // the main window's, shown on the Computer tab
    Announce announce() const;

private:
    QWidget* rig_tab(const app::Args& a, const QStringList& inputs, const QStringList& outputs);
    int rig_model() const;
    QString picked_label() const;
    void open_rig_search();
    void close_rig_search(bool take_typed);  // take_typed: a whole name or number typed is a pick
    bool eventFilter(QObject* o, QEvent* e) override;  // the rig box: when to do those
    void sync_rig();  // which rig fields show (model's port type) and are enabled (PTT method)
    void sync_interface();  // TCI or sound card + Hamlib: which boxes and audio rows show
    void test_rig(bool key_ptt);
    void fill_cm108(const QString& current);

    app::Station* station_ = nullptr;
    QComboBox* announce_;  // Announce, in its order
    app::Args base_;  // what apply_to keeps for fields the dialog doesn't show
    QWidget *serial_row_, *serial_row2_, *lines_row_, *hamlib_row_, *cm108_row_;
    QLabel *dtr_label_, *rts_label_;
    int picked_model_ = 0;  // the rig box's last pick: what a search in it still means
    bool had_cat_ = false;  // sync_rig: the rig was None, or not, last time
    QLineEdit* mycall_;
    QComboBox* interface_;  // sound card + Hamlib (false) or TCI (true)
    QLineEdit* tci_host_;
    QGroupBox *tci_box_, *hamlib_box_, *ptt_box_;
    QFormLayout* audio_form_;
    QComboBox *input_, *output_, *rate_;
    QDoubleSpinBox* volume_;
    QSpinBox *ptt_on_, *ptt_off_, *ptt_gpio_, *tx_prebuffer_;
    QFormLayout *rig_form_, *ptt_form_, *tx_form_;
    QCheckBox* rig_debug_;
    QComboBox *rig_model_, *baud_, *data_bits_, *stop_bits_, *parity_, *handshake_, *dtr_, *rts_, *ptt_method_, *ptt_audio_,
        *rig_mode_, *cm108_;
    QLineEdit *rig_device_, *ptt_device_;
    QSpinBox *timeout_, *retries_;
    QDoubleSpinBox* poll_;
    QPushButton *test_cat_ = nullptr, *test_ptt_ = nullptr;
    QLineEdit* listen_;
    QLineEdit *web_pw_, *web_pw2_;  // data2g-web's password: saved on OK when typed
    QSpinBox *cmd_port_, *kiss_port_;
    QCheckBox* record_;
    QLineEdit* record_dir_;
    QCheckBox* log_files_;
    QSpinBox* log_max_;  // KB
    QLineEdit* log_dir_;
    QCheckBox* worker_;
    QCheckBox* live_;
    QCheckBox* busy_sense_;
    QCheckBox* nods_;
    QCheckBox* drop_fronts_;
    QCheckBox* single_carrier_;
    QCheckBox* tx_const_env_;
    QSlider* noise_rule_;  // the noise rule's weight x 100 (NOISE_RULE_STEPS)
    QSlider* effort_;      // decoder effort, the LDPC iteration cap / 5 (EFFORT_MIN-EFFORT_MAX steps)
    QComboBox* estimator_;  // the channel estimator: off, lite, full (its item data)
    QComboBox* rate_margin_;  // rate margin: 0, 1, 2 (its item data)
    QComboBox* cw_id_;     // off, add, only (its item data)
    QSpinBox* cw_wpm_;
    QComboBox* tx_path_;  // mic, flat (its item data): modem::set_tx_path
    QLabel* restart_note_;  // shown while OK would restart a running station
};

}  // namespace data2g::gui
