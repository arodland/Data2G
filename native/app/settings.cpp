#include "app/settings.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSettings>
#include <QStandardPaths>

#include <algorithm>
#include <string_view>

#include <utility>

#include "generated/config.hpp"
#include "rig/config.hpp"

namespace data2g::app {

namespace {

std::optional<std::string> opt(const QString& s) {
    return s.trimmed().isEmpty() ? std::nullopt : std::optional(s.trimmed().toStdString());
}
QString qs(const std::optional<std::string>& s) { return QString::fromStdString(s.value_or("")); }
QString qs(const std::string& s) { return QString::fromStdString(s); }

// The string-valued rig options; the key is the Args field's name.
// (A named member-pointer type: MSVC can't parse one spelled inside pair<>.)
using StringField = std::string Args::*;
struct RigString {
    const char* key;
    StringField field;
};
const RigString RIG_STRINGS[] = {
    {"rig_device", &Args::rig_device},       {"rig_data_bits", &Args::rig_data_bits},
    {"rig_stop_bits", &Args::rig_stop_bits}, {"rig_parity", &Args::rig_parity},
    {"rig_handshake", &Args::rig_handshake}, {"rig_dtr", &Args::rig_dtr},
    {"rig_rts", &Args::rig_rts},             {"ptt_method", &Args::ptt_method},
    {"ptt_device", &Args::ptt_device},       {"ptt_audio", &Args::ptt_audio},
    {"cm108_device", &Args::cm108_device},
    {"rig_mode", &Args::rig_mode},
};

// Keys older versions saved: read once, dropped on save.
const char* const OLD_KEYS[] = {"host", "kiss_address", "rigctld_host", "rigctld_port"};

// One settings file per profile: an HF and an FM station are different radios.
QString config_name() {
    return config::PROFILE == "hf" ? QStringLiteral("data2g.conf")
                                   : QStringLiteral("data2g-%1.conf").arg(QString::fromUtf8(config::PROFILE.data(), config::PROFILE.size()));
}

QString default_config() {
    return QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation) + QStringLiteral("/Data2G/") + config_name();
}
QString g_config;  // open_config's choice

// One program started several times by a client that passes no flags, each
// copy in its own folder with its own settings (#274). Empty: no such file.
QString beside_program() {
    if (!QCoreApplication::instance()) return {};
    const QString path = QCoreApplication::applicationDirPath() + QStringLiteral("/") + config_name();
    return QFile::exists(path) ? path : QString();
}

// The old store (QSettings' native one for Data2G/data2g-gui) to `to`: on
// Linux an ini file of the same format, renamed; elsewhere (the Windows
// registry, a macOS plist) copied key by key, the old one left in place.
void migrate_old(const QString& to) {
    QSettings old(QStringLiteral("Data2G"), QStringLiteral("data2g-gui"));
    old.setFallbacksEnabled(false);  // not /etc/xdg or Data2G.conf: only its own file
    if (old.allKeys().isEmpty()) return;
    QDir().mkpath(QFileInfo(to).absolutePath());
    if (old.fileName().endsWith(QStringLiteral(".conf")) && QFile::rename(old.fileName(), to)) return;
    QSettings neu(to, QSettings::IniFormat);
    for (const QString& k : old.allKeys()) neu.setValue(k, old.value(k));
}

}  // namespace

std::unique_ptr<QSettings> open_config(int argc, char** argv) {
    QString path;
    for (int i = 1; i < argc; ++i) {  // parse() takes the flag too; a missing value is its error
        const std::string_view arg = argv[i];
        if (arg == "--config" && i + 1 < argc) path = QString::fromLocal8Bit(argv[++i]);
        else if (arg.starts_with("--config=")) path = QString::fromLocal8Bit(argv[i] + 9);
    }
    if (path.isEmpty()) path = beside_program();
    if (path.isEmpty()) {
        path = default_config();
        if (!QFile::exists(path) && config::PROFILE == "hf") migrate_old(path);  // the old store was HF's
    }
    g_config = path;
    return settings_store();
}

std::unique_ptr<QSettings> settings_store() {
    return std::make_unique<QSettings>(g_config.isEmpty() ? default_config() : g_config, QSettings::IniFormat);
}

QVariantMap settings_map(const Args& a) {
    QVariantMap m;
    m["mycall"] = qs(a.mycall);
    m["input_device"] = qs(a.input_device);
    m["output_device"] = qs(a.output_device);
    m["broadcast_mode"] = qs(a.broadcast_mode);
    m["tci"] = a.tci;
    m["tci_host"] = qs(a.tci_host);
    m["sample_rate"] = a.sample_rate;
    m["output_volume"] = a.output_volume;
    m["ptt_on_delay_ms"] = a.ptt_on_delay_ms;
    m["ptt_off_delay_ms"] = a.ptt_off_delay_ms;
    m["tx_prebuffer_ms"] = a.tx_prebuffer_ms;
    m["rig"] = a.rig;
    m["rig_model"] = a.rig_model;
    m["rig_baud"] = a.rig_baud;
    for (const auto& [key, field] : RIG_STRINGS) m[key] = qs(a.*field);
    m["ptt_gpio"] = a.ptt_gpio;
    m["rig_timeout_ms"] = a.rig_timeout_ms;
    m["rig_retries"] = a.rig_retries;
    m["rig_poll_interval"] = a.rig_poll_interval;
    m["rig_debug"] = a.rig_debug;
    m["listen"] = qs(a.listen);
    m["command_port"] = a.command_port;
    m["kiss_port"] = a.kiss_port;
    m["record"] = a.record;
    m["record_dir"] = qs(a.record_dir);
    m["log_dir"] = qs(a.log_dir);
    m["log_max_kb"] = a.log_max_kb;
    m["decode_worker"] = a.decode_worker;
    m["live_constellation"] = a.live_constellation;
    m["busy_sense"] = a.busy_sense;
    m["noise_rule"] = a.noise_rule;
    m["decoder_effort"] = a.decoder_effort;
    m["rate_margin"] = a.rate_margin;
    m["channel_estimator"] = qs(a.channel_estimator);
    m["cw_id"] = qs(a.cw_id);
    m["tx_path"] = qs(a.tx_path);
    m["cw_wpm"] = a.cw_wpm;
    m["nods"] = a.nods;
    m["drop_fronts"] = a.drop_fronts;
    m["single_carrier"] = a.single_carrier;
    m["tx_const_env"] = a.tx_const_env;
    return m;
}

Args from_settings(const QVariantMap& m, Args a) {
    const auto str = [&](const char* k, const std::string& d) { return m.value(k, qs(d)).toString().toStdString(); };
    if (m.contains("mycall")) a.mycall = opt(m.value("mycall").toString());
    if (m.contains("input_device")) a.input_device = opt(m.value("input_device").toString());
    if (m.contains("output_device")) a.output_device = opt(m.value("output_device").toString());
    if (m.contains("broadcast_mode")) a.broadcast_mode = opt(m.value("broadcast_mode").toString());
    a.tci = m.value("tci", a.tci).toBool();
    a.tci_host = str("tci_host", a.tci_host);
    a.sample_rate = m.value("sample_rate", a.sample_rate).toInt();
    a.output_volume = std::min(m.value("output_volume", a.output_volume).toDouble(), 0.0);  // above 0 dB only clips (an older save)
    a.ptt_on_delay_ms = m.value("ptt_on_delay_ms", a.ptt_on_delay_ms).toInt();
    a.ptt_off_delay_ms = m.value("ptt_off_delay_ms", a.ptt_off_delay_ms).toInt();
    a.tx_prebuffer_ms = std::max(m.value("tx_prebuffer_ms", a.tx_prebuffer_ms).toInt(), 0);
    a.rig = m.value("rig", a.rig).toBool();
    a.rig_model = m.value("rig_model", a.rig_model).toInt();
    a.rig_baud = m.value("rig_baud", a.rig_baud).toInt();
    for (const auto& [key, field] : RIG_STRINGS) a.*field = str(key, a.*field);
    a.ptt_gpio = m.value("ptt_gpio", a.ptt_gpio).toInt();
    a.rig_timeout_ms = m.value("rig_timeout_ms", a.rig_timeout_ms).toInt();
    a.rig_retries = m.value("rig_retries", a.rig_retries).toInt();
    a.rig_poll_interval = m.value("rig_poll_interval", a.rig_poll_interval).toDouble();
    a.rig_debug = m.value("rig_debug", a.rig_debug).toBool();
    // Before --listen and model 2's empty device: "host", and rigctld's
    // address apart (port 0: no rig). Read once; save_settings drops them.
    if (a.rig_model == rig::MODEL_NET_RIGCTL && a.rig_device.empty() && m.contains("rigctld_port")) {
        const int port = m.value("rigctld_port").toInt();
        const std::string host = str("rigctld_host", "localhost");
        if (port == 0) a.rig = false;
        else if (host != "localhost" || port != 4532) a.rig_device = host + ":" + std::to_string(port);
    }
    a.listen = str("listen", str("host", a.listen));
    a.command_port = m.value("command_port", a.command_port).toInt();
    a.kiss_port = m.value("kiss_port", a.kiss_port).toInt();
    a.record = m.value("record", a.record).toBool();
    a.record_dir = str("record_dir", a.record_dir);
    a.log_dir = str("log_dir", a.log_dir);
    a.log_max_kb = m.value("log_max_kb", a.log_max_kb).toInt();
    if (a.log_max_kb != 0) a.log_max_kb = std::max(a.log_max_kb, MIN_LOG_MAX_KB);
    a.decode_worker = m.value("decode_worker", a.decode_worker).toBool();
    a.live_constellation = m.value("live_constellation", a.live_constellation).toBool();
    a.busy_sense = m.value("busy_sense", a.busy_sense).toBool();
    a.noise_rule = m.value("noise_rule", a.noise_rule).toDouble();
    a.decoder_effort = m.value("decoder_effort", a.decoder_effort).toInt();
    a.rate_margin = std::clamp(m.value("rate_margin", a.rate_margin).toInt(), 0, 2);
    a.channel_estimator = str("channel_estimator", a.channel_estimator);
    a.cw_id = str("cw_id", a.cw_id);
    a.tx_path = str("tx_path", a.tx_path);
    a.cw_wpm = m.value("cw_wpm", a.cw_wpm).toDouble();
    a.nods = m.value("nods", a.nods).toBool();
    a.drop_fronts = m.value("drop_fronts", a.drop_fronts).toBool();
    a.single_carrier = m.value("single_carrier", a.single_carrier).toBool();
    a.tx_const_env = m.value("tx_const_env", a.tx_const_env).toBool();
    return a;
}

Args load_settings(QSettings& s, Args base) {
    QVariantMap m;
    for (const QString& k : s.allKeys()) m[k] = s.value(k);
    return from_settings(m, std::move(base));
}

const QStringList LIVE_SETTINGS = {"mycall",          "output_volume",  "ptt_on_delay_ms", "ptt_off_delay_ms", "live_constellation",
                                   "busy_sense",      "noise_rule",     "decoder_effort",  "cw_id",            "cw_wpm",
                                   "record",          "record_dir",     "nods",            "tx_path",
                                   "drop_fronts",     "tx_const_env",   "tx_prebuffer_ms", "log_dir",        "log_max_kb",
                                   "single_carrier",  "channel_estimator", "rate_margin"};

bool needs_restart(const Args& from, const Args& to) {
    QVariantMap live = settings_map(from);
    for (auto it = live.begin(); it != live.end();) it = LIVE_SETTINGS.contains(it.key()) ? std::next(it) : live.erase(it);
    return from_settings(live, to) != from;  // `to` with from's live values: anything left differs
}

void save_settings(QSettings& s, const Args& a) {
    const QVariantMap m = settings_map(a);
    for (auto it = m.begin(); it != m.end(); ++it) s.setValue(it.key(), it.value());
    for (const char* old : OLD_KEYS) s.remove(old);
}

}  // namespace data2g::app
