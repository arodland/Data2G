// data2g-host's options (app/options.*): what the flags set, the mapping
// to HamlibConfig, and check()'s messages. The usage errors (which exit)
// are tested on the binary, in tests/test_native_host_e2e.py.

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "app/options.hpp"
#include "app/settings.hpp"
#include "codes/codes.hpp"
#include "check.hpp"

using namespace data2g;

namespace {

app::Args parse(std::vector<std::string> args, app::Args base = {}) {
    args.insert(args.begin(), "data2g-host");
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(s.data());
    return app::parse(static_cast<int>(argv.size()), argv.data(), base);
}

void test_rig_flags() {
    check::current_step = "rig";
    const app::Args d = parse({});
    check::is_true(d.rig && d.rig_model == rig::MODEL_NET_RIGCTL && d.rig_device.empty(), "default: model 2, Hamlib's device");
    check::is_true(!parse({"--no-rig"}).rig, "--no-rig: no rig");

    // a model or device turns a saved 'off' on
    app::Args saved;
    saved.rig = false;
    check::is_true(parse({"--rig-model", "1"}, saved).rig, "--rig-model turns a saved 'off' on");
    check::is_true(parse({"--rig-device", "shack:4532"}, saved).rig, "--rig-device turns a saved 'off' on");
    check::is_true(!parse({}, saved).rig, "...and nothing else does");
    const app::Args dev = parse({"--rig-model", "2", "--rig-device", "shack:4532"});
    check::equal(app::hamlib_config(dev).device, std::string("shack:4532"), "model 2 with --rig-device");
}

void test_log() {
    check::current_step = "log";
    check::equal(parse({}).log_max_kb, 1024, "default limit");
    check::equal(parse({"--log-max-kb", "64"}).log_max_kb, 64, "the least limit");
    check::equal(parse({"--no-log"}).log_max_kb, 0, "--no-log is a limit of 0");
    check::is_true(parse({"--no-log"}) == parse({"--log-max-kb", "0"}), "...and nothing else");
    check::equal(app::from_settings({{"log_max_kb", 5}}).log_max_kb, 64, "a saved limit too small: the least");
    check::equal(app::from_settings({{"log_max_kb", 0}}).log_max_kb, 0, "a saved 0 stays off");
}

void test_listen() {
    check::current_step = "listen";
    check::equal(parse({}).listen, std::string("127.0.0.1"), "default 127.0.0.1");
    check::equal(parse({"--listen", "0.0.0.0"}).listen, std::string("0.0.0.0"), "--listen");
}

void test_vara_launch() {
    check::current_step = "vara launch";
    const app::Args t = parse({"TCPIP", "192.168.1.5", "8320"});
    check::is_true(t.listen == "192.168.1.5" && t.command_port == 8320, "TCPIP HOST PORT: the address and the command port");
    check::equal(parse({"TCPIP", "127.0.0.1", "8320", "--command-port", "8400"}).command_port, 8400, "a flag after it wins");

#ifdef _WIN32
    // "C:\Program Files\Data2G\data2g-gui.exe TCPIP 127.0.0.1 8320", unquoted
    const auto dir = std::filesystem::temp_directory_path() / "data2g test args";
    std::filesystem::create_directories(dir);
    const auto program = dir / "data2g-gui.exe";
    std::fclose(std::fopen(program.string().c_str(), "w"));
    const std::string path = program.string();
    const auto space = path.rfind(' ');
    std::vector<std::string> args = {path.substr(0, space), path.substr(space + 1), "TCPIP", "127.0.0.1", "8320"};
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(s.data());
    check::equal(app::parse(static_cast<int>(argv.size()), argv.data(), {}).command_port, 8320, "a program path split at its space");
    check::equal(app::parse(2, argv.data(), {}).command_port, 8300, "...and with nothing after it");
    std::filesystem::remove_all(dir);
#endif
}

void test_tci() {
    check::current_step = "tci";
    check::is_true(app::tci_address("sdr.lan") == std::pair<std::string, int>{"sdr.lan", 50001}, "HOST: port 50001");
    check::is_true(app::tci_address("10.0.0.5:50001") == std::pair<std::string, int>{"10.0.0.5", 50001}, "HOST:PORT");
    for (const char* bad : {":40001", "sdr:", "sdr:0", "sdr:65536", "sdr:4x"})
        check::is_true(!app::tci_address(bad), std::string("not an address: ") + bad);
    const auto d = parse({});
    check::is_true(!d.tci && d.tci_host == "localhost:50001", "default: off, localhost:50001");
    const auto t = parse({"--tci", "--tci-host", "sdr.lan"});
    check::is_true(t.tci && t.tci_host == "sdr.lan", "--tci, --tci-host");
    check::is_true(!parse({"--no-tci"}, t).tci, "--no-tci over a saved 'on'");
    for (const auto& [f, v] : std::vector<std::pair<std::string, std::string>>{
             {"--input-device", "x"}, {"--output-device", "x"}, {"--rig-model", "1"}, {"--rig-device", "x"}, {"--ptt-method", "cat"}})
        check::is_true(!parse({f, v}, t).tci, f + " turns a saved TCI off");
    check::is_true(!parse({"--audio-io", "pipe:a,b"}, t).tci, "--audio-io turns a saved TCI off");
    check::is_true(parse({"--tci-host", "sdr.lan"}, t).tci, "...a TCI flag keeps it");
    check::is_true(!app::check(t), "--tci at 48 kHz: fine");
    check::is_true(app::check(parse({"--tci", "--sample-rate", "16000"})).has_value(), "--tci at 16 kHz: not a TCI rate");
    check::is_true(!app::check(parse({"--sample-rate", "16000"})), "16 kHz without --tci: fine");
    check::is_true(app::check(parse({"--tci", "--audio-io", "pipe:a,b"})).has_value(), "--tci with --audio-io");
    check::is_true(app::check(parse({"--tci-host", "sdr:x"})).has_value(), "--tci-host with a bad port");
    app::Args text = parse({"--input-device", "in", "--output-device", "out"});
    check::equal(app::audio_text(text), std::string("audio in / out"), "status text: the sound devices");
    text.tci = true;  // the devices saved from before
    check::equal(app::audio_text(text), std::string("TCI localhost:50001"), "...with TCI, its server and no devices");
    check::equal(app::audio_text(parse({})), std::string("audio default / default"), "...no devices given");
    check::equal(app::audio_text(parse({"--audio-io", "pipe:a,b"})), std::string("audio pipe:a,b"), "...--audio-io");
}

void test_record() {
    check::current_step = "record";
    const app::Args d = parse({});
    check::is_true(!d.record && app::record_path(d).empty(), "off by default");
    const app::Args on = parse({"--record"});
    check::is_true(on.record && std::filesystem::path(app::record_path(on)).parent_path() == "recordings", "--record: under recordings/");
    const app::Args dir = parse({"--record-dir", "elsewhere"});
    check::is_true(dir.record && std::filesystem::path(app::record_path(dir)).parent_path() == "elsewhere", "--record-dir implies --record");
    app::Args saved;
    saved.record = true;
    check::is_true(!parse({"--no-record"}, saved).record, "--no-record over a saved 'on'");
    check::is_true(parse({"--no-record", "--record"}).record, "the last of --record/--no-record wins");
}

void test_every_flag() {
    check::current_step = "flags";
    const app::Args a = parse({"--rig-model", "3073", "--rig-device", "COM5", "--rig-baud", "19200", "--rig-data-bits", "8",
                               "--rig-stop-bits", "2", "--rig-parity", "even", "--rig-handshake", "hardware", "--rig-dtr", "high",
                               "--rig-rts", "low", "--ptt-method", "rts", "--ptt-device", "COM6", "--ptt-audio", "data",
                               "--rig-mode", "pkt_usb", "--rig-timeout-ms", "750", "--rig-retries", "3", "--rig-poll-interval", "2.5",
                               "--rig-debug"});
    check::is_true(!app::check(a), "all valid: " + app::check(a).value_or(""));
    check::is_true(a.rig_debug && a.rig_poll_interval == 2.5, "--rig-debug, --rig-poll-interval");
    const rig::HamlibConfig h = app::hamlib_config(a);
    check::is_true(h.model == 3073 && h.device == "COM5" && h.baud == 19200, "model, device, baud");
    check::is_true(h.data_bits == rig::DataBits::Eight && h.stop_bits == rig::StopBits::Two && h.parity == rig::Parity::Even &&
                       h.handshake == rig::Handshake::Hardware,
                   "serial line settings");
    check::is_true(h.dtr == rig::LineState::High && h.rts == rig::LineState::Low, "control lines");
    check::is_true(h.ptt_method == rig::PttMethod::Rts && h.ptt_device == "COM6" && h.ptt_audio == rig::PttAudio::Data,
                   "PTT method, device, audio");
    check::is_true(h.mode == rig::RigMode::PktUsb && h.timeout_ms == 750 && h.retries == 3, "mode, timeout, retries");
    const rig::HamlibConfig d = app::hamlib_config(parse({}));
    check::is_true(d.model == 2 && d.device.empty() && d.ptt_method == rig::PttMethod::Cat &&
                       d.parity == rig::Parity::Default && d.mode == rig::RigMode::None,
                   "defaults map to the backend's own");
    check::is_true(app::hamlib_config(parse({"--ptt-method", "vox"})).ptt_method == rig::PttMethod::Vox, "vox");
}

void test_cm108() {
    check::current_step = "cm108";
    const app::Args a = parse({"--rig-model", "0", "--ptt-method", "cm108", "--cm108-device", "1-1.4", "--ptt-gpio", "4"});
    const rig::HamlibConfig h = app::hamlib_config(a);
    check::is_true(h.model == rig::MODEL_NONE && h.ptt_method == rig::PttMethod::Cm108 && h.cm108_device == "1-1.4" &&
                       h.ptt_gpio == 4,
                   "--ptt-method cm108 with its device and pin, no CAT");
    const rig::HamlibConfig d = app::hamlib_config(parse({"--ptt-method", "cm108"}));
    check::is_true(d.cm108_device.empty() && d.ptt_gpio == 3, "cm108 defaults: found device, GPIO3");
    check::is_true(!app::check(a), "cm108 is valid on every desktop: " + app::check(a).value_or(""));
    const auto& menu = app::rig_choices("ptt_method");
    check::is_true(std::find(menu.begin(), menu.end(), "cm108") != menu.end(), "cm108 is in the PTT menu");
    app::Args bad = a;
    bad.ptt_method = "cat";  // the range is checked for every method
    bad.ptt_gpio = 9;        // a hand-edited settings file
    check::equal(app::check(bad).value_or(""), std::string("--ptt-gpio: must be 1 to 8 (GPIO1-GPIO8)"), "pin out of range");
    bad.ptt_gpio = 0;
    check::is_true(app::check(bad).has_value(), "pin 0 refused");
    app::Args saved;
    saved.ptt_method = "cm108";
    saved.ptt_gpio = 2;
    saved.cm108_device = "3-2";
    const app::Args back = app::from_settings(app::settings_map(saved), app::Args{});
    check::is_true(back.ptt_method == "cm108" && back.ptt_gpio == 2 && back.cm108_device == "3-2",
                   "ptt_gpio and cm108_device survive the settings file");
}

// --rig-model 0: no CAT rig; PTT by a line of its own, a CM108, or nothing.
void test_no_cat() {
    check::current_step = "no CAT";
    const auto err = [](const std::vector<std::string>& v) { return app::check(parse(v)).value_or(""); };
    check::equal(err({"--rig-model", "0", "--ptt-method", "vox"}), std::string(), "no CAT, VOX");
    check::equal(err({"--rig-model", "0", "--ptt-method", "rts", "--ptt-device", "COM5", "--rig-dtr", "high"}), std::string(),
                 "no CAT, RTS on a port, DTR held");
    check::is_true(err({"--rig-model", "0"}).find("needs a CAT rig") != std::string::npos, "no CAT, CAT PTT: refused");
    check::is_true(err({"--rig-model", "0", "--ptt-method", "dtr"}).find("--ptt-device") != std::string::npos,
                   "no CAT, DTR with no port: refused");
    check::is_true(err({"--ptt-method", "dtr"}).find("not a serial one") != std::string::npos, "rigctld, DTR with no port: refused");
    check::equal(err({"--rig-model", "3073", "--ptt-method", "dtr"}), std::string(), "a serial CAT rig: DTR on its port");
    check::equal(err({"--tci", "--rig-model", "0"}), std::string(), "TCI ignores the rig settings");
}

void test_check() {
    check::current_step = "check";
    app::Args a;
    a.rig_parity = "mark";  // e.g. a hand-edited settings file
    check::equal(app::check(a).value_or(""), std::string("--rig-parity: invalid choice: 'mark' (choose from default, none, odd, even)"),
                 "a bad choice is named");
    a = {};
    a.rig_timeout_ms = 0;
    check::is_true(app::check(a).has_value(), "timeout 0 refused");
#ifdef DATA2G_HAVE_RIG
    a = parse({"--rig-model", "999999"});
    check::is_true(app::check(a).value_or("").find("not a model this Hamlib knows") != std::string::npos, "unknown model refused");
    a.rig = false;
    check::is_true(!app::check(a).has_value(), "...but not when the rig is off");
#endif
}

void test_noise_rule() {
    check::current_step = "noise rule";
    check::is_true(parse({}).noise_rule == 1.0, "default 1");
    check::is_true(parse({"--noise-rule", "0.4"}).noise_rule == 0.4, "--noise-rule 0.4");
    check::is_true(parse({"--noise-rule=0"}).noise_rule == 0.0 && !app::check(parse({"--noise-rule=0"})), "0: off, valid");
    check::equal(app::check(parse({"--noise-rule", "-1"})).value_or(""), std::string("--noise-rule: must be 0 (off) or more"),
                 "negative refused");
}

void test_decoder_effort() {
    check::current_step = "decoder effort";
    check::is_true(parse({}).decoder_effort == codes::DEFAULT_ITERS, "default: codes::DEFAULT_ITERS");
    check::is_true(parse({"--decoder-effort", "17"}).decoder_effort == 17 && !app::check(parse({"--decoder-effort=17"})),
                   "--decoder-effort 17: any cap, not only the GUI's steps");
    check::equal(app::check(parse({"--decoder-effort", "0"})).value_or(""), std::string("--decoder-effort: must be 1 or more"),
                 "0 refused");
}

void test_realtime_switch() {
    check::current_step = "realtime";
    check::is_true(parse({}).realtime, "on by default");
    check::is_true(!parse({"--no-realtime"}).realtime, "--no-realtime");
    check::is_true(parse({"--no-realtime", "--realtime"}).realtime, "--realtime");
}

void test_dd_budget() {
    check::current_step = "dd budget";
    check::is_true(parse({}).dd_budget == 1.0, "default 1");
    check::is_true(parse({"--dd-budget", "0.3"}).dd_budget == 0.3, "--dd-budget 0.3");
    check::is_true(parse({"--dd-budget=0"}).dd_budget == 0.0 && !app::check(parse({"--dd-budget=0"})), "0: none, valid");
    check::equal(app::check(parse({"--dd-budget", "-1"})).value_or(""), std::string("--dd-budget: must be 0 (no DD) or more"),
                 "negative refused");
}

void test_cw_id() {
    check::current_step = "cw id";
    check::is_true(parse({}).cw_id == "off" && parse({}).cw_wpm == 20.0, "default off, 20 wpm");
    const app::Args a = parse({"--cw-id", "only", "--cw-wpm", "25"});
    check::is_true(a.cw_id == "only" && a.cw_wpm == 25.0 && !app::check(a), "--cw-id only --cw-wpm 25");
    check::equal(app::check(parse({"--cw-id", "on"})).value_or(""),
                 std::string("--cw-id: invalid choice: 'on' (choose from off, add, only)"), "a bad choice is named");
    check::equal(app::check(parse({"--cw-wpm", "50"})).value_or(""), std::string("--cw-wpm: 15-40"), "too fast");
}

void test_nods() {
    check::current_step = "nods";
    check::is_true(parse({}).nods && !parse({"--no-nods"}).nods && parse({"--no-nods", "--nods"}).nods,
                   "default on, --no-nods, the last wins");
}

void test_channel_estimator() {
    check::current_step = "channel estimator";
    check::equal(parse({}).channel_estimator, std::string("lite"), "lite by default");
    for (const char* v : {"off", "lite", "full"})
        check::is_true(!app::check(parse({"--channel-estimator", v})) && parse({"--channel-estimator", v}).channel_estimator == v, v);
    check::is_true(app::check(parse({"--channel-estimator", "on"})).has_value(), "anything else is refused");
}

void test_rate_margin() {
    check::current_step = "rate margin";
    check::equal(parse({}).rate_margin, 1, "1 (Normal) by default");
    for (int v : {0, 1, 2}) {
        const auto s = std::to_string(v);
        check::is_true(!app::check(parse({"--rate-margin", s.c_str()})) && parse({"--rate-margin", s.c_str()}).rate_margin == v, s);
    }
    check::is_true(app::check(parse({"--rate-margin", "3"})).has_value(), "above 2 is refused");
    check::is_true(app::check(parse({"--rate-margin", "-1"})).has_value(), "below 0 is refused");
}

void test_drop_fronts() {
    check::current_step = "drop fronts";
    check::is_true(parse({}).drop_fronts && !parse({"--no-drop-fronts"}).drop_fronts &&
                       parse({"--no-drop-fronts", "--drop-fronts"}).drop_fronts,
                   "default on, --no-drop-fronts, the last wins");
}

void test_single_carrier() {
    check::current_step = "single carrier";
    check::is_true(parse({}).single_carrier && !parse({"--no-single-carrier"}).single_carrier &&
                       parse({"--no-single-carrier", "--single-carrier"}).single_carrier,
                   "default on, --no-single-carrier, the last wins");
    if (config::PROFILE != "hf") return;
    check::is_true(!app::check(parse({"--broadcast-mode", "sc24-16-r3/4"})), "broadcasts in one, with them on");
    check::is_true(app::check(parse({"--broadcast-mode", "sc24-16-r3/4", "--no-single-carrier"})).has_value(), "refused with them off");
}

void test_tx_const_env() {
    check::current_step = "tx_const_env";
    check::is_true(!parse({}).tx_const_env && parse({"--tx-const-env"}).tx_const_env &&
                       !parse({"--tx-const-env", "--no-tx-const-env"}).tx_const_env,
                   "default off, --tx-const-env, the last wins");
    app::Args saved;
    saved.tx_const_env = true;
    check::is_true(app::from_settings(app::settings_map(saved), app::Args{}).tx_const_env, "survives settings map");
}

void test_busy_sense() {
    check::current_step = "busy_sense";
    check::is_true(parse({}).busy_sense == (config::PROFILE != "fm") && !parse({"--no-busy-sense"}).busy_sense &&
                       parse({"--no-busy-sense", "--busy-sense"}).busy_sense,
                   "default on (off on FM), --no-busy-sense, the last wins");
    app::Args saved;
    saved.busy_sense = false;
    check::is_true(!app::from_settings(app::settings_map(saved), app::Args{}).busy_sense, "survives settings map");
}

}  // namespace

int main() {
    test_rig_flags();
    test_log();
    test_listen();
    test_vara_launch();
    test_tci();
    test_record();
    test_every_flag();
    test_check();
    test_cm108();
    test_no_cat();
    test_noise_rule();
    test_decoder_effort();
    test_dd_budget();
    test_cw_id();
    test_nods();
    test_channel_estimator();
    test_rate_margin();
    test_drop_fronts();
    test_single_carrier();
    test_tx_const_env();
    test_busy_sense();
    test_realtime_switch();
    return check::report("args");
}
