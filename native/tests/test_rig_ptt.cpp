// PTT we key ourselves (rig/ptt_switch.hpp): who keys for each setup, and
// a serial line's errors. No libhamlib and no serial port: the lines
// themselves are checked on real interfaces.

#include <string>

#include "check.hpp"
#include "rig/backend.hpp"
#include "rig/cm108.hpp"
#include "rig/ptt_switch.hpp"

#if !defined(_WIN32)
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>
#endif

using namespace data2g;
using rig::Keying;
using rig::PttMethod;

namespace {

rig::HamlibConfig setup(int model, PttMethod method, const std::string& ptt_device = "") {
    rig::HamlibConfig c;
    c.model = model;
    c.device = "/dev/ttyUSB0";
    c.ptt_method = method;
    c.ptt_device = ptt_device;
    return c;
}

void test_keying() {
    check::current_step = "keying";
    constexpr int IC7300 = 3073;
    check::is_true(rig::keying(setup(rig::MODEL_NONE, PttMethod::Vox), false) == Keying::None, "no CAT, VOX: nothing keys");
    check::is_true(rig::keying(setup(IC7300, PttMethod::Cat), true) == Keying::Hamlib, "CAT PTT: Hamlib");
    check::is_true(rig::keying(setup(IC7300, PttMethod::Rts), true) == Keying::Hamlib, "RTS on the CAT port: Hamlib");
    check::is_true(rig::keying(setup(IC7300, PttMethod::Dtr, "/dev/ttyUSB0"), true) == Keying::Hamlib,
                   "DTR on the CAT port, named: Hamlib");
    check::is_true(rig::keying(setup(IC7300, PttMethod::Rts, "/dev/ttyUSB1"), true) == Keying::Own,
                   "RTS on a port of its own: ours (Hamlib can't hold the other line)");
    check::is_true(rig::keying(setup(rig::MODEL_NET_RIGCTL, PttMethod::Rts, "/dev/ttyUSB1"), false) == Keying::Own,
                   "RTS beside a network rig: ours");
    check::is_true(rig::keying(setup(rig::MODEL_NONE, PttMethod::Dtr, "COM5"), false) == Keying::Own, "no CAT, DTR: ours");
    const Keying cm108 = rig::CM108_KEYED_BY_HAMLIB ? Keying::Hamlib : Keying::Own;
    check::is_true(rig::keying(setup(rig::MODEL_NONE, PttMethod::Cm108), false) == cm108, "no CAT, CM108: Hamlib on Linux only");
    check::is_true(rig::keying(setup(IC7300, PttMethod::Cm108), true) == cm108, "CAT and a CM108: the same");
}

std::string open_error(const rig::HamlibConfig& c) {
    try {
        rig::make_ptt_only_backend(c)->open();
    } catch (const rig::RigError& e) {
        return e.what();
    }
    return {};
}

void test_serial_errors() {
    check::current_step = "serial errors";
    const std::string missing = open_error(setup(rig::MODEL_NONE, PttMethod::Rts, "/nonexistent/data2g-tty"));
    check::is_true(missing.find("could not open /nonexistent/data2g-tty") != std::string::npos, "a missing port: named: " + missing);
#if !defined(_WIN32)
    // A pty opens but has no modem lines: the PTT line can't be dropped.
    const int master = posix_openpt(O_RDWR | O_NOCTTY);
    check::is_true(master >= 0 && grantpt(master) == 0 && unlockpt(master) == 0, "a pty");
    if (master >= 0) {
        const std::string pty = ptsname(master);
        const std::string e = open_error(setup(rig::MODEL_NONE, PttMethod::Dtr, pty));
        check::is_true(e.find("could not set DTR on " + pty) != std::string::npos, "no modem lines: says which: " + e);
        close(master);
    }
#endif
}

void test_ptt_only() {
    check::current_step = "ptt only";
    const auto b = rig::make_ptt_only_backend(setup(rig::MODEL_NONE, PttMethod::Rts, "COM7"));
    check::equal(b->description(), std::string("PTT on RTS of COM7"), "description");
    bool threw = false;
    try {
        b->set_ptt(true);
    } catch (const rig::RigError&) {
        threw = true;
    }
    check::is_true(threw, "keying before open: an error, not a crash");
    std::string dial;
    try {
        b->frequency_hz();
    } catch (const rig::RigError& e) {
        dial = e.what();
    }
    check::is_true(dial.find("no CAT") != std::string::npos, "no dial without CAT: " + dial);
}

}  // namespace

int main() {
    test_keying();
    test_serial_errors();
    test_ptt_only();
    return check::report("rig_ptt");
}
