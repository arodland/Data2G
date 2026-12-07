// PTT we key ourselves, beside or instead of Hamlib.
//
// Hamlib keys CAT PTT, DTR/RTS on the CAT rig's own serial port (where its
// dtr_state/rts_state hold the other line), and a CM108 on Linux. What it
// can't do is hold the other line on a PTT port of its own: rig.c forces
// both lines low there (and so does its dummy rig, whose port is None, which
// is how a PTT-only station used to be set up). So DTR/RTS on a port of its
// own is a SerialLine, and a CM108 off Linux a Cm108Gpio (rig/cm108.hpp).
//
// keying() is the one place that decides. Part of data2g_core and needs no
// libhamlib; make_rig_backend() (rig/hamlib/hamlib.hpp) puts it together.
#pragma once

#include <memory>
#include <string>

#include "rig/backend.hpp"
#include "rig/config.hpp"

namespace data2g::rig {

// None: nothing keys (VOX). Hamlib: rig_set_ptt. Own: make_ptt_switch().
enum class Keying { None, Hamlib, Own };

// Who keys `c`'s PTT. `cat_serial`: the CAT rig's port is a serial one
// (RigModel::port), so DTR/RTS with no port of their own can share it.
Keying keying(const HamlibConfig& c, bool cat_serial);

// A serial port's DTR or RTS line as PTT. Opening drops the PTT line and
// sets the other one as `other` says (Default: as the OS opened the port,
// which on Linux and macOS raises both); the destructor drops the PTT line
// and closes. Throws RigError naming the port and the OS's reason.
class SerialLine final : public PttSwitch {
public:
    // `line`: PttMethod::Dtr or PttMethod::Rts.
    SerialLine(const std::string& port, PttMethod line, LineState other);
    ~SerialLine() override;
    SerialLine(const SerialLine&) = delete;
    SerialLine& operator=(const SerialLine&) = delete;

    void set(bool on) override;

private:
    struct Port;  // an fd, or a HANDLE
    std::unique_ptr<Port> port_;
    std::string name_;
    bool dtr_;  // the PTT line is DTR (else RTS)
};

// `c`'s own PTT switch (keying() == Own), opened. Throws RigError.
std::unique_ptr<PttSwitch> make_ptt_switch(const HamlibConfig& c);

// No CAT (MODEL_NONE) and our own keying: a backend that only keys. It has
// no dial: frequency_hz() throws.
std::unique_ptr<RigBackend> make_ptt_only_backend(const HamlibConfig& c);

}  // namespace data2g::rig
