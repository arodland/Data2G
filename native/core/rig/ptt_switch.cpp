#include "rig/ptt_switch.hpp"

#include <utility>

#include "rig/cm108.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#endif

namespace data2g::rig {

Keying keying(const HamlibConfig& c, bool cat_serial) {
    switch (c.ptt_method) {
        case PttMethod::Vox: return Keying::None;
        case PttMethod::Cat: return Keying::Hamlib;
        case PttMethod::Dtr:
        case PttMethod::Rts: {
            const bool cat_port = c.ptt_device.empty() || c.ptt_device == c.device;
            return c.model != MODEL_NONE && cat_serial && cat_port ? Keying::Hamlib : Keying::Own;
        }
        case PttMethod::Cm108: return CM108_KEYED_BY_HAMLIB ? Keying::Hamlib : Keying::Own;
    }
    return Keying::None;
}

#ifdef _WIN32
struct SerialLine::Port {
    HANDLE handle = INVALID_HANDLE_VALUE;
};

namespace {
std::string last_error() {
    const DWORD code = GetLastError();
    char* text = nullptr;
    FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0,
                   reinterpret_cast<char*>(&text), 0, nullptr);
    std::string out = text != nullptr ? text : "error " + std::to_string(code);
    LocalFree(text);
    while (!out.empty() && (out.back() == '\r' || out.back() == '\n' || out.back() == '.' || out.back() == ' ')) out.pop_back();
    return out;
}
}  // namespace

SerialLine::SerialLine(const std::string& port, PttMethod line, LineState other)
    : port_(std::make_unique<Port>()), name_(port), dtr_(line == PttMethod::Dtr) {
    // COM10 and up open only as \\.\COM10; the prefix does no harm below that.
    const std::string path = port.rfind("\\\\", 0) == 0 ? port : "\\\\.\\" + port;
    port_->handle = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (port_->handle == INVALID_HANDLE_VALUE) throw RigError("PTT by serial line: could not open " + port + ": " + last_error());
    try {
        set(false);
        if (other != LineState::Default) {
            const DWORD f = dtr_ ? (other == LineState::High ? SETRTS : CLRRTS) : (other == LineState::High ? SETDTR : CLRDTR);
            if (!EscapeCommFunction(port_->handle, f))
                throw RigError("PTT by serial line: could not set " + std::string(dtr_ ? "RTS" : "DTR") + " on " + port + ": " +
                               last_error());
        }
    } catch (const RigError&) {
        CloseHandle(port_->handle);
        throw;
    }
}

SerialLine::~SerialLine() {
    try {
        set(false);
    } catch (const RigError&) {
        // Unplugged, most likely: nothing to release and nobody left to tell.
    }
    CloseHandle(port_->handle);
}

void SerialLine::set(bool on) {
    const DWORD f = dtr_ ? (on ? SETDTR : CLRDTR) : (on ? SETRTS : CLRRTS);
    if (!EscapeCommFunction(port_->handle, f))
        throw RigError("PTT by serial line: could not set " + std::string(dtr_ ? "DTR" : "RTS") + " on " + name_ + ": " + last_error());
}
#else
struct SerialLine::Port {
    int fd = -1;
};

namespace {
// TIOCMBIS (on) or TIOCMBIC (off) for one modem line.
bool set_line(int fd, int bit, bool on) { return ::ioctl(fd, on ? TIOCMBIS : TIOCMBIC, &bit) == 0; }
}  // namespace

SerialLine::SerialLine(const std::string& port, PttMethod line, LineState other)
    : port_(std::make_unique<Port>()), name_(port), dtr_(line == PttMethod::Dtr) {
    // Non-blocking: a port waiting on carrier (CLOCAL off) would hang open().
    port_->fd = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (port_->fd < 0) throw RigError("PTT by serial line: could not open " + port + ": " + std::strerror(errno));
    try {
        set(false);
        if (other != LineState::Default && !set_line(port_->fd, dtr_ ? TIOCM_RTS : TIOCM_DTR, other == LineState::High))
            throw RigError("PTT by serial line: could not set " + std::string(dtr_ ? "RTS" : "DTR") + " on " + port + ": " +
                           std::strerror(errno));
    } catch (const RigError&) {
        ::close(port_->fd);
        throw;
    }
}

SerialLine::~SerialLine() {
    try {
        set(false);
    } catch (const RigError&) {
        // Unplugged, most likely: nothing to release and nobody left to tell.
    }
    ::close(port_->fd);
}

void SerialLine::set(bool on) {
    if (!set_line(port_->fd, dtr_ ? TIOCM_DTR : TIOCM_RTS, on))
        throw RigError("PTT by serial line: could not set " + std::string(dtr_ ? "DTR" : "RTS") + " on " + name_ + ": " +
                       std::strerror(errno));
}
#endif

std::unique_ptr<PttSwitch> make_ptt_switch(const HamlibConfig& c) {
    switch (c.ptt_method) {
        case PttMethod::Dtr: return std::make_unique<SerialLine>(c.ptt_device, PttMethod::Dtr, c.rts);
        case PttMethod::Rts: return std::make_unique<SerialLine>(c.ptt_device, PttMethod::Rts, c.dtr);
        case PttMethod::Cm108: return std::make_unique<Cm108Gpio>(resolve_cm108_device(c.cm108_device), c.ptt_gpio);
        case PttMethod::Vox:
        case PttMethod::Cat: break;
    }
    throw RigError("no PTT line of our own to key");
}

namespace {

class PttOnlyBackend final : public RigBackend {
public:
    explicit PttOnlyBackend(HamlibConfig c) : config_(std::move(c)) {}

    void open() override {
        if (!switch_) switch_ = make_ptt_switch(config_);
    }
    void close() noexcept override { switch_.reset(); }  // releases the line
    void set_ptt(bool on) override {
        if (!switch_) throw RigError("PTT is not open");
        switch_->set(on);
    }
    double frequency_hz() override { throw RigError("no CAT rig: the dial frequency is unknown"); }
    std::string description() const override {
        switch (config_.ptt_method) {
            case PttMethod::Dtr: return "PTT on DTR of " + config_.ptt_device;
            case PttMethod::Rts: return "PTT on RTS of " + config_.ptt_device;
            case PttMethod::Cm108:
                return "PTT on GPIO" + std::to_string(config_.ptt_gpio) + " of " +
                       (config_.cm108_device.empty() ? std::string("the CM108") : config_.cm108_device);
            default: return "no PTT";
        }
    }

private:
    HamlibConfig config_;
    std::unique_ptr<PttSwitch> switch_;
};

}  // namespace

std::unique_ptr<RigBackend> make_ptt_only_backend(const HamlibConfig& c) { return std::make_unique<PttOnlyBackend>(c); }

}  // namespace data2g::rig
