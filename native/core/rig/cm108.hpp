// A CM108-family USB sound chip's HID device, for PTT on one of its GPIO
// pins (PttMethod::Cm108).
//
// On Linux Hamlib keys the pin once it has the device's path (its
// cm108_open is open() and a hidraw ioctl); what it cannot do is find that
// path. Its default is /dev/hidraw0, which is the keyboard or mouse as
// often as not. find_cm108_devices() reads sysfs for it.
//
// Hamlib cannot key one on Windows or macOS (its default port there is
// "fixme"), so there Cm108Gpio writes the same HID report through the OS's
// own HID API: cm108_win.cpp (SetupAPI, WriteFile) and cm108_mac.cpp
// (IOKit). Each compiles to nothing on the other platforms. Issue #430.
//
// Part of data2g_core and needs no libhamlib, so a settings page can list
// the devices in any build.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace data2g::rig {

// Whether Hamlib keys the CM108 (Linux), or Cm108Gpio does (Windows, macOS).
#if defined(_WIN32) || defined(__APPLE__)
inline constexpr bool CM108_KEYED_BY_HAMLIB = false;
#else
inline constexpr bool CM108_KEYED_BY_HAMLIB = true;
#endif

struct Cm108Device {
    // What Cm108Gpio and Hamlib open: /dev/hidraw3; a Windows device
    // interface path (\\?\hid#vid_0d8c&pid_013c...); a macOS IORegistry path.
    std::string path;
    std::string name;  // the product: "C-Media Electronics Inc. USB Audio Device"
    unsigned vendor = 0, product = 0;
};

// Whether Hamlib's cm108_open will accept a chip with these USB ids: the
// list in its src/cm108.c (C-Media CM108/108B/109/119/119A/119B and the
// SSS1621/23). Any other device is refused there with -RIG_EINVAL, and is
// left out of find_cm108_devices() on every platform.
bool is_cm108(unsigned vendor, unsigned product);

// Every HID device that is a CM108-family chip, in a stable order (hidraw
// number on Linux). `sysfs` is the sysfs mount, for the tests; unused off
// Linux.
std::vector<Cm108Device> find_cm108_devices(const std::string& sysfs = "/sys");

// The device to key: `configured` if it is set, else the one CM108 found.
// Throws RigError when there is none, or more than one to choose from
// (naming them, so the operator can pick).
std::string resolve_cm108_device(const std::string& configured, const std::string& sysfs = "/sys");

// The output report that sets `gpio` (1..8) high or low and makes it an
// output, report id first: byte for byte what Hamlib's cm108_ptt_set writes.
//   [0] report id 0, [1] 0x00 (write GPIO), [2] pin values, [3] pin
//   directions (1 = output), [4] SPDIF, unused.
std::array<std::uint8_t, 5> cm108_report(int gpio, bool on);

// A CM108's GPIO pin, held open for keying. Opening releases the pin (PTT
// off), as Hamlib's rig_open does; the destructor releases it again and
// closes. Throws RigError naming the device and the OS's reason.
class Cm108Gpio {
public:
    Cm108Gpio(const std::string& path, int gpio);
    ~Cm108Gpio();
    Cm108Gpio(const Cm108Gpio&) = delete;
    Cm108Gpio& operator=(const Cm108Gpio&) = delete;

    void set(bool on);

private:
    struct Device;  // per platform: an fd, a HANDLE, an IOHIDDeviceRef
    std::unique_ptr<Device> device_;
    std::string path_;
    int gpio_;
};

}  // namespace data2g::rig
