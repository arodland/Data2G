// A CM108 sound interface's HID device (rig/cm108.hpp): finding it, against
// a sysfs tree built in a temporary directory, and the GPIO report, written
// to a plain file. No device, no libhamlib.

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "check.hpp"
#include "rig/backend.hpp"
#include "rig/cm108.hpp"

using namespace data2g;
namespace fs = std::filesystem;

namespace {

void test_ids() {
    check::current_step = "ids";
    check::is_true(rig::is_cm108(0x0d8c, 0x000c) && rig::is_cm108(0x0d8c, 0x013c) && rig::is_cm108(0x0d8c, 0x0012),
                   "C-Media CM108, CM119B, CM119");
    check::is_true(rig::is_cm108(0x0c76, 0x1607), "SSS1623");
    check::is_true(!rig::is_cm108(0x0d8c, 0x0014) && !rig::is_cm108(0x046d, 0xc52b), "others: not a CM108 (Hamlib refuses them)");
}

// Hamlib's cm108_ptt_set bytes: report id, write-GPIO, values, directions, SPDIF.
void test_report() {
    check::current_step = "report";
    using R = std::array<std::uint8_t, 5>;
    check::is_true(rig::cm108_report(3, true) == R{0x00, 0x00, 0x04, 0x04, 0x00}, "GPIO3 on: bit 2 high and an output");
    check::is_true(rig::cm108_report(3, false) == R{0x00, 0x00, 0x00, 0x04, 0x00}, "GPIO3 off: low, still an output");
    for (int gpio = 1; gpio <= 8; ++gpio) {
        const auto r = rig::cm108_report(gpio, true);
        check::is_true(r[2] == (1u << (gpio - 1)) && r[3] == r[2], "GPIO" + std::to_string(gpio) + ": its own bit");
    }
}

// sysfs and a POSIX file: Linux (and the other Unixes). Windows and macOS
// enumerate the real devices; their keying is checked on air (#430).
#if !defined(_WIN32) && !defined(__APPLE__)

// <root>/class/hidraw/<name>/device/uevent, as the kernel writes it. With a
// USB port, `device` is a link into <root>/devices/.../<usb>/<usb>:1.3/, as
// sysfs lays it out, and `card` (if any) an ALSA card on interface 1.0.
void add_hidraw(const fs::path& root, const std::string& name, const std::string& hid_id, const std::string& hid_name,
                const std::string& usb = "", const std::string& card = "") {
    const fs::path link = root / "class" / "hidraw" / name / "device";
    fs::path dir = link;
    if (!usb.empty()) {
        const fs::path dev = root / "devices" / "usb1" / usb;
        dir = dev / (usb + ":1.3") / ("0003:0D8C:013C." + name);
        if (!card.empty()) {
            fs::create_directories(dev / (usb + ":1.0") / "sound" / "card2");
            std::ofstream(dev / (usb + ":1.0") / "sound" / "card2" / "id") << card << "\n";
        }
        fs::create_directories(link.parent_path());
    }
    fs::create_directories(dir);
    if (dir != link) fs::create_directory_symlink(dir, link);
    std::ofstream(dir / "uevent") << "DRIVER=hid-generic\nHID_ID=" << hid_id << "\nHID_NAME=" << hid_name
                                  << "\nHID_PHYS=usb-0000:00:14.0-2/input3\n";
}

fs::path fresh_root(const std::string& name) {
    const fs::path root = fs::temp_directory_path() / ("data2g-test-cm108-" + name);
    fs::remove_all(root);
    fs::create_directories(root);
    return root;
}

std::string error_of(const std::string& configured, const fs::path& root) {
    try {
        rig::resolve_cm108_device(configured, root.string());
    } catch (const rig::RigError& e) {
        return e.what();
    }
    return {};
}

void test_find() {
    check::current_step = "find";
    const fs::path root = fresh_root("find");
    check::is_true(rig::find_cm108_devices(root.string()).empty(), "no hidraw class: none");
    add_hidraw(root, "hidraw0", "0003:0000046D:0000C52B", "Logitech USB Receiver");
    add_hidraw(root, "hidraw10", "0003:00000D8C:00000012", "C-Media Electronics Inc. USB Audio Device");
    add_hidraw(root, "hidraw2", "0003:00000D8C:0000013C", "C-Media Electronics Inc. USB PnP Sound Device");
    fs::create_directories(root / "class" / "hidraw" / "hidraw3" / "device");  // no uevent: skipped
    const auto found = rig::find_cm108_devices(root.string());
    check::equal(found.size(), std::size_t{2}, "two CM108s, the receiver left out");
    if (found.size() == 2) {
        check::equal(found[0].path, std::string("/dev/hidraw2"), "hidraw order: 2 before 10");
        check::equal(found[1].path, std::string("/dev/hidraw10"), "...then 10");
        check::equal(found[0].name, std::string("C-Media Electronics Inc. USB PnP Sound Device"), "HID_NAME read");
        check::is_true(found[0].vendor == 0x0d8c && found[0].product == 0x013c, "ids parsed as hex");
        check::equal(found[0].id, std::string("/dev/hidraw2"), "not on USB (as sysfs lays it out): the path is the id");
    }
    add_hidraw(root, "hidraw5", "0003:00000D8C:0000013C", "C-Media Electronics Inc. USB Audio Device", "1-1.4", "Device_1");
    add_hidraw(root, "hidraw6", "0003:00000D8C:0000013C", "C-Media Electronics Inc. USB Audio Device", "3-2");
    const auto usb = rig::find_cm108_devices(root.string());
    check::equal(usb.size(), std::size_t{4}, "two more on USB");
    if (usb.size() == 4) {
        check::is_true(usb[1].id == "1-1.4" && usb[1].card == "Device_1", "id: the USB port; its ALSA card");
        check::is_true(usb[2].id == "3-2" && usb[2].card.empty(), "no card on the device: none");
        check::equal(usb[1].label(), std::string("C-Media Electronics Inc. USB Audio Device (card Device_1, USB 1-1.4)"), "label");
    }
    fs::remove_all(root);
}

void test_resolve() {
    check::current_step = "resolve";
    const fs::path root = fresh_root("resolve");
    const std::string kept = (root / "hidraw7").string();
    std::ofstream(kept).close();
    check::equal(rig::resolve_cm108_device(kept, root.string()), kept, "a given path that exists is kept");
    check::is_true(error_of("", root).find("no CM108") != std::string::npos, "none plugged in: says so");
    check::is_true(error_of("1-1.4", root).find("1-1.4 is not plugged in") != std::string::npos, "a port with none on it: says so");
    add_hidraw(root, "hidraw1", "0003:00000D8C:0000000C", "C-Media Electronics Inc. USB Audio Device");
    check::equal(rig::resolve_cm108_device("", root.string()), std::string("/dev/hidraw1"), "one plugged in: that one");
    add_hidraw(root, "hidraw4", "0003:00000D8C:0000013A", "TOADs DI", "1-1.4");
    const std::string two = error_of("", root);
    check::is_true(two.find("USB /dev/hidraw1") != std::string::npos && two.find("TOADs DI (USB 1-1.4)") != std::string::npos,
                   "two plugged in: both named: " + two);
    check::equal(rig::resolve_cm108_device("1-1.4", root.string()), std::string("/dev/hidraw4"), "by its USB port: its path");
    check::equal(rig::resolve_cm108_device("/dev/hidraw4", root.string()), std::string("/dev/hidraw4"), "by its path, plugged in");
    fs::remove_all(root);
}

// Cm108Gpio's POSIX implementation (Hamlib keys on Linux, but the
// contract is the Windows and macOS ones'): opening releases the pin, set
// writes one report, the destructor releases it again.
void test_gpio_file() {
    check::current_step = "gpio file";
    const fs::path file = fresh_root("gpio") / "hidraw";
    std::ofstream(file).close();
    {
        rig::Cm108Gpio gpio(file.string(), 3);
        gpio.set(true);
    }
    std::ifstream in(file, std::ios::binary);
    const std::vector<std::uint8_t> got{std::istreambuf_iterator<char>(in), {}};
    const std::vector<std::uint8_t> want{0, 0, 0, 4, 0, 0, 0, 4, 4, 0, 0, 0, 0, 4, 0};
    check::is_true(got == want, "off at open, on, off at close");
    std::string error;
    try {
        rig::Cm108Gpio missing((file.parent_path() / "nonexistent").string(), 3);
    } catch (const rig::RigError& e) {
        error = e.what();
    }
    check::is_true(error.find("nonexistent") != std::string::npos, "a missing device: an error naming it: " + error);
    fs::remove_all(file.parent_path());
}
#endif

}  // namespace

int main() {
    test_ids();
    test_report();
#if !defined(_WIN32) && !defined(__APPLE__)
    test_find();
    test_resolve();
    test_gpio_file();
#endif
    return check::report("rig_cm108");
}
