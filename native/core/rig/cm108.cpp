#include "rig/cm108.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <system_error>
#include <utility>

#include "rig/backend.hpp"

#if !defined(_WIN32) && !defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#endif

namespace data2g::rig {

namespace fs = std::filesystem;

namespace {

#if !defined(_WIN32) && !defined(__APPLE__)
// "HID_ID=0003:00000D8C:0000013C": bus, vendor, product, in hex.
bool parse_hid_id(std::string_view value, unsigned& vendor, unsigned& product) {
    const auto first = value.find(':');
    const auto second = first == std::string_view::npos ? first : value.find(':', first + 1);
    if (second == std::string_view::npos) return false;
    const std::string v(value.substr(first + 1, second - first - 1)), p(value.substr(second + 1));
    char* end = nullptr;
    const unsigned long vv = std::strtoul(v.c_str(), &end, 16);
    if (v.empty() || *end != '\0') return false;
    const unsigned long pv = std::strtoul(p.c_str(), &end, 16);
    if (p.empty() || *end != '\0') return false;
    vendor = static_cast<unsigned>(vv);
    product = static_cast<unsigned>(pv);
    return true;
}

// The USB device a hidraw node hangs off, as sysfs places it:
// .../usb1/1-1/1-1.4/1-1.4:1.3/0003:0D8C:013C.0005 (device) is interface
// 1-1.4:1.3 of USB device 1-1.4. Empty: not on USB.
fs::path usb_device(const fs::path& hid) {
    std::error_code ec;
    const fs::path real = fs::canonical(hid, ec);
    if (ec) return {};
    const fs::path iface = real.parent_path();
    if (iface.filename().string().find(':') == std::string::npos) return {};
    return iface.parent_path();
}

// The ALSA card on the same USB device: <usb>/<interface>/sound/cardN/id.
std::string alsa_card(const fs::path& usb) {
    std::error_code ec;
    for (const auto& iface : fs::directory_iterator(usb, ec)) {
        std::error_code ec2;
        for (const auto& card : fs::directory_iterator(iface.path() / "sound", ec2)) {
            if (card.path().filename().string().rfind("card", 0) != 0) continue;
            std::string id;
            if (std::ifstream in(card.path() / "id"); in && std::getline(in, id) && !id.empty()) return id;
        }
    }
    return {};
}

// hidraw10 after hidraw9, as /dev lists them.
int hidraw_number(const std::string& name) {
    constexpr std::string_view prefix = "hidraw";
    if (name.rfind(prefix, 0) != 0) return -1;
    return std::atoi(name.c_str() + prefix.size());
}

#endif

}  // namespace

bool is_cm108(unsigned vendor, unsigned product) {
    if (vendor == 0x0d8c)
        return (product >= 0x0008 && product <= 0x000f) || product == 0x0012 || product == 0x0013 || product == 0x013a ||
               product == 0x013c;
    if (vendor == 0x0c76) return product == 0x1605 || product == 0x1607 || product == 0x160b;
    return false;
}

std::array<std::uint8_t, 5> cm108_report(int gpio, bool on) {
    const auto bit = static_cast<std::uint8_t>(1u << (gpio - 1));
    return {0x00, 0x00, on ? bit : std::uint8_t{0}, bit, 0x00};
}

std::string Cm108Device::label() const {
    std::string where = card.empty() ? "" : "card " + card + ", ";
#if defined(_WIN32)
    // The path is the id here, and long: its instance part tells two apart.
    const auto a = id.find('#'), b = a == std::string::npos ? a : id.find('#', a + 1),
               c = b == std::string::npos ? b : id.find('#', b + 1);
    where += "USB " + (c == std::string::npos ? id : id.substr(b + 1, c - b - 1));
#else
    where += "USB " + id;
#endif
    return (name.empty() ? std::string("CM108") : name) + " (" + where + ")";
}

std::string resolve_cm108_device(const std::string& configured, const std::string& sysfs) {
    const auto found = find_cm108_devices(sysfs);
    const auto names = [&found] {
        std::string all;
        for (const auto& d : found) all += (all.empty() ? "" : ", ") + d.label();
        return all;
    };
    if (!configured.empty()) {
        for (const auto& d : found)
            if (d.id == configured || d.path == configured) return d.path;
        std::error_code ec;
        if (fs::exists(configured, ec)) return configured;  // a path, as Hamlib takes one (and the tests' plain file)
        throw RigError("PTT by CM108: " + configured + " is not plugged in (unplugged, or moved to another USB port?)" +
                       (found.empty() ? std::string("; no CM108 sound interface found") : "; found: " + names()));
    }
    if (found.size() == 1) return found.front().path;
    if (found.empty()) throw RigError("PTT by CM108: no CM108 sound interface found (is it plugged in?)");
    throw RigError("PTT by CM108: more than one CM108 sound interface (" + names() + "); choose the one to key");
}

#if !defined(_WIN32) && !defined(__APPLE__)
std::vector<Cm108Device> find_cm108_devices(const std::string& sysfs) {
    std::vector<Cm108Device> found;
    std::error_code ec;
    const fs::path cls = fs::path(sysfs) / "class" / "hidraw";
    if (!fs::is_directory(cls, ec)) return found;
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(cls, ec)) names.push_back(e.path().filename().string());
    std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
        return hidraw_number(a) < hidraw_number(b);
    });
    for (const std::string& n : names) {
        std::ifstream uevent(cls / n / "device" / "uevent");
        if (!uevent) continue;
        Cm108Device d;
        bool have_id = false;
        for (std::string line; std::getline(uevent, line);) {
            if (line.rfind("HID_ID=", 0) == 0) have_id = parse_hid_id(std::string_view(line).substr(7), d.vendor, d.product);
            else if (line.rfind("HID_NAME=", 0) == 0) d.name = line.substr(9);
        }
        if (!have_id || !is_cm108(d.vendor, d.product)) continue;
        d.path = "/dev/" + n;
        const fs::path usb = usb_device(cls / n / "device");
        d.id = usb.empty() ? d.path : usb.filename().string();
        if (!usb.empty()) d.card = alsa_card(usb);
        found.push_back(std::move(d));
    }
    return found;
}

// Hamlib keys it here, but this is the same open() and write() as its
// cm108.c, and keeps the class testable on Linux (tests/test_rig_cm108.cpp).
struct Cm108Gpio::Device {
    int fd = -1;
};

Cm108Gpio::Cm108Gpio(const std::string& path, int gpio) : device_(std::make_unique<Device>()), path_(path), gpio_(gpio) {
    device_->fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
    if (device_->fd < 0) throw RigError("PTT by CM108: could not open " + path + ": " + std::strerror(errno));
    try {
        set(false);
    } catch (const RigError&) {
        ::close(device_->fd);
        throw;
    }
}

Cm108Gpio::~Cm108Gpio() {
    try {
        set(false);
    } catch (const RigError&) {
        // Unplugged, most likely: nothing to release and nobody left to tell.
    }
    ::close(device_->fd);
}

void Cm108Gpio::set(bool on) {
    const auto report = cm108_report(gpio_, on);
    if (::write(device_->fd, report.data(), report.size()) != static_cast<ssize_t>(report.size()))
        throw RigError("PTT by CM108: could not write to " + path_ + ": " + std::strerror(errno));
}
#endif

}  // namespace data2g::rig
