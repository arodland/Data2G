// CM108 PTT on macOS (rig/cm108.hpp): Hamlib's CM108 support is a POSIX
// open() and write() on a hidraw path, which macOS has no equivalent of.
// The chip's HID device is found in the IORegistry and the GPIO report
// sent with IOHIDDeviceSetReport. The device is opened shared, not seized,
// so the system keeps the chip's volume buttons. Issue #430.
//
// A device's path is "DevSrvsID:<registry entry id>", as hidapi spells it:
// IORegistry paths can outgrow io_string_t on deep USB trees. The id is new
// each time the interface is plugged in, like a Linux hidrawN, so what a
// setting saves is Cm108Device::id: "loc:" and the USB LocationID in hex,
// which encodes the bus and port path and stays put across replugs.
//
// iOS (device and simulator) defines __APPLE__ too, but its SDK's IOKit has
// no hid/IOHIDDevice.h. Those targets compile the stubs at the bottom.
#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_OSX

#include "rig/cm108.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/hid/IOHIDDevice.h>
#include <IOKit/hid/IOHIDKeys.h>
#include <mach/mach_error.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "rig/backend.hpp"

namespace data2g::rig {

namespace {

constexpr const char* PATH_PREFIX = "DevSrvsID:";

unsigned number_property(io_service_t s, CFStringRef key) {
    const CFTypeRef v = IORegistryEntryCreateCFProperty(s, key, kCFAllocatorDefault, 0);
    int out = 0;
    if (v != nullptr && CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue(static_cast<CFNumberRef>(v), kCFNumberIntType, &out);
    if (v != nullptr) CFRelease(v);
    return static_cast<unsigned>(out);
}

std::string string_property(io_service_t s, CFStringRef key) {
    const CFTypeRef v = IORegistryEntryCreateCFProperty(s, key, kCFAllocatorDefault, 0);
    char buf[256] = {};
    if (v != nullptr && CFGetTypeID(v) == CFStringGetTypeID())
        CFStringGetCString(static_cast<CFStringRef>(v), buf, sizeof buf, kCFStringEncodingUTF8);
    if (v != nullptr) CFRelease(v);
    return buf;
}

std::string iokit_error(IOReturn r) { return mach_error_string(r); }

}  // namespace

std::vector<Cm108Device> find_cm108_devices(const std::string& /*sysfs*/) {
    std::vector<Cm108Device> found;
    io_iterator_t it = 0;
    // MACH_PORT_NULL: the default main port, on every macOS version. The
    // matching dictionary is consumed.
    if (IOServiceGetMatchingServices(MACH_PORT_NULL, IOServiceMatching(kIOHIDDeviceKey), &it) != KERN_SUCCESS) return found;
    while (const io_service_t s = IOIteratorNext(it)) {
        Cm108Device d;
        d.vendor = number_property(s, CFSTR(kIOHIDVendorIDKey));
        d.product = number_property(s, CFSTR(kIOHIDProductIDKey));
        std::uint64_t id = 0;
        if (is_cm108(d.vendor, d.product) && IORegistryEntryGetRegistryEntryID(s, &id) == KERN_SUCCESS) {
            d.path = PATH_PREFIX + std::to_string(id);
            d.name = string_property(s, CFSTR(kIOHIDProductKey));
            char loc[24];
            std::snprintf(loc, sizeof loc, "loc:%08x", number_property(s, CFSTR(kIOHIDLocationIDKey)));
            d.id = loc;
            found.push_back(std::move(d));
        }
        IOObjectRelease(s);
    }
    IOObjectRelease(it);
    std::sort(found.begin(), found.end(), [](const Cm108Device& a, const Cm108Device& b) { return a.path < b.path; });
    return found;
}

struct Cm108Gpio::Device {
    IOHIDDeviceRef ref = nullptr;
};

Cm108Gpio::Cm108Gpio(const std::string& path, int gpio) : device_(std::make_unique<Device>()), path_(path), gpio_(gpio) {
    const std::string prefix = PATH_PREFIX;
    char* end = nullptr;
    const unsigned long long id =
        path.rfind(prefix, 0) == 0 ? std::strtoull(path.c_str() + prefix.size(), &end, 10) : 0;
    if (id == 0 || end == nullptr || *end != '\0')
        throw RigError("PTT by CM108: " + path + " is not a device path (" + prefix + "N; the settings dialog lists them)");
    const io_service_t s = IOServiceGetMatchingService(MACH_PORT_NULL, IORegistryEntryIDMatching(id));
    if (s == 0) throw RigError("PTT by CM108: could not open " + path + ": no such device (unplugged?)");
    device_->ref = IOHIDDeviceCreate(kCFAllocatorDefault, s);
    IOObjectRelease(s);
    if (device_->ref == nullptr) throw RigError("PTT by CM108: could not open " + path + ": not a HID device");
    const IOReturn r = IOHIDDeviceOpen(device_->ref, kIOHIDOptionsTypeNone);
    if (r != kIOReturnSuccess) {
        CFRelease(device_->ref);
        throw RigError("PTT by CM108: could not open " + path + ": " + iokit_error(r));
    }
    try {
        set(false);
    } catch (const RigError&) {
        IOHIDDeviceClose(device_->ref, kIOHIDOptionsTypeNone);
        CFRelease(device_->ref);
        throw;
    }
}

Cm108Gpio::~Cm108Gpio() {
    try {
        set(false);
    } catch (const RigError&) {
        // Unplugged, most likely: nothing to release and nobody left to tell.
    }
    IOHIDDeviceClose(device_->ref, kIOHIDOptionsTypeNone);
    CFRelease(device_->ref);
}

// Report id 0 means the device numbers none: IOKit takes the report
// without that leading byte.
void Cm108Gpio::set(bool on) {
    const auto report = cm108_report(gpio_, on);
    const IOReturn r = IOHIDDeviceSetReport(device_->ref, kIOHIDReportTypeOutput, report[0], report.data() + 1,
                                            static_cast<CFIndex>(report.size() - 1));
    if (r != kIOReturnSuccess) throw RigError("PTT by CM108: could not write to " + path_ + ": " + iokit_error(r));
}

}  // namespace data2g::rig

#else  // !TARGET_OS_OSX: iOS and the other embedded Apple targets

#include "rig/cm108.hpp"

#include <string>

#include "rig/backend.hpp"

namespace data2g::rig {

std::vector<Cm108Device> find_cm108_devices(const std::string& /*sysfs*/) { return {}; }

struct Cm108Gpio::Device {};

Cm108Gpio::Cm108Gpio(const std::string& path, int gpio) : device_(std::make_unique<Device>()), path_(path), gpio_(gpio) {
    throw RigError("PTT by CM108: GPIO" + std::to_string(gpio_) + " of " + path_ + " cannot be keyed here (no USB HID)");
}

Cm108Gpio::~Cm108Gpio() = default;

void Cm108Gpio::set(bool) { throw RigError("PTT by CM108: cannot be keyed here (no USB HID)"); }

}  // namespace data2g::rig

#endif  // TARGET_OS_OSX
#endif  // __APPLE__
