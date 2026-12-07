// CM108 PTT on Windows (rig/cm108.hpp): Hamlib's CM108 support is a POSIX
// open() and write() on a hidraw path, which Windows has no equivalent of.
// The chip's HID collection is found with SetupAPI and the GPIO report
// written with WriteFile, which the HID class driver sends as a SET_REPORT
// (the CM108 has no interrupt OUT endpoint). Nothing to install: Windows'
// own HID driver binds the interface. Issue #430.
#ifdef _WIN32

#include "rig/cm108.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// After windows.h, which they need.
#include <setupapi.h>
#include <hidsdi.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "rig/backend.hpp"

namespace data2g::rig {

namespace {

std::string utf8(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(static_cast<std::size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    s.resize(static_cast<std::size_t>(n - 1));  // the terminator
    return s;
}

std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<std::size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    w.resize(static_cast<std::size_t>(n - 1));
    return w;
}

// GetLastError() as Windows words it, on one line.
std::string last_error() {
    const DWORD code = GetLastError();
    wchar_t* text = nullptr;
    FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0,
                   reinterpret_cast<wchar_t*>(&text), 0, nullptr);
    std::string out = text != nullptr ? utf8(text) : "error " + std::to_string(code);
    LocalFree(text);
    while (!out.empty() && (out.back() == '\r' || out.back() == '\n' || out.back() == '.' || out.back() == ' ')) out.pop_back();
    return out;
}

// The output report length of the HID collection open on `h`, report id
// byte included (5 on a CM108); 0 if it has none or can't say.
std::size_t output_report_length(HANDLE h) {
    PHIDP_PREPARSED_DATA pp = nullptr;
    if (!HidD_GetPreparsedData(h, &pp)) return 0;
    HIDP_CAPS caps{};
    const bool ok = HidP_GetCaps(pp, &caps) == HIDP_STATUS_SUCCESS;
    HidD_FreePreparsedData(pp);
    return ok ? caps.OutputReportByteLength : 0;
}

constexpr std::size_t REPORT_SIZE = std::tuple_size_v<decltype(cm108_report(1, false))>;

}  // namespace

std::vector<Cm108Device> find_cm108_devices(const std::string& /*sysfs*/) {
    std::vector<Cm108Device> found;
    GUID hid_guid;
    HidD_GetHidGuid(&hid_guid);
    const HDEVINFO set = SetupDiGetClassDevsW(&hid_guid, nullptr, nullptr, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
    if (set == INVALID_HANDLE_VALUE) return found;
    SP_DEVICE_INTERFACE_DATA iface{};
    iface.cbSize = sizeof iface;
    for (DWORD i = 0; SetupDiEnumDeviceInterfaces(set, nullptr, &hid_guid, i, &iface); ++i) {
        DWORD size = 0;
        SetupDiGetDeviceInterfaceDetailW(set, &iface, nullptr, 0, &size, nullptr);
        if (size < sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W)) continue;
        // DWORD-aligned, as the struct needs.
        std::vector<DWORD> buf((size + sizeof(DWORD) - 1) / sizeof(DWORD));
        auto* detail = reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_W*>(buf.data());
        detail->cbSize = sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W);
        if (!SetupDiGetDeviceInterfaceDetailW(set, &iface, detail, size, nullptr, nullptr)) continue;
        // No access asked: enough for ids and caps, and it opens even the
        // keyboards and mice Windows holds exclusively.
        const HANDLE h = CreateFileW(detail->DevicePath, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        HIDD_ATTRIBUTES attr{};
        attr.Size = sizeof attr;
        // The output length too: a chip with more than one HID collection
        // takes the GPIO report on only one of them.
        if (HidD_GetAttributes(h, &attr) && is_cm108(attr.VendorID, attr.ProductID) && output_report_length(h) >= REPORT_SIZE) {
            Cm108Device d;
            d.path = utf8(detail->DevicePath);
            d.id = d.path;  // stable: the instance part comes from the USB port (no serial number)
            d.vendor = attr.VendorID;
            d.product = attr.ProductID;
            wchar_t name[256] = {};
            if (HidD_GetProductString(h, name, sizeof name - sizeof name[0])) d.name = utf8(name);
            found.push_back(std::move(d));
        }
        CloseHandle(h);
    }
    SetupDiDestroyDeviceInfoList(set);
    std::sort(found.begin(), found.end(), [](const Cm108Device& a, const Cm108Device& b) { return a.path < b.path; });
    return found;
}

struct Cm108Gpio::Device {
    HANDLE handle = INVALID_HANDLE_VALUE;
    std::size_t report_length = 0;  // what WriteFile must be given, exactly
};

Cm108Gpio::Cm108Gpio(const std::string& path, int gpio) : device_(std::make_unique<Device>()), path_(path), gpio_(gpio) {
    device_->handle =
        CreateFileW(wide(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (device_->handle == INVALID_HANDLE_VALUE) throw RigError("PTT by CM108: could not open " + path + ": " + last_error());
    device_->report_length = output_report_length(device_->handle);
    if (device_->report_length < REPORT_SIZE) {
        CloseHandle(device_->handle);
        throw RigError("PTT by CM108: " + path + " takes no GPIO report (not a CM108's HID device)");
    }
    try {
        set(false);
    } catch (const RigError&) {
        CloseHandle(device_->handle);
        throw;
    }
}

Cm108Gpio::~Cm108Gpio() {
    try {
        set(false);
    } catch (const RigError&) {
        // Unplugged, most likely: nothing to release and nobody left to tell.
    }
    CloseHandle(device_->handle);
}

void Cm108Gpio::set(bool on) {
    const auto report = cm108_report(gpio_, on);
    std::vector<std::uint8_t> buf(device_->report_length, 0);
    std::copy(report.begin(), report.end(), buf.begin());
    DWORD written = 0;
    if (!WriteFile(device_->handle, buf.data(), static_cast<DWORD>(buf.size()), &written, nullptr) || written != buf.size())
        throw RigError("PTT by CM108: could not write to " + path_ + ": " + last_error());
}

}  // namespace data2g::rig

#endif  // _WIN32
