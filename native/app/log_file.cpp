#include "log_file.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <share.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace data2g::app {

namespace fs = std::filesystem;

namespace {

constexpr std::string_view PREFIX = "data2g", SUFFIX = ".log";
constexpr std::size_t DATE_DIGITS = 8, MAX_NUMBER_DIGITS = 9;  // 9: fits an int
constexpr int MAX_BUSY = 100;  // files in use by other programs passed over before giving up

struct Entry {
    std::string stem;
    int day, number;
    fs::path path;
};

// A file name's parts; nullopt: not one of our logs.
std::optional<Entry> parse_name(const fs::path& path) {
    const std::u8string u = path.filename().u8string();
    std::string_view s(reinterpret_cast<const char*>(u.data()), u.size());
    if (!s.starts_with(PREFIX) || !s.ends_with(SUFFIX)) return std::nullopt;
    s.remove_suffix(SUFFIX.size());
    const auto digits = [&s]() -> std::string_view {  // takes "-DIGITS" off the end; empty: none there
        const auto dash = s.rfind('-');
        if (dash == s.npos) return {};
        const auto d = s.substr(dash + 1);
        if (d.empty() || d.size() > MAX_NUMBER_DIGITS || d.find_first_not_of("0123456789") != d.npos) return {};
        s = s.substr(0, dash);
        return d;
    };
    const auto number = digits(), day = digits();
    if (number.empty() || day.size() != DATE_DIGITS) return std::nullopt;
    return Entry{std::string(s), std::stoi(std::string(day)), std::stoi(std::string(number)), path};
}

std::vector<Entry> logs(const fs::path& dir) {
    std::vector<Entry> out;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code type_ec;
        if (!it->is_regular_file(type_ec)) continue;
        if (auto e = parse_name(it->path())) out.push_back(std::move(*e));
    }
    return out;
}

void sort_oldest_first(std::vector<Entry>& v) {
    std::sort(v.begin(), v.end(), [](const Entry& a, const Entry& b) { return std::pair(a.day, a.number) < std::pair(b.day, b.number); });
}

std::uintmax_t size_of(const fs::path& p) {
    std::error_code ec;
    const auto n = fs::file_size(p, ec);
    return ec ? 0 : n;
}

// For append, with no other writer. nullptr: another program has it. Throws when it can't be opened at all.
std::FILE* open_exclusive(const fs::path& p) {
#ifdef _WIN32
    // Others may read it, not write or delete it. N: child processes don't inherit it.
    if (std::FILE* f = _wfsopen(p.c_str(), L"a+bN", _SH_DENYWR)) return f;
    const int err = errno;
    std::error_code ec;
    if (err == EACCES && fs::exists(p, ec)) return nullptr;
#else
    const int fd = ::open(p.c_str(), O_RDWR | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
    if (fd >= 0) {
        const bool busy = ::flock(fd, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK;  // other errors: a filesystem without locks
        struct stat st {};
        if (busy || ::fstat(fd, &st) != 0 || st.st_nlink == 0) {  // no links: pruned by another program since we opened it
            ::close(fd);
            return nullptr;
        }
        if (std::FILE* f = ::fdopen(fd, "a+b")) return f;
    }
    const int err = errno;
    if (fd >= 0) ::close(fd);
#endif
    throw std::runtime_error(std::strerror(err));
}

// Deletes a closed log; false: in use, or not ours to delete.
bool remove_closed(const fs::path& p) {
    std::error_code ec;
#ifndef _WIN32  // Windows refuses to delete an open file; elsewhere the writer's lock says so
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = (::flock(fd, LOCK_EX | LOCK_NB) == 0 || errno != EWOULDBLOCK) && fs::remove(p, ec);
    ::close(fd);
    return ok;
#else
    return fs::remove(p, ec);
#endif
}

// Whether the last line was cut short (a power failure, a full disk).
bool ends_mid_line(std::FILE* f) {
    if (std::fseek(f, -1, SEEK_END) != 0) return false;  // empty
    const int c = std::fgetc(f);
    std::fseek(f, 0, SEEK_END);  // C wants a seek between a read and a write
    return c != EOF && c != '\n';
}

}  // namespace

LogFile::LogFile(fs::path dir, std::string stem, std::uintmax_t limit)
    : dir_(std::move(dir)), stem_(std::move(stem)), half_(limit / 2) {}

void LogFile::prepare(std::uintmax_t bytes, const std::tm& now) {
    const int day = (now.tm_year + 1900) * 10000 + (now.tm_mon + 1) * 100 + now.tm_mday;
    if (day == day_ && (!f_ || size_ + bytes <= half_)) return;  // (no file: it failed today)
    f_.reset();
    day_ = day;
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec) throw std::runtime_error(ec.message());

    int number = 1;
    for (const Entry& e : logs(dir_))
        if (e.stem == stem_ && e.day == day) number = std::max(number, e.number);
    for (int busy = 0; busy < MAX_BUSY; ++number) {
        char tail[32];
        std::snprintf(tail, sizeof tail, "-%08d-%03d", day, number);
        const std::string name = stem_ + tail + std::string(SUFFIX);
        path_ = dir_ / fs::path(std::u8string(name.begin(), name.end()));
        size_ = size_of(path_);
        if (size_ > 0 && size_ + bytes > half_) continue;  // full: the next number
        f_.reset(open_exclusive(path_));
        if (f_) break;
        ++busy;
    }
    if (!f_) throw std::runtime_error("every log file is in use");
    if (ends_mid_line(f_.get())) size_ += std::fwrite("\n", 1, 1, f_.get());
    prune();
}

void LogFile::prune() {
    std::vector<Entry> others = logs(dir_);
    std::erase_if(others, [this](const Entry& e) { return e.path == path_; });
    sort_oldest_first(others);
    std::uintmax_t total = 0;
    for (const Entry& e : others) total += size_of(e.path);
    for (const Entry& e : others) {
        if (total <= half_) break;
        const std::uintmax_t n = size_of(e.path);
        if (remove_closed(e.path)) total -= std::min(n, total);
    }
}

void LogFile::write(const std::string& line, const std::tm& now) {
    const std::string s = line + '\n';
    prepare(s.size(), now);
    if (!f_) return;
    errno = 0;
    if (std::fwrite(s.data(), 1, s.size(), f_.get()) != s.size() || std::fflush(f_.get()) != 0) {
        const int err = errno;
        f_.reset();
        throw std::runtime_error(std::strerror(err));
    }
    size_ += s.size();
}

void join_logs(const fs::path& dir, const fs::path& out) {
    std::vector<Entry> files = logs(dir);
    if (files.empty()) throw std::runtime_error("no log files");
    sort_oldest_first(files);
    std::ofstream to(out, std::ios::binary | std::ios::trunc);
    for (const Entry& e : files) {
        std::ifstream from(e.path, std::ios::binary);
        // One pruned since the listing is passed over; and streaming an empty file would set failbit on `to`.
        if (from && from.peek() != std::ifstream::traits_type::eof()) to << from.rdbuf();
    }
    to.close();
    if (!to) throw std::runtime_error("can't write " + out.filename().string());
}

}  // namespace data2g::app
