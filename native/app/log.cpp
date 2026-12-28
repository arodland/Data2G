#include "log.hpp"

#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>

#include "arq/link.hpp"  // set_log_sink
#include "log_file.hpp"

namespace data2g::app {

std::atomic<int> g_level{INFO};

namespace {

std::mutex g_log_mu;
std::function<void(int, const std::string&)> g_sink;  // g_log_mu
std::unique_ptr<LogFile> g_file;                     // g_log_mu

const char* level_name(int level) {
    switch (level) {
        case DEBUG: return "DEBUG";
        case INFO: return "INFO";
        case WARNING: return "WARNING";
        case ERROR: return "ERROR";
        case CRITICAL: return "CRITICAL";
        default: return "Level";
    }
}

// `s` within `max` bytes, cut between UTF-8 characters and marked.
std::string clipped(std::string s, std::size_t max) {
    if (s.size() <= max) return s;
    const std::string mark = " [cut: " + std::to_string(s.size()) + " bytes]";
    std::size_t n = max - mark.size();
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
    s.resize(n);
    return s + mark;
}

std::string formatted(int level, const std::string& msg, const std::tm& tm, int ms) {
    char stamp[32];
    std::strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", &tm);
    char head[64];
    std::snprintf(head, sizeof head, "%s,%03d %s ", stamp, ms, level_name(level));
    return clipped(head + msg, MAX_LOG_LINE);
}

// Under g_log_mu.
void emit(int level, const std::string& msg, bool console) {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    const std::tm tm = local_tm(std::chrono::system_clock::to_time_t(now));
    const std::string line = formatted(level, msg, tm, static_cast<int>(ms));
    if (console) {
        std::fprintf(stderr, "%s\n", line.c_str());
        if (g_sink) g_sink(level, msg);
    }
    if (!g_file) return;
    try {
        g_file->write(line, tm);
    } catch (const std::exception& e) {  // once a day: LogFile drops lines until the next
        std::fprintf(stderr, "%s\n", formatted(WARNING, std::string("no log file: ") + e.what(), tm, static_cast<int>(ms)).c_str());
    }
}

}  // namespace

// localtime_r is POSIX; MSVC has localtime_s with the arguments swapped.
std::tm local_tm(std::time_t t) {
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    return tm;
}

void log_line(int level, const std::string& msg) {
    if (level < g_level) return;
    std::lock_guard lock(g_log_mu);
    emit(level, msg, true);
}

void log_to_file(int level, const std::string& msg) {
    std::lock_guard lock(g_log_mu);
    emit(level, msg, false);
}

void set_log_file(const std::filesystem::path& dir, const std::string& stem, std::uintmax_t limit) {
    std::string where, error;
    {
        std::lock_guard lock(g_log_mu);
        g_file.reset();
        if (limit == 0) return;
        auto file = std::make_unique<LogFile>(dir, stem, limit);
        try {
            file->open(local_tm(std::time(nullptr)));
            const std::u8string p = std::filesystem::absolute(file->path()).u8string();
            where.assign(p.begin(), p.end());
        } catch (const std::exception& e) {
            const std::u8string p = dir.u8string();
            error = "no log file in " + std::string(p.begin(), p.end()) + ": " + e.what();
        }
        g_file = std::move(file);  // on an error too: it tries again the next day
    }
    if (error.empty()) log_line(INFO, "Data2G " DATA2G_VERSION ", logging to " + where);
    else log_line(WARNING, error);
}

void set_log_sink(std::function<void(int, const std::string&)> sink) {
    std::lock_guard lock(g_log_mu);
    g_sink = std::move(sink);
}

void logf(int level, const char* fmt, ...) {
    if (level < g_level) return;
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    log_line(level, buf);
}

std::optional<int> parse_level(const std::string& s) {
    static const std::map<std::string, int> names = {
        {"DEBUG", DEBUG}, {"INFO", INFO}, {"WARNING", WARNING}, {"WARN", WARNING}, {"ERROR", ERROR}, {"CRITICAL", CRITICAL}, {"FATAL", CRITICAL}};
    std::string u = s;
    for (auto& c : u) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (auto it = names.find(u); it != names.end()) return it->second;
    try {
        std::size_t used = 0;
        const int v = std::stoi(s, &used);
        if (used == s.size()) return v;
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

void install_arq_log() {
    arq::set_log_sink({[](const char*, int level) { return level >= g_level; },
                       [](const char*, int level, const std::string& msg) { log_line(level, msg); }});
}

namespace {
std::atomic<bool> g_quit{false};
extern "C" void on_quit_signal(int) { g_quit = true; }
}  // namespace

void quit_on_signals() {
    std::signal(SIGINT, on_quit_signal);
    std::signal(SIGTERM, on_quit_signal);
#ifndef _WIN32
    std::signal(SIGHUP, on_quit_signal);
    std::signal(SIGPIPE, SIG_IGN);
#endif
}

bool quit_requested() { return g_quit; }

}  // namespace data2g::app
