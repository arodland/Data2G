// The apps' log: Python's basicConfig(format="%(asctime)s %(levelname)s %(message)s"),
// as host.py's main() sets it up, on stderr and in a file
// (app/log_file.*, once set_log_file() names a directory); and the quit signals.
//
// Plain C++ (data2g_applog, no Qt): data2g-host, data2g-gui (through
// data2g_station) and data2g-replay log alike.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace data2g::app {

enum Level { DEBUG = 10, INFO = 20, WARNING = 30, ERROR = 40, CRITICAL = 50 };
extern std::atomic<int> g_level;
// The longest line logged, in bytes; the rest of a longer one is dropped, and the line says so.
constexpr std::size_t MAX_LOG_LINE = 4096;
void log_line(int level, const std::string& msg);
[[gnu::format(printf, 2, 3)]] void logf(int level, const char* fmt, ...);
// Also hands every message logged (without the stderr line's time and level) to `sink`,
// under the log's lock: it must not block or log. Empty: stderr only. A front
// end with no terminal (Android) shows the log this way.
void set_log_sink(std::function<void(int level, const std::string& msg)> sink);
// From here on the log also goes to files in `dir`, kept under `limit` bytes; 0: to none.
// A directory that can't be used is a WARNING, never an error: the station runs without the file.
void set_log_file(const std::filesystem::path& dir, const std::string& stem, std::uintmax_t limit);
// A message for the file alone: one the caller prints itself, in its own form.
void log_to_file(int level, const std::string& msg);
// --log-level's value -> a level; nullopt: not one.
std::optional<int> parse_level(const std::string& s);
// Routes the arq log (sessions, engine) through log_line at g_level.
void install_arq_log();
// SIGINT, SIGTERM and SIGHUP (a closed terminal) set quit_requested() instead of ending the process, so the exit
// path runs and the rig is unkeyed. SIGPIPE is ignored: a pipe or socket whose reader went is an error, not death.
void quit_on_signals();
bool quit_requested();

// localtime_r / localtime_s, whichever this platform has.
std::tm local_tm(std::time_t t);

}  // namespace data2g::app
