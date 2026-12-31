// The log on disk (#603): STEM-YYYYMMDD-NNN.log files in one directory, a new
// one each day and before a line that would take the current one past half the
// directory's limit. Opening a file deletes the oldest others until they fit
// in the other half, so one program's directory stays under the limit.
//
// A file has one writer. Programs sharing a directory each write their own
// (the next number), and none deletes a file another has open.
#pragma once

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <memory>
#include <string>

namespace data2g::app {

class LogFile {
public:
    // `stem` starts with "data2g": only such files are counted and deleted. `limit` is in bytes.
    LogFile(std::filesystem::path dir, std::string stem, std::uintmax_t limit);

    // Appends `line` and a newline, and flushes. The date is `now`'s. Throws
    // std::runtime_error when the file can't be opened or written: once, then
    // it drops lines until the next day, when it tries again.
    void write(const std::string& line, const std::tm& now);
    // Opens (creating, rotating and pruning as due) without writing a line.
    void open(const std::tm& now) { prepare(0, now); }
    const std::filesystem::path& path() const { return path_; }  // the current file

private:
    void prepare(std::uintmax_t bytes, const std::tm& now);
    void prune();

    struct Close {
        void operator()(std::FILE* f) const { std::fclose(f); }
    };
    std::filesystem::path dir_, path_;
    std::string stem_;
    std::uintmax_t half_, size_ = 0;
    int day_ = 0;  // the date (YYYYMMDD) of the current file, or of the failure when there is none
    std::unique_ptr<std::FILE, Close> f_;
};

// Every log file in `dir`, oldest first, as one file at `out` (replaced). They may
// be in use. Throws std::runtime_error when there are none or `out` can't be written.
void join_logs(const std::filesystem::path& dir, const std::filesystem::path& out);

}  // namespace data2g::app
