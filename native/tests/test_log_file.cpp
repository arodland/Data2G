// The log on disk (app/log_file.*, app/log.*): when a new file starts, which
// old ones go, and what happens when the directory is shared or unusable.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>

#include "app/log.hpp"
#include "app/log_file.hpp"
#include "check.hpp"

using namespace data2g;
namespace fs = std::filesystem;
using Names = std::set<std::string>;

namespace {

constexpr std::uintmax_t LIMIT = 1000;  // files of 500 bytes
const std::string LINE(99, 'x');        // 100 with its newline: five to a file

std::tm date(int day) {
    std::tm t{};
    t.tm_year = 126, t.tm_mon = 11, t.tm_mday = day;  // December 2026
    return t;
}

fs::path fresh(const std::string& name) {
    const fs::path d = fs::temp_directory_path() / ("data2g_test_log_" + std::to_string(std::time(nullptr))) / name;
    fs::remove_all(d);
    return d;
}

Names names(const fs::path& d) {
    Names out;
    for (const auto& e : fs::directory_iterator(d)) out.insert(e.path().filename().string());
    return out;
}

std::string text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

void put(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << s;
}

void test_rotation() {
    check::current_step = "rotation";
    const fs::path d = fresh("rotation");
    app::LogFile f(d, "data2g", LIMIT);
    for (int i = 0; i < 5; ++i) f.write(LINE, date(1));
    check::is_true(names(d) == Names{"data2g-20261201-001.log"}, "five lines fill one file");
    f.write(LINE, date(1));
    check::is_true(names(d) == Names{"data2g-20261201-001.log", "data2g-20261201-002.log"}, "the sixth starts another");
    check::equal(text(d / "data2g-20261201-001.log").size(), std::size_t{500}, "cut between lines");
    f.write(LINE, date(2));
    // 001 and 002 are 600 bytes, over half the limit: the oldest goes
    check::is_true(names(d) == Names{"data2g-20261201-002.log", "data2g-20261202-001.log"}, "a new day, a new file; the oldest deleted");
    for (int i = 0; i < 200; ++i) {
        f.write(LINE, date(3 + i / 50));
        std::uintmax_t total = 0;
        for (const auto& e : fs::directory_iterator(d)) total += e.file_size();
        if (total > LIMIT) return check::fail("limit", std::to_string(total) + " bytes after line " + std::to_string(i));
    }
    check::is_true(names(d).count("data2g-20261206-010.log") == 1, "numbers go on past the deleted files");
}

void test_restart() {
    check::current_step = "restart";
    const fs::path d = fresh("restart");
    app::LogFile(d, "data2g", LIMIT).write("one", date(1));
    app::LogFile(d, "data2g", LIMIT).write("two", date(1));
    check::equal(text(d / "data2g-20261201-001.log"), std::string("one\ntwo\n"), "a restart appends");
    put(d / "data2g-20261201-001.log", "cut sho");
    app::LogFile(d, "data2g", LIMIT).write("three", date(1));
    check::equal(text(d / "data2g-20261201-001.log"), std::string("cut sho\nthree\n"), "after a line cut short, on a line of its own");
}

void test_other_files() {
    check::current_step = "other files";
    const fs::path d = fresh("others");
    const std::string big(5000, 'x');
    const Names keep = {"notes.txt", "data2g.conf", "other-20260101-001.log", "data2g-2026-001.log", "data2g-20260101.log",
                        "data2g-20260101-001.txt", "data2g-20260101-99999999999999999999.log"};
    for (const auto& n : keep) put(d / n, big);
    put(d / "data2g-radio2-20260101-001.log", big);  // another settings file's: the limit is the directory's
    app::LogFile(d, "data2g", LIMIT).write(LINE, date(1));
    Names want = keep;
    want.insert("data2g-20261201-001.log");
    check::is_true(names(d) == want, "only our own logs are deleted");
}

void test_two_writers() {
    check::current_step = "two writers";
    const fs::path d = fresh("two");
    app::LogFile a(d, "data2g", LIMIT), b(d, "data2g", LIMIT);
    a.write("a", date(1));
    b.write("b", date(1));
    check::equal(text(d / "data2g-20261201-001.log"), std::string("a\n"), "the first has its file");
    check::equal(text(d / "data2g-20261201-002.log"), std::string("b\n"), "the second takes the next");
    for (int i = 0; i < 4; ++i) a.write(LINE, date(1));  // 402 bytes, still open
    for (int i = 0; i < 40; ++i) b.write(LINE, date(1));
    check::is_true(names(d).count("data2g-20261201-001.log") == 1, "a file in use is not deleted");
}

void test_join() {
    check::current_step = "join";
    const fs::path d = fresh("join"), out = fresh("joined.txt");
    const auto joins = [&](const fs::path& to) {
        try {
            app::join_logs(d, to);
        } catch (const std::runtime_error&) {
            return false;
        }
        return true;
    };
    check::is_true(!joins(out), "no directory: an error");
    put(d / "data2g-20261202-001.log", "c\n");
    put(d / "data2g-20261201-002.log", "b\n");
    put(d / "data2g-20261201-001.log", "a\n");
    put(d / "data2g-20261201-003.log", "");
    put(d / "notes.txt", "not a log\n");
    app::LogFile f(d, "data2g", LIMIT);
    f.write("d", date(2));  // still open
    put(out, "an earlier, longer copy of the log\n");
    check::is_true(joins(out), "joined");
    check::equal(text(out), std::string("a\nb\nc\nd\n"), "every log, oldest first, over an empty one, the open one too");
    check::is_true(!joins(d / "missing" / "out.txt"), "nowhere to write: an error");
}

void test_unusable() {
    check::current_step = "unusable directory";
    const fs::path d = fresh("unusable");
    put(d, "a file where the directory should be");
    app::LogFile f(d, "data2g", LIMIT);
    const auto fails = [&](int day) {
        try {
            f.write("x", date(day));
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    check::is_true(fails(1), "an error");
    check::is_true(!fails(1), "reported once");
    fs::remove(d);
    check::is_true(!fails(2), "tried again the next day");
    check::equal(text(d / "data2g-20261202-001.log"), std::string("x\n"), "and written");
}

void test_log_line() {
    check::current_step = "log_line";
    const fs::path d = fresh("log_line");
    app::set_log_file(d, "data2g", 64 * 1024);
    app::log_line(app::DEBUG, "below the level");
    app::log_line(app::INFO, "hello");
    std::string longest;
    while (longest.size() < 3 * app::MAX_LOG_LINE) longest += "\xC3\xA9";  // two bytes each
    app::log_line(app::ERROR, longest);
    app::set_log_file(d, "data2g", 0);  // closed
    app::log_line(app::INFO, "after");
    const auto files = names(d);
    check::equal(files.size(), std::size_t{1}, "one file");
    const std::string s = text(d / *files.begin());
    check::is_true(s.find(", logging to ") != s.npos && s.find(" INFO hello\n") != s.npos, "the lines, stamped");
    check::is_true(s.find("below") == s.npos && s.find("after") == s.npos, "not below the level, nor once off");
    const std::string last = s.substr(s.rfind('\n', s.size() - 2) + 1);
    check::is_true(last.size() <= app::MAX_LOG_LINE + 1 && last.size() > app::MAX_LOG_LINE - 4, "a long line cut to the maximum");
    const auto mark = last.find(" [cut: ");
    check::is_true(mark != last.npos && last[mark - 1] == '\xA9', "marked, and cut between characters");
    app::set_log_file(d / *files.begin(), "data2g", 64 * 1024);  // not a directory
    app::log_line(app::INFO, "still running");
    app::set_log_file(d, "data2g", 0);
}

}  // namespace

int main() {
    check::report_crashes_instead_of_prompting();
    test_rotation();
    test_restart();
    test_other_files();
    test_two_writers();
    test_join();
    test_unusable();
    test_log_line();
    std::error_code ec;
    fs::remove_all(fresh("x").parent_path(), ec);
    return check::report("test_log_file");
}
