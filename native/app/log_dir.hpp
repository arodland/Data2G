// Where the log files go (app/log_file.*), and starting them from the options. QtCore only.
#pragma once

#include <QString>

#include "app/options.hpp"

namespace data2g::app {

// --log-dir's default: "logs" beside the program when the settings file is
// there (one copy per radio) or in a portable copy's folder (it holds a
// data2g-portable file), if it can be written; else the system's place for
// logs. After open_config(), which picks the settings file.
QString default_log_dir();
// Where `a` puts the log files, as an absolute path; empty: it asks for none.
QString log_dir(const Args& a);
// Starts the log files `a` asks for, and sends Qt's messages to the log.
void open_log(const Args& a);
// open_log(to) if its log settings differ from `from`'s.
void update_log(const Args& from, const Args& to);

}  // namespace data2g::app
