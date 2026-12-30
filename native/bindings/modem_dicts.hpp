// bind_modem.cpp's dict conversions, for the other bindings that return modem results.
#pragma once

#include <memory>
#include <optional>

#include "convert.hpp"
#include "cpm/cpm.hpp"
#include "front/front.hpp"
#include "modem/modem.hpp"

namespace data2g::bind {

py::dict modem_lock_dict(const modem::Lock& l);
py::dict modem_received_dict(const modem::Received& r);
modem::Received modem_received_of(const py::dict& r);  // and back: what the decode helpers and neural::estimate read
// a CPM lock as cpm.find's dict, spec by name (bind_receiver.cpp)
py::dict cpm_lock_dict(const cpm::Lock& l);
// front.narrow_head's dict (its header a tuple), or None (bind_front.cpp)
py::object header_obj(const std::optional<front::FloorHeader>& h);  // (mode, n_data, dup, version, reserved), or None
py::object narrow_obj(const std::optional<front::NarrowHead>& h);
std::optional<modem::Accept> modem_accept_of(const py::object& a);
// receive()'s "sc" (scattered pilots): modem::ScInfo and back. A dict without it: nullptr.
std::shared_ptr<const modem::ScInfo> modem_sc_of(const py::dict& r);

}  // namespace data2g::bind
