// data2g.neural over native/core/neural.
#include "convert.hpp"
#include "modem_dicts.hpp"
#include "neural/neural.hpp"

namespace data2g::bind {

void bind_neural(py::module_& m) {
    auto n = m.def_submodule("neural");
    n.def("estimate", [](const py::dict& r, const In<double>& audio, const std::string& setting) {
        const auto rx = modem_received_of(r);
        const auto x = vec(audio);
        std::pair<Mat<modem::cd>, Mat<double>> out;
        {
            py::gil_scoped_release nogil;
            out = neural::estimate(rx, x, setting);
        }
        const std::vector<py::ssize_t> shape{-1, config::DATA_SYMS_PER_FRAME, static_cast<py::ssize_t>(out.first.cols)};
        return py::make_tuple(np(out.first).reshape(shape), np(out.second).reshape(shape));
    }, py::arg("r"), py::arg("audio"), py::arg("setting"));
}

}  // namespace data2g::bind
