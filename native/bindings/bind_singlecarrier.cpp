// data2g.singlecarrier over native/core/singlecarrier, for tests/test_native_singlecarrier.py's parity checks.
#include "convert.hpp"
#include "singlecarrier/singlecarrier.hpp"

#include <stdexcept>

namespace data2g::bind {

namespace sc = singlecarrier;

namespace {
const sc::Mode& mode_of(const std::string& name) {
    const auto* m = sc::mode(name);
    if (!m) throw std::invalid_argument("no single-carrier mode " + name);
    return *m;
}
}  // namespace

void bind_singlecarrier(py::module_& m) {
    auto s = m.def_submodule("singlecarrier");
    s.def("known_symbols", [](const std::string& name, int n_cw) { return np(sc::known_symbols(mode_of(name), n_cw)); });
    s.def("burst_seconds", [](const std::string& name, int n_cw) { return sc::burst_seconds(mode_of(name), n_cw); });
    s.def("full_level", [](const std::string& name) { return sc::full_level(mode_of(name)); });
    s.def("modulate_coded", [](const In<std::uint8_t>& coded, const std::string& name, bool with_front) {
        const auto c = mat(coded);
        const auto& mode = mode_of(name);
        std::vector<double> x;
        {
            py::gil_scoped_release go;
            x = sc::modulate_coded(c, mode, with_front);
        }
        return np(x);
    }, py::arg("coded"), py::arg("name"), py::arg("with_front") = true);
    s.def("find_words", [](const In<double>& y, std::int64_t lo, std::int64_t hi, std::optional<double> cfo, int front, double max_s) -> py::object {
        const auto* b = sc::band_of_front(front);
        if (!b) throw std::invalid_argument("not a single-carrier front");
        std::optional<sc::Lock> l;
        {
            py::gil_scoped_release go;
            l = sc::find_words(view(y), lo, hi, cfo, *b, max_s);
        }
        if (!l) return py::none();
        return py::make_tuple(std::string(l->mode->name), l->n_cw, l->start, l->end, l->at, l->cfo, l->score);
    });
    s.def("read_header", [](const In<double>& y, std::int64_t at, double cfo, int front) -> py::object {
        const auto* b = sc::band_of_front(front);
        if (!b) throw std::invalid_argument("not a single-carrier front");
        std::optional<sc::Header> h;
        {
            py::gil_scoped_release go;
            h = sc::read_header(view(y), at, cfo, *b);
        }
        if (!h) return py::none();
        return py::make_tuple(std::string(h->mode->name), h->n_cw, h->at, h->score);
    });
    py::class_<sc::Turbo>(s, "Turbo")
        .def(py::init([](const std::string& name, int n_cw, double cfo) { return std::make_unique<sc::Turbo>(mode_of(name), n_cw, cfo); }))
        .def("first", [](sc::Turbo& t, const In<double>& y, std::int64_t at, bool over) {
            py::gil_scoped_release go;
            t.first(view(y), at, over);
        }, py::arg("y"), py::arg("at"), py::arg("over") = true)
        .def("again", [](sc::Turbo& t, const In<double>& y, std::int64_t at, const In<double>& post, const In<std::uint8_t>& ok) {
            const auto p = mat(post);
            const auto k = vec(ok);
            py::gil_scoped_release go;
            t.again(view(y), at, p, k);
        })
        .def("soft", [](const sc::Turbo& t) { return np(t.soft()); })
        .def_property_readonly("x", [](const sc::Turbo& t) { return np<sc::cf>(t.x()); })
        .def_property_readonly("var", [](const sc::Turbo& t) { return np<float>(t.var()); })
        .def_property_readonly("looked", &sc::Turbo::looked)
        .def_property_readonly("dark_s", &sc::Turbo::dark_s)
        .def_property_readonly("cfo", &sc::Turbo::cfo)
        .def_property_readonly("n0", &sc::Turbo::n0)
        .def_property_readonly("spread", &sc::Turbo::spread_hz);
}

}  // namespace data2g::bind
