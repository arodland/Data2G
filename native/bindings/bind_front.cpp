// data2g.front over native/core/front, for tests/test_native_front.py's parity checks.
#include "convert.hpp"
#include "front/front.hpp"
#include "modem_dicts.hpp"

#include <stdexcept>

namespace data2g::bind {

namespace {
const cpm::Grid& front_grid(const std::string& name) {
    if (name == front::OFDM_GRID.name) return front::OFDM_GRID;
    const auto* g = cpm::grid(name);
    if (!g) throw std::invalid_argument("no grid " + name);
    return *g;
}

py::dict hit_dict(const front::Hit& h) {
    static const char* kinds[] = {"ofdm", "floor", "mid", "narrow"};
    return py::dict(py::arg("kind") = kinds[static_cast<int>(h.kind)], py::arg("index") = h.index,
                    py::arg("start") = h.start, py::arg("cfo") = h.cfo, py::arg("score") = h.score,
                    py::arg("lam") = h.lam);
}


front::Hit hit_of(const py::dict& d) {
    const auto k = d["kind"].cast<std::string>();
    const front::Kind kind = k == "ofdm" ? front::Kind::ofdm : k == "floor" ? front::Kind::floor
                             : k == "mid" ? front::Kind::mid : front::Kind::narrow;
    return {kind, d["index"].cast<int>(), d["start"].cast<std::int64_t>(), d["cfo"].cast<double>(),
            d["score"].cast<double>(), d["lam"].cast<double>()};
}

py::object lock_obj(const std::optional<cpm::Lock>& l) { return l ? py::object(cpm_lock_dict(*l)) : py::object(py::none()); }

std::vector<std::string_view> grid_names(const std::vector<std::string>& names) {
    std::vector<std::string_view> out;
    for (const auto& n : names) {
        const auto* g = cpm::grid(n);
        if (!g) throw std::invalid_argument("no grid " + n);
        out.push_back(g->name);
    }
    return out;
}

front::FloorHeader header_of(int mode, int n_data, bool dup, int version, int reserved) {
    return {mode, n_data, dup, version, reserved};
}
}  // namespace

py::object header_obj(const std::optional<front::FloorHeader>& h) {
    if (!h) return py::none();
    return py::make_tuple(h->mode, h->n_data, h->dup, h->version, h->reserved);
}

py::object narrow_obj(const std::optional<front::NarrowHead>& h) {
    if (!h) return py::none();
    return py::dict(py::arg("header") = header_obj(h->header), py::arg("head") = h->head, py::arg("cfo") = h->cfo,
                    py::arg("score") = h->score);
}

void bind_front(py::module_& m) {
    auto f = m.def_submodule("front");
    f.def("scan", [](const In<double>& x, std::int64_t lo, std::optional<std::int64_t> hi, bool narrow) {
        py::list out;
        for (const auto& h : front::scan(view(x), lo, hi.value_or(-1), nullptr, 0, narrow)) out.append(hit_dict(h));
        return out;
    }, py::arg("x"), py::arg("lo") = 0, py::arg("hi") = py::none(), py::arg("narrow") = false);
    f.def("lam", [](const std::string& g, const In<std::uint8_t>& pat, const In<double>& x, std::int64_t s0,
                    double cfo) { return front::lam(front_grid(g), view(pat), view(x), s0, cfo); });
    f.def("refine", [](const std::string& g, const In<std::uint8_t>& pat, const In<double>& x, std::int64_t s0,
                       double cfo) {
        const auto r = front::refine(front_grid(g), view(pat), view(x), s0, cfo);
        return py::make_tuple(r.first, r.second);
    });
    f.def("crc8", [](int v) { return front::crc8(v); });
    f.def("floor_header_tones", [](int mode, int n_data, bool dup, int version, int reserved) {
        const auto t = front::floor_header_tones(header_of(mode, n_data, dup, version, reserved));
        return np<std::uint8_t>(std::span<const std::uint8_t>(t));
    }, py::arg("mode"), py::arg("n_data"), py::arg("dup"), py::arg("version") = 0, py::arg("reserved") = 0);
    f.def("read_floor_head", [](const In<double>& x, std::optional<std::int64_t> s1, std::optional<std::int64_t> s2,
                                double cfo) {
        const auto r = front::read_floor_head(view(x), s1, s2, cfo);
        return py::make_tuple(header_obj(r.header), r.score, r.margin);
    });
    f.def("narrow_header_tones", [](int mode, int n_data, bool dup, int version, int reserved) {
        const auto t = front::narrow_header_tones(header_of(mode, n_data, dup, version, reserved));
        return np<std::uint8_t>(std::span<const std::uint8_t>(t));
    }, py::arg("mode"), py::arg("n_data"), py::arg("dup"), py::arg("version") = 0, py::arg("reserved") = 0);
    f.def("read_narrow_head", [](const In<double>& x, std::int64_t s, double cfo) {
        const auto r = front::read_narrow_head(view(x), s, cfo);
        return py::make_tuple(header_obj(r.header), r.score, r.margin);
    });
    f.def("narrow_head", [](const In<double>& x, const py::dict& hit) {
        return narrow_obj(front::narrow_head(view(x), hit_of(hit)));
    });
    f.def("hold_s", [](int mode, int n_data, bool dup, int version, int reserved, bool narrow) {
        return front::hold_s(header_of(mode, n_data, dup, version, reserved), narrow);
    });
    f.def("unknown_head", [](const In<double>& x, const py::dict& hit) {
        return narrow_obj(front::unknown_head(view(x), hit_of(hit)));
    });
    f.def("floor_header_for", [](const std::string& spec, int n_data, bool dup, std::optional<int> connect_hash) {
        const auto* s = cpm::spec(spec);
        if (!s) throw std::invalid_argument("no spec " + spec);
        return header_obj(front::floor_header_for(*s, n_data, dup, connect_hash));
    }, py::arg("spec"), py::arg("n_data"), py::arg("dup"), py::arg("connect_hash") = py::none());
    f.def("prime_score", [](const In<double>& x, std::int64_t lo, std::int64_t hi, double cfo) {
        const auto [sc, hit] = front::prime_score(view(x), lo, hi, cfo);
        return py::make_tuple(sc, hit ? py::object(hit_dict(*hit)) : py::object(py::none()));
    });
    f.def("enabled", &front::enabled);
    f.def("floor_lock", [](const In<double>& x, const py::dict& hit, bool calls) {
        return lock_obj(front::floor_lock(view(x), hit_of(hit), front::FLOOR_LLR, front::FLOOR_MARGIN, calls));
    }, py::arg("x"), py::arg("hit"), py::arg("calls") = false);
    f.def("light_lock", [](const In<double>& x, const py::dict& hit, int copies) {
        return lock_obj(front::light_lock(view(x), hit_of(hit), copies));
    }, py::arg("x"), py::arg("hit"), py::arg("copies") = 1);
    f.def("prime_lock", [](const In<double>& x, std::int64_t lo, std::int64_t hi, double cfo) {
        return lock_obj(front::prime_lock(view(x), lo, hi, cfo));
    });
    f.def("prime_need", [](const std::vector<std::string>& grids) { return front::prime_need(grid_names(grids)); });
    f.def("prime_any", [](const In<double>& x, std::int64_t lo, std::int64_t hi, double cfo,
                          const std::vector<std::string>& grids) {
        return lock_obj(front::prime_any(view(x), lo, hi, cfo, grid_names(grids)));
    });
    f.def("ofdm_samples", &front::ofdm_samples);
    f.def("floor_head_samples", &front::floor_head_samples);
    f.def("band_front", [](const std::string& b) { return front::band_front(b); });
}

}  // namespace data2g::bind
