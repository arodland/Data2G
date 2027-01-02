// data2g.movable and data2g.arq.place (FM): the movable bands, and where the receiver asks for them.
#include "arq/place.hpp"
#include "arq/probe.hpp"
#include "arq_convert.hpp"
#include "movable/movable.hpp"

namespace data2g::bind {

namespace mv = movable;
namespace pl = arq::place;
using pl::Path;

mv::Layout layout_of(const py::handle& o) {
    return mv::layout(o.attr("low").cast<int>(), o.attr("top").cast<int>(), mv::symbol(o.attr("symbol").cast<std::string>()), o.attr("code").cast<std::string>());
}

py::object layout_py(const mv::Layout& l) {
    return py::module_::import("data2g.movable").attr("Layout")(l.low, l.top, std::string(mv::name(l.symbol)), std::string(l.spec->name));
}

py::dict movable_lock_dict(const mv::Lock& l) {
    py::dict d;
    d["family"] = "movable";
    d["layout"] = l.layout ? layout_py(*l.layout) : py::none();
    d["spec"] = l.layout ? py::object(py::str(std::string(l.layout->spec->name))) : py::none();
    d["n_cw"] = l.n_cw;
    d["start"] = l.start;
    d["at"] = l.at;
    d["end"] = l.end;
    d["score"] = l.score;
    d["cfo"] = l.cfo;
    d["band"] = std::string(mv::OPENING);
    return d;
}

static mv::Lock lock_of(const py::dict& d) {
    mv::Lock l;
    l.layout = layout_of(d["layout"]);
    l.n_cw = d["n_cw"].cast<int>();
    l.at = d["at"].cast<std::int64_t>();
    l.start = d.contains("start") ? d["start"].cast<std::int64_t>() : l.at - mv::opening_samples();
    l.end = d.contains("end") ? d["end"].cast<std::int64_t>() : l.at + mv::data_samples(*l.layout, l.n_cw);
    l.score = d.contains("score") ? d["score"].cast<double>() : 0.0;
    return l;
}

py::dict movable_received_dict(const mv::Received& r) {
    py::dict d = movable_lock_dict(r);
    d["llr"] = np(r.llr);
    d["ready"] = r.ready;
    d["snr"] = np(r.snr);
    d["symbol_noise"] = np(r.symbol_noise);
    d["clock_ppm"] = r.clock_ppm;
    return d;
}

mv::Received movable_received_of(const py::dict& d) {
    mv::Received r;
    static_cast<mv::Lock&>(r) = lock_of(d);
    r.llr = mat(d["llr"].cast<In<double>>());
    r.ready = d["ready"].cast<int>();
    r.snr = vec(d["snr"].cast<In<double>>());
    r.symbol_noise = vec(d["symbol_noise"].cast<In<double>>());
    return r;
}

std::optional<pl::Place> place_of(const py::handle& o) {
    if (o.is_none()) return std::nullopt;
    return pl::Place{o.attr("low").cast<int>(), o.attr("top").cast<int>(), mv::symbol(o.attr("symbol").cast<std::string>()), o.attr("tilt").cast<double>(),
                     o.attr("back").cast<double>()};
}

py::object place_py(const std::optional<pl::Place>& p) {
    if (!p) return py::none();
    return py::module_::import("data2g.arq.place").attr("Place")(p->low, p->top, std::string(mv::name(p->symbol)), p->tilt, p->back);
}

static arq::probe::Stretch stretch_of(const py::handle& s) {
    const auto v = [&](const char* k) { return vec(s[k].cast<In<double>>()); };
    return {v("sig"), v("noise"), v("hole")};
}

arq::probe::Analysis analysis_of(const py::dict& d) {
    arq::probe::Analysis a;
    a.sound = stretch_of(d["sound"]);
    std::size_t i = 0;
    for (auto s : d["steps"]) a.steps.at(i++) = stretch_of(s);
    return a;
}

py::dict analysis_py(const arq::probe::Analysis& a) {
    const auto one = [](const arq::probe::Stretch& s) {
        return py::dict(py::arg("sig") = np(s.sig), py::arg("noise") = np(s.noise), py::arg("hole") = np(s.hole));
    };
    py::list steps;
    for (const auto& s : a.steps) steps.append(one(s));
    return py::dict(py::arg("sound") = one(a.sound), py::arg("steps") = steps);
}

std::optional<Path> path_of(const py::handle& o) {
    if (o.is_none()) return std::nullopt;
    if (py::isinstance<Path>(o)) return o.cast<Path>();
    Path p;  // place.py's
    p.density = vec(o.attr("density").cast<In<double>>());
    p.levels = vec(o.attr("levels").cast<In<double>>());
    p.distortion = vec(o.attr("distortion").cast<In<double>>());
    p.sounded = o.attr("sounded").cast<bool>();
    p.shift = o.attr("shift").cast<double>();
    p.worse = o.attr("worse").cast<double>();
    p.roof = o.attr("roof").cast<double>();
    p.used = place_of(o.attr("used"));
    return p;
}

void bind_movable(py::module_& m) {
    auto v = m.def_submodule("movable", "data2g.movable");
    v.def("find", [](const In<double>& x) -> py::object {
        try {
            const auto l = mv::find(view(x));
            return l ? py::object(movable_lock_dict(*l)) : py::none();
        } catch (const modem::SyncError& e) {
            throw py::value_error(e.what());
        }
    });
    v.def("soft", [](const In<double>& x, const py::dict& got, bool partial) {
        const auto l = lock_of(got);
        std::optional<mv::Received> r;
        try {
            py::gil_scoped_release nogil;
            r = mv::soft(view(x), l, partial);
        } catch (const modem::SyncError& e) {
            throw py::value_error(e.what());
        }
        return movable_received_dict(*r);
    }, py::arg("x"), py::arg("got"), py::arg("partial") = false);
    v.def("pilots_there", [](const In<double>& x, const py::dict& got) { return mv::pilots_there(view(x), lock_of(got)); });
    v.def("modulate_coded", [](const In<std::uint8_t>& coded, const py::object& lay, double tilt, double level) {
        const auto c = mat(coded);
        return np(mv::modulate_coded([&](int i) { return std::vector<std::uint8_t>(c[static_cast<std::size_t>(i)], c[static_cast<std::size_t>(i)] + c.cols); },
                                     static_cast<int>(c.rows), layout_of(lay), tilt, level));
    }, py::arg("coded"), py::arg("lay"), py::arg("tilt_db_oct") = 0.0, py::arg("level_db") = 0.0);
    v.def("plain", [](int cap, const std::string& code) { return layout_py(mv::plain(cap, code)); });
    v.def("burst_seconds", [](const py::object& l, int n) { return mv::burst_seconds(layout_of(l), n); });
    v.def("deal", [](const py::object& l, int n) { return mv::deal(layout_of(l), n); });
    v.def("groups", [](const py::object& l, int n) { return mv::groups(layout_of(l), n); });
    v.def("ready", [](const py::object& l, int n) { return mv::ready(layout_of(l), n); });
    v.def("shape", [](const py::object& l, int n) { return mv::shape(layout_of(l), n); });
    v.def("tilt", [](const py::object& l, double db) { return np(mv::tilt(layout_of(l), db)); });

    auto p = m.def_submodule("place", "data2g.arq.place");
    p.def("plain", [](int cap) { return place_py(pl::plain(cap)); });
    p.def("pack", [](const py::object& o, bool sound, bool late, bool known) { return pyb(pl::pack(place_of(o), sound, late, known)); },
          py::arg("place"), py::arg("sound") = false, py::arg("late") = false, py::arg("known") = false);
    p.def("unpack", [](const py::bytes& b) {
        try {
            const auto r = pl::unpack(bytes_of(b));
            return py::make_tuple(place_py(r.place), r.sound, r.late, r.known);
        } catch (const std::invalid_argument& e) {
            throw py::value_error(e.what());
        }
    });
    p.def("seconds", [](const py::object& o, const std::string& code, int n) { return pl::seconds(place_of(o), code, n); });
    p.def("short_step", [](const py::object& o, const std::string& code, int n) { return std::string(pl::short_step(*place_of(o), code, n)); });
    p.def("level_db", [](const py::object& o) { return place_of(o)->level_db(); });
    py::class_<Path>(p, "Path")
        .def_static("guess", &Path::guess)
        .def_static("heard", [](const py::dict& a) { return Path::heard(analysis_of(a)); })
        .def_static("of", [](const py::object& o) { return *path_of(o); })
        .def_property_readonly("density", [](const Path& s) { return np(s.density); })
        .def_property_readonly("levels", [](const Path& s) { return np(s.levels); })
        .def_property_readonly("distortion", [](const Path& s) { return np(s.distortion); })
        .def_readwrite("sounded", &Path::sounded)
        .def_readwrite("shift", &Path::shift)
        .def_readwrite("worse", &Path::worse)
        .def_readwrite("roof", &Path::roof)
        .def_property("used", [](const Path& s) { return place_py(s.used); }, [](Path& s, const py::object& o) { s.used = place_of(o); })
        .def("snr_db", [](const Path& s, const py::object& o) { return np(s.snr_db(*place_of(o))); })
        .def("snr_w", &Path::snr_w)
        .def("choose", [](const Path& s, bool fading, double most) { return place_py(s.choose(fading, most)); }, py::arg("fading"),
             py::arg("most_hz") = std::numeric_limits<double>::infinity())
        .def("burst", [](Path& s, const py::object& o, const In<double>& snr, bool steady) { s.burst(*place_of(o), view(snr), steady); })
        .def("ordinary", &Path::ordinary, py::arg("snr_est"), py::arg("steady") = true)
        .def("odds", [](const Path& s, const std::string& code, const py::object& o, bool fading, double boost) { return s.odds(code, *place_of(o), fading, boost); },
             py::arg("code"), py::arg("place"), py::arg("fading"), py::arg("boost_db") = 0.0)
        .def("mi", [](const Path& s, const py::object& o) {
            py::dict d;
            const auto mi = s.mi(*place_of(o));
            for (std::size_t i = 0; i < arq::CONSTS.size(); ++i) d[py::str("mi_" + std::string(arq::CONSTS[i]))] = mi[i];
            return d;
        })
        .def("__str__", &Path::str);
}

}  // namespace data2g::bind
