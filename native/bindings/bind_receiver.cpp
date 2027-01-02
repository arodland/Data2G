// data2g.receiver: search_span, receive_any, NoiseProfile and the streaming
// Receiver. Results are Python's dicts with submodes / CPM specs by name
// (tests/native_subs/receiver.py restores the spec objects); events are (kind, dict).
#include "arq_convert.hpp"
#include "convert.hpp"
#include "modem_dicts.hpp"
#include "receiver/noise_profile.hpp"
#include "receiver/receiver.hpp"

namespace data2g::bind {

namespace {

// Names as views into the static tables (the core keeps string_views).
std::vector<std::string_view> grid_views(const std::vector<std::string>& names) {
    std::vector<std::string_view> out;
    for (const auto& n : names) {
        const auto* g = cpm::grid(n);
        if (!g) throw py::key_error("no CPM grid " + n);
        out.push_back(g->name);
    }
    return out;
}

std::vector<std::string_view> band_views(const std::vector<std::string>& names) {
    std::vector<std::string_view> out;
    for (const auto& n : names) out.push_back(config::band(n).name);
    return out;
}

modem::Accept accept_or_all(const py::object& a) {
    auto acc = modem_accept_of(a);
    if (!acc) throw py::type_error("Receiver needs an Accept");
    return *acc;
}

}  // namespace

py::dict cpm_lock_dict(const cpm::Lock& l) {
    py::dict d;
    d["spec"] = std::string(l.spec->name);
    d["n_data"] = l.n_data;
    d["dup"] = l.dup;
    d["start"] = l.start;
    d["cfo"] = l.cfo;
    d["score"] = l.score;
    d["header_score"] = l.header_score;
    d["header_margin"] = l.header_margin;
    d["end"] = l.end;
    d["header_end"] = l.header_end;
    d["copies"] = l.copies;
    d["band"] = std::string(l.spec->grid);
    d["family"] = "cpm";
    d["n_cw"] = 1 + l.dup + l.n_data;
    if (l.connect_hash) d["connect_hash"] = *l.connect_hash;
    if (l.head) d["head"] = *l.head;
    if (l.call) d["call"] = *l.call;
    return d;
}

namespace {

py::dict single_dict(const singlecarrier::Mode& m, int n_cw, std::int64_t at, double cfo, double score) {
    py::dict d;
    d["family"] = "single";
    d["spec"] = std::string(m.name);
    d["n_cw"] = n_cw;
    d["band"] = std::string(singlecarrier::band(m).name);
    d["at"] = at;
    d["cfo"] = cfo;
    d["score"] = score;
    return d;
}

py::dict pending_dict(const receiver::Pending& p) {
    if (p.is_movable()) return movable_lock_dict(p.movable());
    if (!p.is_single()) return p.is_cpm() ? cpm_lock_dict(p.cpm()) : modem_lock_dict(p.ofdm());
    const auto& l = p.single();
    py::dict d = single_dict(*l.mode, l.n_cw, l.at, l.cfo, l.score);
    d["start"] = l.start;
    d["head"] = l.start;
    d["end"] = l.end;
    if (!l.with_front) d["front"] = false;
    return d;
}

py::dict rx_dict(const receiver::Rx& rx) {
    if (const auto* r = std::get_if<modem::Received>(&rx)) return modem_received_dict(*r);
    if (const auto* s = std::get_if<singlecarrier::Received>(&rx)) {
        py::dict d = single_dict(*s->mode, s->n_cw, s->at, s->cfo, s->score);
        d["preamble_start"] = s->preamble_start;
        d["audio"] = np(s->audio);
        d["turbo"] = py::cast(std::make_unique<singlecarrier::Turbo>(s->turbo));
        return d;
    }
    if (const auto* m = std::get_if<movable::Received>(&rx)) return movable_received_dict(*m);
    const auto& r = std::get<cpm::Received>(rx);
    py::dict d;
    d["family"] = "cpm";
    d["spec"] = std::string(r.spec->name);
    d["band"] = std::string(r.spec->grid);
    d["n_cw"] = r.n_cw;
    d["n_ctl_slots"] = r.n_ctl_slots;
    d["dup"] = r.dup;
    py::list soft;
    for (const auto& s : r.soft) soft.append(np(s));
    d["soft"] = soft;
    d["E"] = np(r.E);
    if (r.Z.rows) {  // cpm.receive's (n, m) bins, a wide grid's (n, L, m); none where the grid is not coherent
        const auto& g = cpm::grid_of(*r.spec);
        py::array z = np(r.Z);
        if (g.L > 1)
            z = z.reshape({static_cast<py::ssize_t>(r.Z.rows / g.L), static_cast<py::ssize_t>(g.L),
                           static_cast<py::ssize_t>(g.m)});
        d["Z"] = z;
    }
    if (r.Z_head.rows) d["Z_head"] = np(r.Z_head);
    d["cfo"] = r.cfo;
    d["preamble_start"] = r.preamble_start;
    d["header_end"] = r.header_end;
    if (r.connect_hash) d["connect_hash"] = *r.connect_hash;
    return d;
}

py::list events(const std::vector<receiver::Event>& evs) {
    py::list out;
    for (const auto& e : evs) {
        if (const auto* h = std::get_if<receiver::HeaderEvent>(&e)) {
            py::dict d = pending_dict(h->header);
            d["stream_end"] = h->stream_end;
            out.append(py::make_tuple("header", d));
            continue;
        }
        if (const auto* q = std::get_if<receiver::PartialEvent>(&e)) {
            py::dict d;
            d["header"] = pending_dict(q->header);
            d["rx"] = rx_dict(q->rx);
            out.append(py::make_tuple("partial", d));
            continue;
        }
        const auto& b = std::get<receiver::BurstEvent>(e);
        py::dict d;
        d["header"] = pending_dict(b.header);
        if (b.header.call())
            d["call"] = b.call ? py::object(py::dict(py::arg("payload") = b.call->payload, py::arg("snr_est") = b.call->snr_est))
                               : py::object(py::none());
        d["rx"] = b.rx ? py::object(rx_dict(*b.rx)) : py::object(py::none());
        d["audio"] = np(b.audio);
        out.append(py::make_tuple("burst", d));
    }
    return out;
}

}  // namespace

void bind_receiver(py::module_& m) {
    auto rcv = m.def_submodule("receiver", "data2g.receiver");
    rcv.def("search_span", [](const std::vector<std::string>& bands, const std::vector<std::string>& grids) {
        return receiver::search_span(band_views(bands), grid_views(grids));
    }, py::arg("bands"), py::arg("cpm_grids") = std::vector<std::string>{});
    rcv.def("receive_any", [](const In<double>& y, std::int64_t lead,
                            const std::optional<std::vector<std::string>>& grids, bool band_search, bool single) -> py::object {
        std::optional<std::vector<std::string_view>> g;
        if (grids) g = grid_views(*grids);
        std::optional<receiver::Rx> r;
        {
            py::gil_scoped_release nogil;
            r = receiver::receive_any({y.data(), static_cast<std::size_t>(y.size())}, lead, g, band_search, single);
        }
        return r ? py::object(rx_dict(*r)) : py::object(py::none());
    }, py::arg("y"), py::arg("lead") = 0, py::arg("cpm_grids") = py::none(), py::arg("band_search") = false,
       py::arg("single") = false);

    py::class_<receiver::NoiseProfile>(rcv, "NoiseProfile")
        .def(py::init<>())
        .def("feed", [](receiver::NoiseProfile& p, const In<double>& x, double t_start) {
            p.feed({x.data(), static_cast<std::size_t>(x.size())}, t_start);
        })
        .def("mark", &receiver::NoiseProfile::mark)
        .def("span_z", [](const receiver::NoiseProfile& p, double start, double end, double lo, double hi) {
            return p.span_z(p.span_spectra(start, end), lo, hi);  // engine.py's span_z(span_spectra(start, end), lo, hi)
        })
        .def("span_snr_db", [](const receiver::NoiseProfile& p, double start, double end, double lo, double hi) {
            return p.span_snr_db(p.span_spectra(start, end), lo, hi);  // engine.py's _span_snr
        })
        .def("snapshot", [](const receiver::NoiseProfile& p) -> py::object {
            const auto s = p.snapshot();
            if (!s) return py::none();
            py::dict d;
            d["noise_db"] = std::vector<double>(s->db.begin(), s->db.end());
            d["noise_tail_db"] = std::vector<double>(s->tail_db.begin(), s->tail_db.end());
            d["impulses_per_min"] = s->impulses_per_min;
            d["noise_blocks"] = s->blocks;
            return d;
        });

    py::class_<receiver::Receiver>(rcv, "Receiver")
        .def(py::init([](const py::object& accept, const std::vector<std::string>& grids, bool blank) {
            return receiver::Receiver(accept_or_all(accept), grid_views(grids), blank);
        }), py::arg("accept"), py::arg("cpm_grids") = std::vector<std::string>{}, py::arg("blank") = true)
        .def("feed", [](receiver::Receiver& r, const In<double>& x) {
            std::vector<receiver::Event> evs;
            {
                py::gil_scoped_release nogil;
                evs = r.feed({x.data(), static_cast<std::size_t>(x.size())});
            }
            return events(evs);
        })
        .def("reset", &receiver::Receiver::reset)
        .def("expect", [](receiver::Receiver& r, const std::vector<std::string>& grids, std::int64_t lo, std::int64_t hi,
                          double cfo) { r.expect(grid_views(grids), lo, hi, cfo); })
        .def_property_readonly("n_expected", &receiver::Receiver::n_expected)
        .def_property_readonly("narrow_head", [](const receiver::Receiver& r) { return narrow_obj(r.narrow_head()); })
        .def("take_unknown", [](receiver::Receiver& r) {
            py::list out;
            for (const auto& u : r.take_unknown())
                out.append(py::dict(py::arg("header") = header_obj(u.header), py::arg("narrow") = u.narrow, py::arg("left") = u.left));
            return out;
        })
        .def("drop", &receiver::Receiver::drop)
        .def_readwrite("release_s", &receiver::Receiver::release_s)
        .def_readwrite("decode_early", &receiver::Receiver::decode_early)
        .def_readwrite("sense", &receiver::Receiver::sense)
        .def_readwrite("calls", &receiver::Receiver::calls)
        .def_readwrite("band_search", &receiver::Receiver::band_search)
        .def_readwrite("words_cfo", &receiver::Receiver::words_cfo)
        .def_readwrite("words_wide", &receiver::Receiver::words_wide)
        .def_property("words_band", [](const receiver::Receiver& r) { return std::string(r.words_band); },
                      [](receiver::Receiver& r, const std::string& name) { r.words_band = singlecarrier::band_named(name).name; })
        .def_property_readonly("busy", &receiver::Receiver::busy)
        .def_property_readonly("channel_busy", &receiver::Receiver::channel_busy)
        .def_property_readonly("data2g_on_air", &receiver::Receiver::data2g_on_air)
        .def_property_readonly("on_air", &receiver::Receiver::on_air)
        .def_property_readonly("n_blanked", &receiver::Receiver::n_blanked)
        .def_property_readonly("pending", [](const receiver::Receiver& r) -> py::object {
            return r.pending() ? py::object(pending_dict(*r.pending())) : py::object(py::none());
        });
}

}  // namespace data2g::bind
