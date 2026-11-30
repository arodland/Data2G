// data2g.cpm over native/core/cpm. Grids and specs cross by name
// (tests/native_subs/cpm.py restores the Python objects).
#include "convert.hpp"
#include "cpm/cpm.hpp"

#include <map>
#include <set>
#include <string>

namespace data2g::bind {

namespace {

// Grids and specs cross the boundary by name.
const cpm::Grid& grid(const std::string& name) {
    const auto* g = cpm::grid(name);
    if (!g) throw py::key_error("no cpm grid " + name);
    return *g;
}

const cpm::Spec& cspec(const std::string& name) {
    const auto* s = cpm::spec(name);
    if (!s) throw py::key_error("no cpm spec " + name);
    return *s;
}

py::array_t<std::int64_t> ints(std::span<const int> v) { return np<std::int64_t>(v); }

}  // namespace

void bind_cpm(py::module_& m) {
    auto c = m.def_submodule("cpm");
    // the on-air grids (cpm.GRIDS' iteration: DATA2G_CPM_ONAIR's too); wide=True: the wide toolbox grids
    c.def("grids", [](bool wide) {
        py::list out;
        std::vector<const cpm::Grid*> gs;
        if (wide)
            for (const auto& g : tables::CPM_WIDE_GRIDS) gs.push_back(&g);
        else
            gs = cpm::grids();
        for (const auto* gp : gs) {
            const auto& g = *gp;
            py::dict d;
            d["name"] = std::string(g.name);
            d["m"] = g.m;
            d["rate"] = g.rate;
            d["center"] = g.center;
            d["bp"] = g.bp;
            d["clip_db"] = g.clip_db;
            d["T"] = g.T;
            d["bits"] = g.bits;
            d["f0"] = g.f0;
            d["sync_threshold"] = g.sync_threshold;
            d["lock_llr"] = py::make_tuple(g.lock_llr1, g.lock_llr2);
            d["hdr_len"] = g.hdr_len;
            d["preamble"] = np<std::int64_t>(g.preamble);
            d["mid_block"] = np<std::int64_t>(g.mid_block);
            d["L"] = g.L;
            d["guard"] = g.guard;
            d["noise_median"] = g.noise_median;
            d["median_se"] = g.median_se;
            out.append(d);
        }
        return out;
    }, py::arg("wide") = false);
    // every compiled-in spec (tables::CPM_SPECS, CPM_CTL); wide=True: CPM_WIDE_SPECS, CPM_WIDE_CTL
    c.def("specs", [](bool wide) {
        py::list out;
        const std::array<std::span<const cpm::Spec>, 2> which =
            wide ? std::array{tables::CPM_WIDE_SPECS, tables::CPM_WIDE_CTL} : std::array{tables::CPM_SPECS, tables::CPM_CTL};
        for (auto table : which)
            for (const auto& s : table) {
                py::dict d;
                d["name"] = std::string(s.name);
                d["grid"] = std::string(s.grid);
                d["code"] = std::string(s.code);
                d["index"] = s.index;
                d["k"] = s.k;
                d["coded_bits"] = s.coded_bits;
                d["n_sym"] = s.n_sym;
                out.append(d);
            }
        return out;
    }, py::arg("wide") = false);
    c.def("on_air_specs", [] {  // cpm.SPECS' iteration (DATA2G_CPM_ONAIR's too)
        py::list out;
        for (const auto* s : cpm::specs()) out.append(std::string(s->name));
        return out;
    });
    c.def("header_symbols", [](const std::string& g, int value) {
        return np<std::int64_t>(cpm::header_symbols(grid(g), value));
    });
    c.def("header_value", &cpm::header_value);
    c.def("stream_symbols", [](const std::string& g, int n_data, bool dup) {
        return cpm::stream_symbols(grid(g), n_data, dup);
    });
    c.def("layout", [](const std::string& g, int n_sym) {
        const auto L = cpm::layout(grid(g), n_sym);
        py::list hdr;
        for (const auto& r : L.hdr_rows) hdr.append(ints(r));
        py::dict d;
        d["n"] = L.n;
        d["sync_rows"] = ints(L.sync_rows);
        d["sync_tones"] = ints(L.sync_tones);
        d["hdr_rows"] = py::tuple(hdr);
        d["data_rows"] = ints(L.data_rows);
        d["front"] = L.front;
        return d;
    });
    c.def("burst_seconds", [](const std::string& s, int n_cw, bool dup) {
        return cpm::burst_seconds(cspec(s), n_cw, dup);
    }, py::arg("spec"), py::arg("n_cw"), py::arg("dup") = false);
    c.def("to_tones", [](const std::string& g, const In<std::uint8_t>& bits) {
        return ints(cpm::to_tones(grid(g), {bits.data(), static_cast<std::size_t>(bits.size())}));
    });
    c.def("tones", [](const std::string& g, const In<int>& sym, double glide) {
        return np(cpm::tones(grid(g), {sym.data(), static_cast<std::size_t>(sym.size())}, glide));
    }, py::arg("g"), py::arg("sym"), py::arg("glide") = 0.0);
    c.def("modulate", [](const std::string& s, const std::vector<In<std::uint8_t>>& coded, bool dup, int cap,
                         std::optional<int> connect_hash) {
        std::vector<std::vector<std::uint8_t>> v;
        for (const auto& a : coded) v.push_back(vec(a));
        return np(cpm::modulate(cspec(s), v, dup, cap, connect_hash));
    }, "audio before the TX bandpass", py::arg("spec"), py::arg("coded"), py::arg("dup"), py::arg("cap") = 0,
       py::arg("connect_hash") = py::none());
    c.def("tx_audio", [](const std::string& s, const std::vector<In<std::uint8_t>>& coded, bool dup, int cap,
                         std::optional<int> connect_hash) {
        std::vector<std::vector<std::uint8_t>> v;
        for (const auto& a : coded) v.push_back(vec(a));
        return np(cpm::tx_audio(cspec(s), v, dup, cap, connect_hash));
    }, "cpm.modulate's audio (bandpass included)", py::arg("spec"), py::arg("coded"), py::arg("dup"),
       py::arg("cap") = 0, py::arg("connect_hash") = py::none());
    c.def("bandpass", [](const std::string& g, const In<double>& x, int cap) {
        return np(cpm::bandpass(grid(g), view(x), cap));
    }, py::arg("g"), py::arg("x"), py::arg("cap") = 0);
    c.def("energies", [](const std::string& g, const In<double>& x, long start, int n_sym, double cfo, int extra) {
        return np(cpm::energies(grid(g), view(x), start, n_sym, cfo, extra));
    }, py::arg("grid"), py::arg("x"), py::arg("start"), py::arg("n_sym"), py::arg("cfo"), py::arg("extra") = 0);
    c.def("shares", [](const In<double>& E) { return np(cpm::shares(mat(E))); });
    c.def("presence", [](const std::string& g, const In<double>& x, double reach_hz) {
        return cpm::presence(grid(g), view(x), reach_hz);
    }, py::arg("grid"), py::arg("x"), py::arg("reach_hz") = 150.0);
    c.def("present", [](const std::string& g, const In<double>& x) {
        return cpm::present(grid(g), view(x));
    }, py::arg("grid"), py::arg("x"));
    py::class_<cpm::CoarseTrack>(c, "CoarseTrack")
        .def(py::init([](const std::string& g, double reach_hz, cpm::CoarseTrack* source) {
                 return cpm::CoarseTrack(grid(g), reach_hz, source);
             }),
             py::arg("grid"), py::arg("reach_hz") = 150.0, py::arg("source") = nullptr, py::keep_alive<1, 4>())
        .def("feed", [](cpm::CoarseTrack& t, const In<double>& buf, long off) { t.feed(view(buf), off); })
        .def("presence", &cpm::CoarseTrack::presence)
        .def("present", &cpm::CoarseTrack::present)
        .def_readonly("extra", &cpm::CoarseTrack::extra);
    c.def("detect", [](const std::string& g, const In<double>& x, double reach_hz, bool fine, bool front_only, int n_sym,
                       double floor, bool mid, const cpm::CoarseTrack* track, long x0) {
        const auto d = cpm::detect(grid(g), view(x), reach_hz, fine, front_only, n_sym, floor, mid, track, x0);
        return py::make_tuple(d.score, d.start, d.cfo);
    }, py::arg("grid"), py::arg("x"), py::arg("reach_hz") = 150.0, py::arg("fine") = true,
       py::arg("front_only") = false, py::arg("n_sym") = 0, py::arg("floor") = -1.0, py::arg("mid") = false,
       py::arg("track") = nullptr, py::arg("x0") = 0);
    c.def("llrs", [](const std::string& g, const In<double>& E) { return np(cpm::llrs(grid(g), mat(E))); });
    c.def("symbol_ll", [](const std::string& g, const In<double>& E) { return np(cpm::symbol_ll(grid(g), mat(E))); });
    c.def("read_header", [](const std::string& g, const In<double>& x, long s0, double cfo, int copies) {
        const auto h = cpm::read_header(grid(g), view(x), s0, cfo, copies);
        return py::make_tuple(std::string(h.spec->name), h.n_data, h.dup, h.score, h.runner_up, h.front);
    }, py::arg("grid"), py::arg("x"), py::arg("s0"), py::arg("cfo"), py::arg("copies") = 2);
    c.def("tone_llr", [](const std::string& g, const In<double>& E) { return np(cpm::tone_llr(grid(g), mat(E))); });
    c.def("refine", [](const std::string& g, const In<double>& x, long s0, double cfo, const std::string& spec,
                       int n_data, bool dup, std::optional<int> connect_hash) {
        const auto r = cpm::refine(grid(g), view(x), s0, cfo, cspec(spec), n_data, dup, connect_hash);
        return py::make_tuple(r.first, r.second);
    }, py::arg("grid"), py::arg("x"), py::arg("s0"), py::arg("cfo"), py::arg("spec"), py::arg("n_data"),
       py::arg("dup"), py::arg("connect_hash") = py::none());
    c.def("soft", [](const std::string& g, const In<double>& x, long s0, double cfo, int n_data, bool dup) {
        const auto r = cpm::soft(grid(g), view(x), s0, cfo, n_data, dup);
        py::list slots;
        for (const auto& s : r.slots) slots.append(np(s));
        return py::make_tuple(slots, np(r.E));
    });
    c.def("peak_ratio", [](const std::string& g, const In<double>& x, long s0, double cfo, bool mid) {
        return cpm::peak_ratio(grid(g), view(x), s0, cfo, mid);
    }, py::arg("grid"), py::arg("x"), py::arg("s0"), py::arg("cfo"), py::arg("mid") = false);
    // a lock (or find's candidate: wait, start, cfo, score, header_end) as cpm.find's dict, spec by name
    const auto lock_dict = [](const std::optional<cpm::Lock>& l) -> py::object {
        if (!l) return py::none();
        py::dict d;
        if (l->wait) {
            d["wait"] = true;
            d["start"] = l->start;
            d["cfo"] = l->cfo;
            d["score"] = l->score;
            d["header_end"] = l->header_end;
            return d;
        }
        d["spec"] = std::string(l->spec->name);
        d["n_data"] = l->n_data;
        d["dup"] = l->dup;
        d["start"] = l->start;
        d["cfo"] = l->cfo;
        d["score"] = l->score;
        d["header_score"] = l->header_score;
        d["header_margin"] = l->header_margin;
        d["end"] = l->end;
        d["header_end"] = l->header_end;
        d["copies"] = l->copies;
        if (l->connect_hash) d["connect_hash"] = *l->connect_hash;
        return d;
    };
    c.def("find", [lock_dict](const std::string& g, const In<double>& x, std::optional<double> threshold,
                              double reach_hz, bool front_only, long lo, std::optional<long> hi, bool wait,
                              const cpm::CoarseTrack* track, long x0) {
        return lock_dict(cpm::find(grid(g), view(x), threshold, reach_hz, front_only, lo, hi, wait, track, x0));
    }, py::arg("grid"), py::arg("x"), py::arg("threshold") = py::none(), py::arg("reach_hz") = 150.0,
       py::arg("front_only") = true, py::arg("lo") = 0, py::arg("hi") = py::none(), py::arg("wait") = false,
       py::arg("track") = nullptr, py::arg("x0") = 0);
    c.def("late_lock", [lock_dict](const std::string& g, const In<double>& x, long start, double cfo, double score,
                                   long header_end) {
        cpm::Lock cand{};
        cand.wait = true;
        cand.start = start;
        cand.cfo = cfo;
        cand.score = score;
        cand.header_end = cand.end = header_end;
        return lock_dict(cpm::late_lock(grid(g), view(x), cand));
    }, py::arg("grid"), py::arg("x"), py::arg("start"), py::arg("cfo"), py::arg("score"), py::arg("header_end"));
    c.def("find_mid", [lock_dict](const std::string& g, const In<double>& x, long lo, std::optional<long> hi,
                                  const cpm::CoarseTrack* track, long x0) {
        return lock_dict(cpm::find_mid(grid(g), view(x), lo, hi, track, x0));
    }, py::arg("grid"), py::arg("x"), py::arg("lo") = 0, py::arg("hi") = py::none(), py::arg("track") = nullptr,
       py::arg("x0") = 0);
    c.def("prime_lock", [lock_dict](const std::string& g, const In<double>& x, long lo, long hi, double cfo) {
        return lock_dict(cpm::prime_lock(grid(g), view(x), lo, hi, cfo));
    });
    c.def("hdr_span",[](const std::string& g, int copies) { return cpm::hdr_span(grid(g), copies); });
    c.def("confirm", [](const std::string& g, const In<double>& x, const std::string& spec, int n_data, bool dup,
                        long start, double cfo, std::optional<int> connect_hash) {
        cpm::Lock l{};
        l.spec = cpm::spec(spec);
        l.n_data = n_data;
        l.dup = dup;
        l.start = start;
        l.cfo = cfo;
        l.connect_hash = connect_hash;
        return cpm::confirm(grid(g), view(x), l);
    }, py::arg("grid"), py::arg("x"), py::arg("spec"), py::arg("n_data"), py::arg("dup"), py::arg("start"),
       py::arg("cfo"), py::arg("connect_hash") = py::none());
    c.attr("CONFIRM_LLR") = cpm::CONFIRM_LLR;
    // --- coherent detection ---
    c.attr("COH_W") = cpm::COH_W;
    c.attr("COH_HDR_W") = cpm::COH_HDR_W;
    c.attr("FLOOR_SIGMAS") = cpm::FLOOR_SIGMAS;
    c.attr("COH_PREGATE") = py::make_tuple(cpm::COH_PREGATE[0], cpm::COH_PREGATE[1]);
    c.def("coh_lock", [](const std::string& g) -> py::object {  // cpm.COH_LOCK's tuple, or None
        const auto v = cpm::coh_lock(grid(g));
        return v ? py::object(py::make_tuple((*v)[0], (*v)[1], (*v)[2], (*v)[3])) : py::object(py::none());
    });
    c.def("coh_ctl", &cpm::coh_ctl);
    // --- neighbour-leak tone likelihood (cpm.py LEAK_K, LEAK_Z, CTL_SQ) ---
    static constexpr const char* uses[] = {"lock", "ctl", "data", "dd"};
    const auto use_of = [](const std::string& u) {
        for (int i = 0; i < 4; ++i)
            if (u == uses[i]) return static_cast<cpm::Use>(i);
        throw py::key_error("no tone_metric consumer " + u);
    };
    c.def("tone_metric", [use_of](const std::string& g, const In<double>& E, const std::string& use) {
        return np(cpm::tone_metric(grid(g), mat(E), use_of(use)));
    });
    c.def("leak_metric", [](const In<double>& E, double k) { return np(cpm::leak_metric(mat(E), k)); });
    c.def("spill_significant", [](const In<double>& E) { return cpm::spill_significant(mat(E)); });
    c.def("ctl_square", [](const std::string& g, const In<double>& E, int slot) {
        return cpm::ctl_square(grid(g), mat(E), slot);
    });
    // cpm.receive's per-slot soft values for a lock at (start, cfo) (the parity tests)
    c.def("receive_soft", [](const In<double>& x, const std::string& spec, int n_data, bool dup, long start, double cfo) {
        cpm::Lock l{&cspec(spec), n_data, dup, start, cfo, 0.0, 0.0, 0.0, 0, 0};
        py::list out;
        for (const auto& s : cpm::receive(view(x), l).soft) out.append(np(s));
        return out;
    });
    c.def("coh2d", &cpm::coh2d);
    c.def("bins", [](const std::string& g, const In<double>& x, long start, int n_sym, double cfo) {
        return np(cpm::bins(grid(g), view(x), start, n_sym, cfo));
    });
    c.def("coh_metric", [](const In<std::complex<double>>& Z, const In<double>& P, int W, double n0, int L) {
        return np(cpm::coh_metric(mat(Z), mat(P), W, n0, L));
    }, py::arg("Z"), py::arg("P"), py::arg("W"), py::arg("n0"), py::arg("L") = 1);
    c.def("noise_n0", [](const In<double>& E, double noise_median) { return cpm::noise_n0(mat(E), noise_median); },
          py::arg("E"), py::arg("noise_median") = std::numbers::ln2);
    c.def("coh_w", [](const std::string& g, bool hdr) { return cpm::coh_w(grid(g), hdr); }, py::arg("grid"),
          py::arg("hdr") = false);
    c.def("bit_llrs", [](const std::string& g, const In<double>& L) { return np(cpm::bit_llrs(grid(g), mat(L))); });
    c.def("coh_read_header", [](const std::string& g, const In<double>& x, long s0, double cfo, int copies) {
        const auto h = cpm::coh_read_header(grid(g), view(x), s0, cfo, copies);
        return py::make_tuple(std::string(h.spec->name), h.n_data, h.dup, h.score, h.runner_up, h.front);
    }, py::arg("grid"), py::arg("x"), py::arg("s0"), py::arg("cfo"), py::arg("copies") = 2);
    c.def("slot_rows", [](const std::string& g, int n_data, bool dup) {
        py::list out;
        for (const auto& r : cpm::slot_rows(grid(g), n_data, dup)) out.append(ints(r));
        return out;
    });
    // dd_metric / dd_soft on a burst given by its spec, dup, slots (control included) and bins
    const auto burst = [](const std::string& spec, bool dup, int n_cw, const In<std::complex<double>>& Z,
                          std::optional<int> connect_hash = std::nullopt) {
        cpm::Received r{};
        r.spec = &cspec(spec);
        r.dup = dup;
        r.n_cw = n_cw;
        r.n_ctl_slots = 1 + dup;
        r.soft.resize(n_cw);
        r.Z = mat(Z);
        r.connect_hash = connect_hash;
        return r;
    };
    c.def("dd_metric", [burst](const std::string& spec, bool dup, int n_cw, const In<std::complex<double>>& Z,
                               const std::map<int, In<double>>& post, int slot, std::optional<int> connect_hash,
                               int finger_dt, std::optional<In<std::complex<double>>> Z_early,
                               std::optional<In<std::complex<double>>> Z_late) {
        cpm::Posts p;
        for (const auto& [s, v] : post) p[s] = vec(v);
        auto b = burst(spec, dup, n_cw, Z, connect_hash);
        if (finger_dt > 0 && Z_early && Z_late) {
            b.finger_dt = finger_dt;
            b.Z_early = mat(*Z_early);
            b.Z_late = mat(*Z_late);
        }
        return np(cpm::dd_metric(b, p, slot));
    }, py::arg("spec"), py::arg("dup"), py::arg("n_cw"), py::arg("Z"), py::arg("post"), py::arg("slot"),
       py::arg("connect_hash") = py::none(), py::arg("finger_dt") = 0, py::arg("Z_early") = std::nullopt,
       py::arg("Z_late") = std::nullopt);
    c.def("dd_soft", [burst](const std::string& spec, bool dup, int n_cw, const In<double>& metric, int slot) {
        In<std::complex<double>> none(std::vector<py::ssize_t>{0, 1});
        return np(cpm::dd_soft(burst(spec, dup, n_cw, none), mat(metric), slot));
    });
    c.def("measure", [](const std::string& g, const In<double>& E, int n_sym) {
        const auto r = cpm::measure(grid(g), mat(E), n_sym);
        py::dict d;
        d["snr_est"] = r.snr_est;
        d["spread_est"] = r.spread_est;
        d["frames"] = r.frames;
        d["snr"] = np(r.snr);
        return d;
    });
}

}  // namespace data2g::bind
