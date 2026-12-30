// data2g.modem, dict-shaped as in Python. Submodes go out by name (native_subs
// maps them back to SubmodeSpec); going in, "spec" may be a name or any
// object with .name. `accept` is None or anything with .max_cw ((name, cw)
// pairs) and .min_score (modem.Accept).
#include <cmath>
#include <limits>
#include <map>
#include <optional>

#include "convert.hpp"
#include "modem/modem.hpp"

namespace data2g::bind {

namespace {

using modem::cd;

std::string name_of(const py::handle& spec) {
    return py::isinstance<py::str>(spec) ? spec.cast<std::string>() : spec.attr("name").cast<std::string>();
}

const config::Submode& spec_of(const py::handle& s) { return spec(name_of(s)); }

std::optional<modem::Accept> accept_of(const py::object& a) {
    if (a.is_none()) return std::nullopt;
    modem::Accept out;
    for (const auto& item : a.attr("max_cw")) {
        const auto t = item.cast<py::tuple>();
        out.max_cw.emplace_back(&spec(t[0].cast<std::string>()), t[1].cast<int>());
    }
    out.min_score = a.attr("min_score").cast<double>();
    out.single_s = a.attr("single_s").cast<double>();
    for (const auto& name : a.attr("single_bands").cast<std::vector<std::string>>())
        for (const auto& b : tables::SC_BANDS)
            if (b.name == name) out.single_bands.push_back(b.name);
    return out;
}

// Band names as views into config::BANDS (the core keeps string_views).
std::string_view band_view(const std::string& name) { return config::band(name).name; }

std::vector<std::string_view> bands_of(const std::optional<std::vector<std::string>>& bands) {
    std::vector<std::string_view> out;
    if (bands)
        for (const auto& b : *bands) out.push_back(band_view(b));
    return out;
}

py::array_t<cd> np3(const Mat<cd>& m, std::size_t per) {
    return np(m).reshape({static_cast<py::ssize_t>(m.rows / per), static_cast<py::ssize_t>(per),
                          static_cast<py::ssize_t>(m.cols)});
}

py::array_t<double> np3(const Mat<double>& m, std::size_t per) {
    return np(m).reshape({static_cast<py::ssize_t>(m.rows / per), static_cast<py::ssize_t>(per),
                          static_cast<py::ssize_t>(m.cols)});
}

// (rows, nc) from an (..., nc) array
Mat<cd> mat2(const In<cd>& a) {
    const std::size_t nc = a.ndim() ? a.shape(a.ndim() - 1) : 1;
    Mat<cd> m(nc ? a.size() / nc : 0, nc);
    std::copy(a.data(), a.data() + a.size(), m.data.begin());
    return m;
}

Mat<double> mat2(const In<double>& a) {
    const std::size_t nc = a.ndim() ? a.shape(a.ndim() - 1) : 1;
    Mat<double> m(nc ? a.size() / nc : 0, nc);
    std::copy(a.data(), a.data() + a.size(), m.data.begin());
    return m;
}

py::object header_tuple(const modem::Header& h) {
    return py::make_tuple(h.word, py::make_tuple(std::string(h.spec->name), h.n_cw), h.score);
}

py::tuple acq_tuple(const waveform::Acquisition& a) {
    py::list alts;
    for (const auto& [s, f] : a.alternatives) alts.append(py::make_tuple(s, f));
    return py::make_tuple(a.preamble_start, a.freq_offset, a.metric, alts);
}

py::dict header_dict(const modem::HeaderRead& r) {
    py::dict d;
    d["word"] = r.hdr.word;
    d["hdr"] = r.valid ? py::object(py::make_tuple(std::string(r.hdr.spec->name), r.hdr.n_cw)) : py::object(py::none());
    d["score"] = r.hdr.score;
    d["pending_copy"] = r.pending_copy;
    d["y"] = np(r.y);
    d["y_all"] = np(r.y_all);
    d["h_pre"] = np(r.h_pre);
    d["h_first"] = np(r.h_first);
    d["p0"] = r.p0;
    d["start"] = r.start;
    d["band"] = std::string(r.band);
    d["n0_pre"] = r.n0_pre;
    d["n0_pre_k"] = np(r.n0_pre_k);
    return d;
}

py::dict lock_dict(const modem::Lock& l) {
    py::dict d;
    d["spec"] = std::string(l.spec->name);
    d["n_cw"] = l.n_cw;
    d["start"] = l.start;
    d["score"] = l.score;
    d["band"] = std::string(l.band);
    d["end"] = l.end;
    d["p0"] = l.p0;
    d["cfo"] = l.cfo;
    if (l.copy) {
        py::dict c;
        c["word"] = l.copy->word;
        c["pc"] = l.copy->pc;
        d["copy"] = c;
    }
    if (l.connect_hash) d["connect_hash"] = *l.connect_hash;
    if (l.head) d["head"] = *l.head;
    return d;
}

template <typename T>
T get(const py::dict& d, const char* k, T dflt) {
    return d.contains(k) ? d[k].cast<T>() : dflt;
}

modem::Lock lock_of(const py::dict& d) {
    modem::Lock l;
    l.spec = &spec_of(d["spec"]);
    l.n_cw = d["n_cw"].cast<int>();
    l.start = get<std::int64_t>(d, "start", 0);
    l.end = get<std::int64_t>(d, "end", 0);
    l.p0 = d["p0"].cast<std::int64_t>();
    l.score = get<double>(d, "score", 0.0);
    l.band = d.contains("band") ? band_view(d["band"].cast<std::string>()) : l.spec->sync_band;
    l.cfo = d["cfo"].cast<double>();
    if (d.contains("copy")) {
        const auto c = d["copy"].cast<py::dict>();
        l.copy = modem::CopyRef{c["word"].cast<int>(), c["pc"].cast<std::int64_t>()};
    }
    if (d.contains("connect_hash") && !d["connect_hash"].is_none()) l.connect_hash = d["connect_hash"].cast<int>();
    if (d.contains("head")) l.head = d["head"].cast<std::int64_t>();
    return l;
}

py::dict est_dict(const modem::DataEstimate& e) {
    constexpr std::size_t S = config::DATA_SYMS_PER_FRAME;
    py::dict d;
    d["h"] = np3(e.h, S);
    d["mse"] = np3(e.mse, S);
    d["n0"] = e.n0;
    // per data cell as h (scattered pilots' hot carriers), (F, 5, nc); per frame (EST_WINDOW) as Python keeps it,
    // (F, 1, nc); else (nc,)
    if (e.h.cols && e.n0_k.size() == e.h.data.size())
        d["n0_k"] = np(e.n0_k).reshape(std::vector<py::ssize_t>{static_cast<py::ssize_t>(e.h.rows / S),
                                                                 static_cast<py::ssize_t>(S), static_cast<py::ssize_t>(e.h.cols)});
    else if (e.h.cols && e.n0_k.size() > e.h.cols)
        d["n0_k"] = np(e.n0_k).reshape(std::vector<py::ssize_t>{
            static_cast<py::ssize_t>(e.n0_k.size() / e.h.cols), 1, static_cast<py::ssize_t>(e.h.cols)});
    else
        d["n0_k"] = np(e.n0_k);
    d["n0_snr"] = e.n0_snr;
    d["p_sig"] = e.p_sig;
    d["spread_hz"] = e.spread_hz;
    d["filter_spread_hz"] = e.filter_spread_hz;
    d["slack"] = e.slack;
    d["clip_ratio"] = e.clip_ratio;
    d["gain"] = e.gain;
    d["band"] = std::string(e.band);
    if (!e.dar.data.empty()) d["dar"] = np3(e.dar, S);
    return d;
}

// The DataEstimate fields noise_var / decode_received read, from a dict.
modem::DataEstimate est_of(const py::dict& d) {
    modem::DataEstimate e;
    e.h = mat2(d["h"].cast<In<cd>>());
    e.mse = mat2(d["mse"].cast<In<double>>());
    e.n0 = d["n0"].cast<double>();
    if (d.contains("n0_k")) e.n0_k = vec(d["n0_k"].cast<In<double>>());
    e.nc = static_cast<int>(e.h.cols);  // n0_at reads n0_k per carrier or per frame by these
    e.n_f = static_cast<int>(e.h.rows / config::DATA_SYMS_PER_FRAME);
    e.n0_snr = get<double>(d, "n0_snr", e.n0);
    e.p_sig = get<double>(d, "p_sig", 0.0);
    e.clip_ratio = d["clip_ratio"].cast<double>();
    if (d.contains("dar")) e.dar = mat2(d["dar"].cast<In<cd>>());
    return e;
}

py::dict sc_dict(const modem::ScInfo& i) {
    constexpr std::size_t S = config::DATA_SYMS_PER_FRAME;
    const std::size_t nc = i.h.cols, n_air = static_cast<std::size_t>(i.n_air), C = config::SYMS_PER_FRAME * nc;
    py::dict d;
    d["z"] = np(Mat<cd>(n_air, C));  // the DD pass's starting cells (Python's): zeros
    d["w"] = np(Mat<double>(n_air, C));
    Mat<double> t(n_air, config::SYMS_PER_FRAME);
    for (std::size_t a = 0; a < n_air; ++a)
        for (std::size_t s = 0; s < static_cast<std::size_t>(config::SYMS_PER_FRAME); ++s)
            t[a][s] = static_cast<double>((a * config::SYMS_PER_FRAME + s) * config::NSYM) / config::FS;
    d["t_rows"] = np(t);
    d["norm"] = np<std::int64_t>(std::span<const int>(i.norm));
    d["h"] = np3(i.h, S);
    d["mse"] = np3(i.mse, S);
    d["full"] = np(i.full);
    d["ls"] = np(i.ls);
    d["n0_y"] = i.n0_y;
    return d;
}

std::shared_ptr<const modem::ScInfo> sc_of(const py::dict& r) {
    if (!r.contains("sc")) return nullptr;
    const auto d = r["sc"].cast<py::dict>();
    auto i = std::make_shared<modem::ScInfo>();
    for (auto v : vec(d["norm"].cast<In<std::int64_t>>())) i->norm.push_back(static_cast<int>(v));
    i->h = mat2(d["h"].cast<In<cd>>());
    i->mse = mat2(d["mse"].cast<In<double>>());
    if (d.contains("full")) i->full = mat2(d["full"].cast<In<cd>>());
    if (d.contains("ls")) i->ls = mat2(d["ls"].cast<In<cd>>());
    i->n0_y = d.contains("n0_y") ? d["n0_y"].cast<double>() : 0.0;
    i->n_air = static_cast<int>(d["t_rows"].cast<In<double>>().shape(0));
    return i;
}

// The Received fields the decode helpers read (burst_soft .. decode_received), from receive()'s dict.
modem::Received received_of(const py::dict& r) {
    modem::Received rx;
    rx.spec = &spec_of(r["spec"]);
    rx.n_cw = r["n_cw"].cast<int>();
    rx.raw = mat2(r["raw"].cast<In<cd>>());
    rx.est = est_of(r["est"].cast<py::dict>());
    if (r.contains("hp")) rx.hp = mat2(r["hp"].cast<In<cd>>());
    if (r.contains("kc") && !r["kc"].is_none()) rx.kc = r["kc"].cast<int>();
    rx.cfo = get<double>(r, "cfo", 0.0);
    rx.preamble_start = get<std::int64_t>(r, "preamble_start", 0);
    rx.frames_in = get<int>(r, "frames_in", rx.n_cw * rx.spec->frames_per_cw);
    rx.p0 = get<std::int64_t>(r, "p0", 0);
    rx.shift = get<int>(r, "shift", 0);
    rx.fold = get<int>(r, "fold", 0);
    rx.phi_ref = get<double>(r, "phi_ref", 0.0);
    if (r.contains("steps")) rx.steps = vec(r["steps"].cast<In<double>>());
    if (r.contains("slips")) rx.slips = vec(r["slips"].cast<In<std::int64_t>>());
    rx.sc = sc_of(r);
    return rx;
}

py::dict received_dict(const modem::Received& r) {
    py::dict d;
    d["spec"] = std::string(r.spec->name);
    d["n_cw"] = r.n_cw;
    d["raw"] = np3(r.raw, config::SYMS_PER_FRAME);
    d["est"] = est_dict(r.est);
    d["acq"] = acq_tuple(r.acq);
    d["band"] = std::string(r.band);
    d["hp"] = np(r.hp);
    d["kc"] = r.kc ? py::object(py::int_(*r.kc)) : py::object(py::none());
    d["frames_in"] = r.partial() ? r.frames_in : r.n_frames();
    d["cfo"] = r.cfo;
    d["p0"] = r.p0;
    d["shift"] = r.shift;
    d["fold"] = r.fold;
    d["steps"] = np(r.steps);
    d["slips"] = np(r.slips);
    d["phi_ref"] = r.phi_ref;
    d["support"] = py::make_tuple(r.support.first, r.support.second);
    d["seen_support"] = py::make_tuple(r.seen_support.first, r.seen_support.second);
    d["preamble_start"] = r.preamble_start;
    d["score"] = r.score;
    if (r.sc) d["sc"] = sc_dict(*r.sc);
    return d;
}

py::tuple burst_tuple(const modem::Burst& b) {
    py::list payloads, ok;
    for (std::size_t i = 0; i < b.payloads.size(); ++i) {
        payloads.append(to_bytes(b.payloads[i]));
        ok.append(static_cast<bool>(b.crc_ok[i]));
    }
    return py::make_tuple(std::string(b.spec->name), payloads, ok, b.freq_offset, b.preamble_start, b.snr_db,
                          np(b.soft));
}

// stats: {band: S or None}
struct Stats {
    std::vector<Mat<double>> mats;
    std::vector<modem::BandStat> v;
};

Stats stats_of(const std::optional<std::map<std::string, std::optional<In<double>>>>& stats) {
    Stats s;
    if (!stats) return s;
    s.mats.reserve(stats->size());
    for (const auto& [b, S] : *stats)
        if (S) {
            s.mats.push_back(mat(*S));
            s.v.push_back({band_view(b), &s.mats.back()});
        }
    return s;
}

using OptBands = std::optional<std::vector<std::string>>;
using OptStats = std::optional<std::map<std::string, std::optional<In<double>>>>;

}  // namespace

// Shared with bind_receiver.cpp (modem_dicts.hpp).
py::dict modem_lock_dict(const modem::Lock& l) { return lock_dict(l); }
py::dict modem_received_dict(const modem::Received& r) { return received_dict(r); }
modem::Received modem_received_of(const py::dict& r) { return received_of(r); }
std::optional<modem::Accept> modem_accept_of(const py::object& a) { return accept_of(a); }
std::shared_ptr<const modem::ScInfo> modem_sc_of(const py::dict& r) { return sc_of(r); }

void bind_modem(py::module_& m) {
    namespace mo = modem;
    auto d = m.def_submodule("modem", "data2g.modem");
    d.def("crc6", &mo::crc6);
    d.def("codeword", [](int word, const std::string& band) { return np(mo::codeword(word, band)); });
    d.def("header_bits", [](int submode, int n_cw, const std::string& band) {
        return np<std::int64_t>(std::span<const std::uint8_t>(mo::header_bits(submode, n_cw, band)));
    }, py::arg("submode"), py::arg("n_cw"), py::arg("band") = "w");
    d.def("valid_words", [](const std::string& band, const py::object& accept) {
        const auto a = accept_of(accept);
        return np<std::int64_t>(std::span<const int>(mo::valid_words(band, a ? &*a : nullptr)));
    }, py::arg("band"), py::arg("accept") = py::none());
    d.def("signs", [](const In<std::int64_t>& words, const std::string& band) {
        const auto n = mo::header_cols(band).size();
        py::array_t<float> out({static_cast<py::ssize_t>(words.size()), static_cast<py::ssize_t>(n)});
        for (py::ssize_t i = 0; i < words.size(); ++i) {
            const auto c = mo::codeword(static_cast<int>(words.data()[i]), band);
            for (std::size_t j = 0; j < n; ++j) out.mutable_data()[static_cast<std::size_t>(i) * n + j] = 1.0f - 2.0f * c[j];
        }
        return out;
    });
    d.def("header_corr", [](const In<double>& soft, const std::string& band, const py::object& accept) {
        const auto a = accept_of(accept);
        return np(mo::header_corr(view(soft), band, a ? &*a : nullptr));
    }, py::arg("soft"), py::arg("band") = "w", py::arg("accept") = py::none());
    d.def("decode_header", [](const In<double>& soft, const std::string& band, const py::object& accept) {
        const auto a = accept_of(accept);
        return header_tuple(mo::decode_header(view(soft), band, a ? &*a : nullptr));
    }, py::arg("soft"), py::arg("band") = "w", py::arg("accept") = py::none());

    d.def("connect_hash", [](const std::string& call, int bits) { return config::connect_hash(call, bits); });
    d.def("connect_hash_of", [](int word, const std::string& band) { return mo::connect_hash_of(word, band); });
    // tx_path "": the native setting (set_tx_path)
    d.def("modulate", [](const std::vector<py::bytes>& payloads, const py::object& s, const std::vector<int>& rvs,
                         const std::string& tx_path, std::optional<int> connect_hash) {
        std::vector<std::vector<std::uint8_t>> p;
        for (const auto& b : payloads) {
            const auto v = bytes_view(b);
            p.emplace_back(v.begin(), v.end());
        }
        return np(mo::modulate(p, spec_of(s), rvs, tx_path, connect_hash));
    }, py::arg("payloads"), py::arg("submode"), py::arg("rvs") = std::vector<int>{}, py::arg("tx_path") = "",
       py::arg("connect_hash") = py::none());
    d.def("modulate_bits", [](const In<std::uint8_t>& bits, const py::object& s, const std::string& tx_path,
                              std::optional<int> connect_hash) {
        return np(mo::modulate_bits(view(bits), spec_of(s), tx_path, connect_hash));
    }, py::arg("bits"), py::arg("spec"), py::arg("tx_path") = "", py::arg("connect_hash") = py::none());
    d.def("with_front", [](const In<double>& y, const py::object& s) { return np(mo::with_front(vec(y), spec_of(s))); });
    d.def("find_front", [](const In<double>& x, std::int64_t start, double cfo, const std::string& band) {
        return modem_lock_dict(mo::find_front(view(x), start, cfo, config::band(band).name));
    });
    d.def("receive_front", [](const In<double>& x, std::int64_t start, double cfo, const std::string& band) {
        return modem_received_dict(mo::receive_front(view(x), start, cfo, config::band(band).name));
    });
    d.def("tx_path", [] { return std::string(mo::tx_path()); });
    d.def("set_tx_path", [](const std::string& p) { mo::set_tx_path(p); });
    d.def("burst_waveform", [](const In<cd>& data, const py::object& s, std::optional<int> connect_hash) {
        return np(mo::burst_waveform(mat2(data), spec_of(s), connect_hash));
    }, py::arg("data"), py::arg("spec"), py::arg("connect_hash") = py::none());
    d.def("ace_cells", [](const py::object& s, int n_f) {
        const auto starts = mo::ace_cells(spec_of(s), n_f);
        const auto n = static_cast<py::ssize_t>(starts.size());
        py::array_t<std::int64_t> full({n, static_cast<py::ssize_t>(config::NSYM)});
        for (py::ssize_t i = 0; i < n; ++i)
            for (int t = 0; t < config::NSYM; ++t) full.mutable_data()[i * config::NSYM + t] = starts[static_cast<std::size_t>(i)] + t;
        return full;
    });

    d.def("bin_phase_step", [](const In<cd>& h) { return mo::bin_phase_step(view(h)); });
    d.def("demod_frames", [](const In<cd>& z, std::int64_t p, int n_f, int shift, double phi_ref,
                             const std::optional<In<double>>& steps_in, const std::string& band,
                             const std::optional<In<std::int64_t>>& slips_in, const std::optional<In<std::int64_t>>& pil,
                             std::optional<int> close_at, int fold) {
        const std::vector<double> si = steps_in ? vec(*steps_in) : std::vector<double>();
        const std::vector<std::int64_t> sl = slips_in ? vec(*slips_in) : std::vector<std::int64_t>();
        Mat<int> pm, pk;
        if (pil) {
            if (pil->ndim() == 3) {
                const std::size_t rows = static_cast<std::size_t>(pil->shape(0));
                const std::size_t nc = static_cast<std::size_t>(pil->shape(1));
                pm = Mat<int>(rows, nc);
                pk = Mat<int>(rows, nc);
                for (std::size_t i = 0; i < rows * nc; ++i) {
                    pm.data[i] = static_cast<int>(pil->data()[2 * i]);
                    pk.data[i] = static_cast<int>(pil->data()[2 * i + 1]);
                }
            } else {
                const std::size_t nc = static_cast<std::size_t>(pil->shape(pil->ndim() - 1));
                pm = Mat<int>(static_cast<std::size_t>(pil->size()) / nc, nc);
                for (std::size_t i = 0; i < pm.data.size(); ++i) pm.data[i] = static_cast<int>(pil->data()[i]);
            }
        }
        const auto f = mo::demod_frames(view(z), p, n_f, shift, phi_ref, si, band, sl,
                                        pil ? &pm : nullptr, close_at, pk.rows ? &pk : nullptr, false, false, fold);
        return py::make_tuple(np3(f.raw, config::SYMS_PER_FRAME), np(f.hp), np(f.steps), np(f.slips));
    }, py::arg("z"), py::arg("p"), py::arg("n_f"), py::arg("shift"), py::arg("phi_ref"),
       py::arg("steps_in") = py::none(), py::arg("band") = "w", py::arg("slips_in") = py::none(),
       py::arg("pil") = py::none(), py::arg("close_at") = py::none(), py::arg("fold") = 0);
    d.def("header_wiener", &mo::header_wiener);
    d.def("set_header_wiener", &mo::set_header_wiener);
    d.def("sc_var_scale", &mo::sc_var_scale);
    d.def("set_sc_var_scale", &mo::set_sc_var_scale);
    d.def("read_header", [](const In<cd>& z, std::int64_t start, const std::string& band, const py::object& accept) {
        const auto a = accept_of(accept);
        return header_dict(mo::read_header(view(z), start, band, a ? &*a : nullptr));
    }, py::arg("z"), py::arg("start"), py::arg("band") = "w", py::arg("accept") = py::none());
    d.def("copy_llr", [](const In<cd>& z, std::int64_t p, const std::string& band, int n_hdr) -> py::object {
        const auto r = mo::copy_llr(view(z), p, band, n_hdr);
        return r ? py::object(np(*r)) : py::object(py::none());
    });
    d.def("best_header", [](const In<cd>& z0, const OptBands& bands, bool complete, const py::object& accept,
                            const OptStats& stats, bool final) {
        const auto a = accept_of(accept);
        const auto st = stats_of(stats);
        const auto bs = bands_of(bands);
        mo::BestHeader r;
        {
            py::gil_scoped_release nogil;
            r = mo::best_header(view(z0), bs, complete, a ? &*a : nullptr, st.v, final);
        }
        return py::make_tuple(header_dict(r.hd), acq_tuple(r.acq), np(*r.z));
    }, py::arg("z0"), py::arg("bands") = py::none(), py::arg("complete") = true, py::arg("accept") = py::none(),
       py::arg("stats") = py::none(), py::arg("final") = false);
    d.def("find_burst", [](const In<double>& x, const OptBands& bands, const py::object& accept, const OptStats& stats) {
        const auto a = accept_of(accept);
        const auto st = stats_of(stats);
        const auto bs = bands_of(bands);
        mo::Lock l;
        {
            py::gil_scoped_release nogil;
            l = mo::find_burst(view(x), bs, a ? &*a : nullptr, st.v);
        }
        return lock_dict(l);
    }, py::arg("x"), py::arg("bands") = py::none(), py::arg("accept") = py::none(), py::arg("stats") = py::none());
    d.def("pilot_coherence", [](const In<double>& x, const py::dict& lock, int n_max, bool latest, bool pattern) -> py::object {
        double pat = 0.0;
        auto c = mo::pilot_coherence(view(x), lock_of(lock), n_max, latest, pattern ? &pat : nullptr);
        if (pattern) return py::make_tuple(c, pat);
        return py::cast(c);
    }, py::arg("x"), py::arg("lock"), py::arg("n_max") = 8, py::arg("latest") = false, py::arg("pattern") = false);
    d.def("find_copy", [](const In<double>& x, const std::string& band, const py::object& accept,
                          const std::optional<In<cd>>& C, std::optional<double> level,
                          const std::optional<In<cd>>& D, const std::optional<In<cd>>& fold) {
        const auto a = accept_of(accept);
        std::optional<Mat<cd>> c, dm, fm;
        if (C) c = mat(*C);
        if (D) dm = mat(*D);
        if (fold) fm = mat(*fold);
        double peak = std::numeric_limits<double>::quiet_NaN();
        std::optional<mo::Lock> l;
        {
            py::gil_scoped_release nogil;
            if (dm) {  // the pair products (modem.find_copy's D)
                l = mo::find_copy(view(x), band_view(band), a ? &*a : nullptr, dm->row_ptrs(), dm->cols, level, &peak,
                                  fm ? &*fm : nullptr);
            } else {
                l = mo::find_copy(view(x), band_view(band), a ? &*a : nullptr, c ? &*c : nullptr, level, &peak);
            }
        }
        return py::make_tuple(l ? py::object(lock_dict(*l)) : py::object(py::none()),
                              std::isnan(peak) ? py::object(py::none()) : py::object(py::float_(peak)));
    }, py::arg("x"), py::arg("band"), py::arg("accept") = py::none(), py::arg("C") = py::none(),
       py::arg("level") = py::none(), py::arg("D") = py::none(), py::arg("fold") = py::none());
    d.def("presence_window", [](std::size_t dcols, std::int64_t window, int decim, int pad_frames) {
        return mo::presence_window(dcols, window, decim, pad_frames);
    }, py::arg("dcols"), py::arg("window"), py::arg("decim") = 1, py::arg("pad_frames") = mo::COPY_PAIRS);
    d.def("fold_presence", [](const In<cd>& fold, double level, int mm, const std::optional<In<double>>& row_w) {
        return mo::fold_presence(mat(fold), level, mm, row_w ? view(*row_w) : std::span<const double>{});
    }, py::arg("fold"), py::arg("level"), py::arg("m"), py::arg("row_w") = py::none());
    d.def("presence_verdict", [](double peak, double contrast, int m, const std::string& band) {
        return mo::presence_verdict(peak, contrast, m, band);
    }, py::arg("peak"), py::arg("contrast"), py::arg("m"), py::arg("band") = "");
    d.def("pilot_presence", [](const In<cd>& D, double level, std::int64_t window) {
        const auto dm = mat(D);
        return mo::pilot_presence(dm.row_ptrs(), dm.cols, level, window);
    });
    d.def("fold_verify", [](const In<double>& x, const std::string& band, const In<cd>& fold, std::int64_t fold_phase0,
                            int decim, const std::optional<In<double>>& row_w) {
        return mo::fold_verify(view(x), band_view(band), mat(fold), fold_phase0, decim,
                               row_w ? view(*row_w) : std::span<const double>{});
    }, py::arg("x"), py::arg("band"), py::arg("fold"), py::arg("fold_phase0") = 0, py::arg("decim") = 1,
       py::arg("row_w") = py::none());
    d.def("pilot_present", [](const In<cd>& D, double level, std::int64_t window,
                              const std::optional<In<double>>& x, const std::optional<std::string>& band,
                              int decim, std::int64_t stream_lo, const std::optional<In<double>>& row_w) {
        const auto dm = mat(D);
        return mo::pilot_present(dm.row_ptrs(), dm.cols, level, window,
                                 x ? view(*x) : std::span<const double>{},
                                 band ? band_view(*band) : std::string_view{},
                                 decim, stream_lo, row_w ? view(*row_w) : std::span<const double>{});
    }, py::arg("D"), py::arg("level"), py::arg("window"), py::arg("x") = py::none(), py::arg("band") = py::none(),
       py::arg("decim") = 1, py::arg("stream_lo") = 0, py::arg("row_w") = py::none());
    py::class_<mo::FoldTrack>(d, "FoldTrack")
        .def(py::init<>())
        .def("reset", &mo::FoldTrack::reset)
        .def("fold", [](mo::FoldTrack& t, const In<cd>& D, std::int64_t a, std::int64_t lo, std::int64_t hi) {
            const auto c = mat(D);
            return np(t.fold(c.row_ptrs(), c.cols, a, lo, hi));
        });
    d.def("cfo_aliases", &mo::cfo_aliases, py::arg("d"), py::arg("centre"), py::arg("lag") = config::FRAME_SAMPLES);
    d.def("copy_header", [](const In<cd>& z, const py::dict& lock) {
        return header_dict(mo::copy_header(view(z), lock_of(lock)));
    });
    // known: {start, cfo, spec, n_cw} (receive(known=...); bands, accept, head, copy and partial unused)
    d.def("receive", [](const In<double>& x, const OptBands& bands, const py::object& accept,
                        std::optional<std::int64_t> head, const std::optional<py::dict>& copy, bool partial,
                        const std::optional<py::dict>& known) {
        const auto a = accept_of(accept);
        const auto bs = bands_of(bands);
        std::optional<mo::Lock> c;
        if (copy) c = lock_of(*copy);
        mo::Received r;
        if (known) {
            const auto start = (*known)["start"].cast<std::int64_t>();
            const auto cfo = (*known)["cfo"].cast<double>();
            const auto* sp = &spec_of((*known)["spec"]);
            const int n_cw = (*known)["n_cw"].cast<int>();
            py::gil_scoped_release nogil;
            r = mo::receive_known(view(x), start, cfo, *sp, n_cw);
        } else {
            py::gil_scoped_release nogil;
            r = mo::receive(view(x), bs, a ? &*a : nullptr, head, c ? &*c : nullptr, partial);
        }
        return received_dict(r);
    }, py::arg("x"), py::arg("bands") = py::none(), py::arg("accept") = py::none(), py::arg("head") = py::none(),
       py::arg("copy") = py::none(), py::arg("partial") = false, py::arg("known") = py::none());
    d.def("sc_clear_weights", &mo::sc_clear_weights);
    d.def("resolve_alias", &mo::resolve_alias);
    d.def("sc_refine", [](const py::dict& r, const In<cd>& z, const In<double>& w) {
        auto rx = received_of(r);
        rx.band = band_view(r["band"].cast<std::string>());
        const auto sup = r["support"].cast<py::sequence>();
        rx.support = {sup[0].cast<int>(), sup[1].cast<int>()};
        const auto e = r["est"].cast<py::dict>();
        rx.est.filter_spread_hz = e["filter_spread_hz"].cast<double>();
        rx.est.slack = e["slack"].cast<int>();
        const std::size_t nc = rx.est.h.cols;
        Mat<cd> zm(static_cast<std::size_t>(z.size()) / nc, nc);
        std::copy(z.data(), z.data() + z.size(), zm.data.begin());
        Mat<double> wm(static_cast<std::size_t>(w.size()) / nc, nc);
        std::copy(w.data(), w.data() + w.size(), wm.data.begin());
        const auto [h, mse] = mo::sc_refine(rx, zm, wm);
        return py::make_tuple(np3(h, config::DATA_SYMS_PER_FRAME), np3(mse, config::DATA_SYMS_PER_FRAME));
    });
    d.def("sc_cells", [](int nc) {
        const auto& c = mo::sc_cells(nc);
        auto a = [](const std::vector<int>& v) { return np<std::int64_t>(std::span<const int>(v)); };
        return py::make_tuple(a(c.P), a(c.PK), a(c.Dc), a(c.own));
    });
    d.def("data_channel", [](const In<cd>& h_pilot, equalizer::Support support, const std::string& band, double n0_pre,
                             const std::optional<py::tuple>& clip, const std::optional<In<double>>& n0_pre_k,
                             std::optional<int> n_frames) {
        std::optional<mo::ClipConsts> c;
        if (clip) {
            c.emplace();
            for (const auto& [k, v] : (*clip)[0].cast<py::dict>()) c->gains.emplace_back(k.cast<int>(), v.cast<double>());
            c->gain = (*clip)[1].cast<double>();
            c->ratio = (*clip)[2].cast<double>();
        }
        const std::vector<double> pk = n0_pre_k ? vec(*n0_pre_k) : std::vector<double>();
        return est_dict(mo::data_channel(mat(h_pilot), support, band_view(band), n0_pre, c ? &*c : nullptr, pk,
                                         n_frames.value_or(-1)));
    }, py::arg("h_pilot"), py::arg("support"), py::arg("band") = "w", py::arg("n0_pre") = equalizer::INF,
       py::arg("clip") = py::none(), py::arg("n0_pre_k") = py::none(), py::arg("n_frames") = py::none());
    d.def("noise_var", [](const In<cd>& h, const In<double>& n0_k, double clip_ratio) {
        mo::DataEstimate e;
        e.n0_k = vec(n0_k);
        e.clip_ratio = clip_ratio;
        const auto hm = mat2(h);
        e.nc = static_cast<int>(hm.cols);  // n0_k per carrier, per frame (F, 1, nc) or per cell (F, 5, nc) flattened
        e.n_f = static_cast<int>(hm.rows / config::DATA_SYMS_PER_FRAME);
        const auto v = mo::noise_var(hm, e);
        return np(v).reshape(std::vector<py::ssize_t>(h.shape(), h.shape() + h.ndim()));
    });
    d.def("soft_bits", [](const In<cd>& raw, const In<cd>& h, const In<double>& var, const py::object& s) {
        return np(mo::soft_bits(mat2(raw), mat2(h), mat2(var), spec_of(s)));
    });
    d.def("burst_soft", [](const py::dict& r, const std::optional<py::dict>& est) {
        const auto rx = received_of(r);
        const auto m = est ? mo::burst_soft(rx, est_of(*est)) : mo::burst_soft(rx);
        return np(m);
    }, py::arg("r"), py::arg("est") = py::none());
    d.def("slot_soft", [](const py::dict& r, const py::dict& est, int slot) {
        return np(mo::slot_soft(received_of(r), est_of(est), slot));
    });
    d.def("slot_cells", [](const py::dict& r, int slot) { return np(mo::slot_cells(received_of(r), slot)); });
    d.def("ready_slots", [](const py::dict& r, int margin) { return mo::ready_slots(received_of(r), margin); },
          py::arg("r"), py::arg("margin") = 1);
    d.def("snr_db", [](const py::dict& est, const std::string& band) { return mo::snr_db(est_of(est), band); });
    d.def("symbol_times", [](const py::dict& r) {
        const auto t = mo::symbol_times(received_of(r));
        return py::make_tuple(np(t.rows), np(t.pilots));
    });
    d.def("decode_received", [](const py::dict& r) {
        const auto rx = received_of(r);
        mo::Burst b;
        {
            py::gil_scoped_release nogil;
            b = mo::decode_received(rx);
        }
        return burst_tuple(b);
    });
    d.def("demodulate", [](const In<double>& x, const OptBands& bands, const py::object& accept) {
        const auto a = accept_of(accept);
        const auto bs = bands_of(bands);
        mo::Burst b;
        {
            py::gil_scoped_release nogil;
            b = mo::demodulate(view(x), bs, a ? &*a : nullptr);
        }
        return burst_tuple(b);
    }, py::arg("x"), py::arg("bands") = py::none(), py::arg("accept") = py::none());
}

}  // namespace data2g::bind
