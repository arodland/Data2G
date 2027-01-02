// data2g.arq's modes, predictor and policy (the gear shifter). Modes cross
// by name; measurements as predictor dicts; a station as any object with
// link.Station's attributes (missing ones take their defaults).
#include "arq/modes.hpp"
#include "arq/policy.hpp"
#include "arq/predictor.hpp"
#include "arq_convert.hpp"

namespace data2g::bind {

namespace {

const arq::Mode& amode(const std::string& name) {
    const auto* m = arq::mode(name);
    if (!m) throw py::key_error("no mode " + name);
    return *m;
}

// predictor's prev: (measured, band, age) or None.
std::optional<arq::Prev> prev(const py::object& p) {
    if (p.is_none()) return std::nullopt;
    auto t = p.cast<py::tuple>();
    return arq::Prev{measured(t[0].cast<py::dict>()), t[1].cast<std::string>(), t[2].cast<double>()};
}

template <typename T>
T attr(const py::object& o, const char* name, T dflt) {
    if (!py::hasattr(o, name)) return dflt;
    const py::object v = o.attr(name);
    return v.is_none() ? dflt : v.cast<T>();
}

std::optional<int> opt_int(const py::object& o, const char* name) {
    if (!py::hasattr(o, name) || o.attr(name).is_none()) return std::nullopt;
    return o.attr(name).cast<int>();
}

// policy.view(): a policy.StationView field by field, else a link.Station
// (or a test's stub of one: a missing attribute keeps the default)
arq::StationView station(const py::object& s) {
    if (py::isinstance<arq::Station>(s)) return arq::view(s.cast<const arq::Station&>());
    auto to_harq = [](const py::handle& h) {
        std::vector<std::vector<arq::RxSide::HarqTx>> out;
        for (auto seq_txs : h) {
            std::vector<arq::RxSide::HarqTx> row;
            for (auto item : seq_txs) {
                auto t = item.cast<py::sequence>();
                auto mi = t[1].cast<py::sequence>();
                row.push_back({t[0].cast<int>(),
                               {mi[0].cast<double>(), mi[1].cast<double>(), mi[2].cast<double>(), mi[3].cast<double>()}});
            }
            out.push_back(std::move(row));
        }
        return out;
    };
    arq::StationView v;
    if (py::isinstance(s, py::module_::import("data2g.arq.policy").attr("StationView"))) {
        v.cap = s.attr("cap").cast<int>();
        v.pending = s.attr("pending").cast<bool>();
        v.peer_recommend = opt_int(s, "peer_recommend");
        v.peer_reply_recommend = opt_int(s, "peer_reply_recommend");
        v.peer_size_hint = s.attr("peer_size_hint").cast<int>();
        v.peer_wants_dup = s.attr("peer_wants_dup").cast<bool>();
        v.chat = s.attr("chat").cast<bool>();
        v.peer_queued = s.attr("peer_queued").cast<std::int64_t>();
        v.held = s.attr("held").cast<std::int64_t>();
        v.misses = s.attr("misses").cast<int>();
        v.esc_floor = s.attr("esc_floor").cast<int>();
        v.last_rx_data = s.attr("last_rx_data").cast<bool>();
        v.tx_end = s.attr("tx_end").cast<std::optional<double>>();
        v.rx_mode = s.attr("rx_mode").cast<std::optional<std::string>>();
        v.harq = to_harq(s.attr("harq"));
        return v;
    }
    v.cap = s.attr("cap").cast<int>();
    if (py::hasattr(s, "tx")) v.pending = py::bool_(s.attr("tx").attr("pending")());
    v.peer_recommend = opt_int(s, "peer_recommend");
    v.peer_reply_recommend = opt_int(s, "peer_reply_recommend");
    v.peer_size_hint = attr(s, "peer_size_hint", 1);
    v.peer_wants_dup = py::bool_(attr<py::object>(s, "peer_wants_dup", py::bool_(false)));
    v.chat = py::bool_(attr<py::object>(s, "chat", py::bool_(false))) ||
             py::bool_(attr<py::object>(s, "peer_chat", py::bool_(false)));
    v.peer_queued = attr(s, "peer_queued", 0L);
    if (py::hasattr(s, "rx") && !s.attr("rx").is_none()) {
        py::object rx = s.attr("rx");
        v.held = static_cast<long>(py::len(rx.attr("buf")));
        v.rx_mode = attr<std::optional<std::string>>(rx, "submode", std::nullopt);
        if (py::hasattr(rx, "harq") && py::bool_(rx.attr("harq")))
            v.harq = to_harq(py::module_::import("data2g.arq.policy").attr("_rx_harq")(rx));
    }
    v.misses = attr(s, "misses", 0);
    v.esc_floor = attr(s, "esc_floor", 0);
    v.last_rx_data = py::bool_(attr<py::object>(s, "last_rx_data", py::bool_(true)));
    v.tx_end = attr<std::optional<double>>(s, "tx_end", std::nullopt);
    return v;
}

using Shifter = arq::GearShifter;

py::dict map_to_dict(const Shifter::Map& m) {
    py::dict d;
    for (const auto& [k, v] : m) d[py::str(k)] = v;
    return d;
}

Shifter::Map dict_to_map(const py::dict& d) {
    Shifter::Map m;
    for (const auto& [k, v] : d) m[k.cast<std::string>()] = v.cast<double>();
    return m;
}

}  // namespace

void bind_arq(py::module_& m) {
    auto a = m.def_submodule("arq", "data2g.arq: modes, predictor, policy");

    // -- modes
    a.def("modes", [] {
        std::vector<std::string> out;
        for (const auto& md : arq::modes()) out.emplace_back(md.name);
        return out;
    });
    a.def("is_cpm", [](const std::string& n) { return amode(n).is_cpm(); });
    a.def("burst_seconds", [](const std::string& n, int n_cw, bool dup, bool front, int cap) { return arq::burst_seconds(amode(n), n_cw, dup, front, cap); },
          py::arg("name"), py::arg("n_cw"), py::arg("dup") = false, py::arg("front") = true, py::arg("cap") = 2);
    a.def("payload_bytes", [](const std::string& n) { return arq::payload_bytes(amode(n)); });
    a.def("ctl_payload_bytes", [](const std::string& n) { return arq::ctl_payload_bytes(amode(n)); });
    a.def("max_ctl", [](const std::string& n) { return arq::max_ctl(amode(n)); });
    a.def("min_cw", [](const std::string& n, bool data) { return arq::min_cw(amode(n), data); });
    a.def("rv_cycle", [](const std::string& n) { return arq::rv_cycle(amode(n)); });

    // -- predictor
    a.attr("CONSTS") = py::make_tuple(std::string(arq::CONSTS[0]), std::string(arq::CONSTS[1]),
                                      std::string(arq::CONSTS[2]), std::string(arq::CONSTS[3]));
    a.def("const_family", [](const std::string& n) { return std::string(arq::const_family(n)); });
    a.def("capacity", [](const In<double>& snr_db, const std::string& c) {
        py::array_t<double> out(snr_db.size());
        for (py::ssize_t i = 0; i < snr_db.size(); ++i) out.mutable_data()[i] = arq::capacity(snr_db.data()[i], c);
        return out;
    });
    a.def("inv_capacity", [](double mi, const std::string& c) { return arq::inv_capacity(mi, c); });
    a.def("effective_mi", [](const In<std::complex<double>>& h, const In<double>& var, const std::string& c) {
        return arq::effective_mi({h.data(), static_cast<std::size_t>(h.size())},
                                 {var.data(), static_cast<std::size_t>(var.size())}, c);
    });
    a.def("outcome_inputs", [](const py::dict& md, const std::string& band, double gap, double seconds,
                               const py::object& p, std::optional<std::vector<std::string>> bands, bool energy) {
        const auto pv = prev(p);
        std::vector<std::string_view> bv;
        if (bands) bv.assign(bands->begin(), bands->end());
        return np(arq::outcome_inputs(measured(md), band, gap, seconds, pv ? &*pv : nullptr,
                                      bands ? std::span<const std::string_view>(bv) : tables::OUTCOME_BANDS, energy));
    }, py::arg("measured"), py::arg("band"), py::arg("gap"), py::arg("seconds"), py::arg("prev") = py::none(),
       py::arg("bands") = py::none(), py::arg("energy") = false);
    a.def("peak_db", [](const std::string& m, int cap) { return arq::peak_db(m, cap); }, py::arg("mode"), py::arg("cap") = 0);
    a.def("mode_thresholds", [] {  // policy.MODE_THRESHOLDS: the table's rows
        py::dict d;
        for (const auto& t : tables::MODE_THRESHOLDS) d[py::str(std::string(t.name))] = py::make_tuple(t.db[0], t.db[1], t.db[2], t.db[3]);
        return d;
    });
    a.def("outcome_logits", [](const In<double>& x, int model) {
        return np(arq::outcome_logits({x.data(), static_cast<std::size_t>(x.size())}, model));
    }, py::arg("x"), py::arg("model") = 0);
    a.def("outcome_modes", [] { return std::vector<std::string>(tables::OUTCOME_MODES.begin(), tables::OUTCOME_MODES.end()); });
    a.def("outcome_bands", [] { return std::vector<std::string>(tables::OUTCOME_BANDS.begin(), tables::OUTCOME_BANDS.end()); });
    a.def("outcome_knows", [](const std::string& n) { return arq::outcome_knows(n); });
    a.def("predict_outcome", [](const py::dict& md, const std::string& band, double gap, double seconds,
                                const py::object& p, int model) {
        const auto pv = prev(p);
        const auto out = arq::predict_outcome(measured(md), band, gap, seconds, pv ? &*pv : nullptr, model);
        py::dict d;
        for (std::size_t i = 0; i < out.size(); ++i)
            // FM: the provisional threshold predictor's rows are MODE_THRESHOLDS' (predictor.cpp)
            d[py::str(std::string(config::PROFILE == "fm" ? tables::MODE_THRESHOLDS[i].name : tables::OUTCOME_MODES[i]))] =
                py::make_tuple(out[i].burst, out[i].cw);
        return d;
    }, py::arg("measured"), py::arg("band"), py::arg("gap"), py::arg("seconds"), py::arg("prev") = py::none(),
       py::arg("model") = 0);

    // -- policy
    a.def("band_span_hz", [](const std::string& b) { const auto s = arq::band_span_hz(b); return py::make_tuple(s[0], s[1]); });
    a.def("noise_shift_db", [](const py::object& noise, const std::string& mb, const std::string& b, double w, double dead) {
        py::dict d;
        d["snr_est"] = 0.0, d["spread_est"] = 0.0, d["delay_est_ms"] = 0.0, d["noise"] = noise;
        for (std::size_t i = 0; i < arq::CONSTS.size(); ++i) d[py::str("mi_" + std::string(arq::CONSTS[i]))] = 0.0;
        return arq::noise_shift_db(measured(d).noise, mb, b, w, dead);
    }, py::arg("noise"), py::arg("measured_band"), py::arg("band"), py::arg("tail_weight") = 1.0,
       py::arg("deadband_db") = 1.0);
    a.def("shifted", [](const py::dict& m, double shift) { return to_dict(arq::shifted(measured(m), shift)); });
    a.def("harq_boost_db", [](const std::string& n, const std::vector<std::pair<int, double>>& txs, double cur_mi) {
        return arq::harq_boost_db(amode(n), txs, cur_mi);
    });
    a.def("cap_hz", &arq::cap_hz);
    a.def("fallback", [](int cap) { return std::string(arq::fallback(cap)); });
    a.def("connect_mode", [](int cap, int tries, bool last, bool const_env) {
              return std::string(arq::connect_mode(cap, tries, last, const_env));
          },
          py::arg("cap"), py::arg("tries") = 0, py::arg("last") = false, py::arg("const_env") = false);
    a.def("width_hz", [](const std::string& n) { return arq::width_hz(amode(n)); });
    a.def("allowed", [](int cap) {
        std::vector<std::string> out;
        for (const auto* md : arq::allowed(cap)) out.emplace_back(md->name);
        return out;
    });
    a.def("encode", [](const std::string& n) { return arq::encode(n); });
    a.def("decode", [](int rec) -> std::optional<std::string> {
        const auto* md = arq::decode(rec);
        return md ? std::optional<std::string>(md->name) : std::nullopt;
    });
    a.def("rec_code", &arq::rec_code);
    a.def("rec_number", &arq::rec_number);
    a.def("pep_db", [](const std::string& n, int cap) { return arq::pep_db(n, cap); }, py::arg("name"), py::arg("cap") = 0);
    a.def("max_slots", [](const std::string& n) { return arq::max_slots(amode(n)); });
    a.def("ctl_slots", [](const std::string& n) { return arq::ctl_slots(amode(n)); });
    a.def("slots_for", [](const std::string& n, double seconds, bool data, bool dup, bool front, const py::object& place) {
        return arq::slots_for(amode(n), seconds, data, dup, front, place_of(place));
    }, py::arg("name"), py::arg("seconds"), py::arg("data") = true, py::arg("dup") = false, py::arg("front") = true, py::arg("place") = py::none());

    py::class_<Shifter>(a, "GearShifter")
        .def(py::init<>())
        .def_readwrite("gap_s", &Shifter::gap_s)
        .def_readwrite("use_cpm", &Shifter::use_cpm)
        .def_readwrite("tx_const_env", &Shifter::tx_const_env)
        .def_readwrite("peer_const_env", &Shifter::peer_const_env)
        .def_readwrite("front", &Shifter::front)
        .def_readwrite("rx_front", &Shifter::rx_front)
        .def_readwrite("min_success", &Shifter::min_success)
        .def_readwrite("rate_margin", &Shifter::rate_margin)
        .def_readwrite("measured_band", &Shifter::measured_band)
        .def_readwrite("measured_at", &Shifter::measured_at)
        .def_readwrite("nod_run", &Shifter::nod_run)
        .def_readwrite("probe_next", &Shifter::probe_next)
        .def_readwrite("want_dup", &Shifter::want_dup)
        .def_readwrite("peer_had_data", &Shifter::peer_had_data)
        .def_readwrite("heard", &Shifter::heard)
        .def_readwrite("noise_rule", &Shifter::noise_rule)
        .def_readwrite("ceiling", &Shifter::ceiling)
        .def_readwrite("ladder_top", &Shifter::ladder_top)
        .def_readwrite("data_lost", &Shifter::data_lost)
        .def_readwrite("ladder_left", &Shifter::ladder_left)
        .def_readwrite("spreads", &Shifter::spreads)
        .def_readwrite("n0_spreads", &Shifter::n0_spreads)
        .def_readwrite("floor_spreads", &Shifter::floor_spreads)
        .def_readwrite("last_spread", &Shifter::last_spread)
        .def_readwrite("heard_spread", &Shifter::heard_spread)
        .def_readwrite("start_bound", &Shifter::start_bound)
        .def_readwrite("single", &Shifter::single)
        .def_readwrite("energies", &Shifter::energies)
        .def_readwrite("snrs", &Shifter::snrs)
        .def_readwrite("cpm_floor_on", &Shifter::cpm_floor_on)
        .def_property("path", [](const Shifter& s) { return s.path; }, [](Shifter& s, const py::object& o) { s.path = path_of(o); })
        .def_property("want", [](const Shifter& s) { return place_py(s.want); }, [](Shifter& s, const py::object& o) { s.want = place_of(o); })
        .def_property("fixed", [](const Shifter& s) { return place_py(s.fixed); }, [](Shifter& s, const py::object& o) { s.fixed = place_of(o); })
        .def_property("mine", [](const Shifter& s) { return place_py(s.mine); }, [](Shifter& s, const py::object& o) { s.mine = place_of(o); })
        .def_readwrite("sound_asked", &Shifter::sound_asked)
        .def_readwrite("sound_first", &Shifter::sound_first)
        .def_readwrite("sounded_once", &Shifter::sounded_once)
        .def_readwrite("path_kept", &Shifter::path_kept)
        .def_readwrite("cut", &Shifter::cut)
        .def_readwrite("key_earlier", &Shifter::key_earlier)
        .def("fading", &Shifter::fading)
        .def("seconds", [](const Shifter& s, const std::string& n, int n_cw, bool dup, bool front) { return s.seconds(amode(n), n_cw, dup, front); })
        .def("place_request", [](const Shifter& s) -> py::object {
            const auto r = s.place_request();
            return r ? py::object(py::make_tuple(pyb(r->first), r->second)) : py::none();
        })
        .def("sound_now", &Shifter::sound_now)
        .def("take_place", [](Shifter& s, const py::bytes& b) { s.take_place(bytes_of(b)); })
        .def("keep_path", [](Shifter& s, const py::object& p) { s.keep_path(*path_of(p)); })
        .def("sounded", [](Shifter& s, const py::dict& a) { s.sounded(analysis_of(a)); })
        .def("heard_start", &Shifter::heard_start)
        .def("shorten", [](const Shifter& s, const std::string& n, int max_cw, std::int64_t queued) {
            const auto [name, k] = s.shorten(n, max_cw, queued);
            return py::make_tuple(std::string(name), k);
        })
        .def("cpm_floor", &Shifter::cpm_floor)
        .def("observe_energy", &Shifter::observe_energy)
        .def("observe_nod", &Shifter::observe_nod)
        .def("energy_features", &Shifter::energy_features)
        .def("expected_reply", &Shifter::expected_reply)
        .def_property("measured",
            [](const Shifter& s) -> py::object { return s.measured ? py::object(to_dict(*s.measured)) : py::none(); },
            [](Shifter& s, const py::object& d) {
                s.measured = d.is_none() ? std::nullopt : std::optional(measured(d.cast<py::dict>()));
            })
        .def_property("prev",
            [](const Shifter& s) -> py::object {
                if (!s.prev) return py::none();
                return py::make_tuple(to_dict(s.prev->m), s.prev->band, s.prev->at);
            },
            [](Shifter& s, const py::object& p) {
                if (p.is_none()) return s.prev.reset();
                auto t = p.cast<py::tuple>();
                s.prev = Shifter::Heard{measured(t[0].cast<py::dict>()), t[1].cast<std::string>(), t[2].cast<double>()};
            })
        .def_property("bias", [](const Shifter& s) { return map_to_dict(s.bias); },
                      [](Shifter& s, const py::dict& d) { s.bias = dict_to_map(d); })
        .def_property("bias_burst", [](const Shifter& s) { return map_to_dict(s.bias_burst); },
                      [](Shifter& s, const py::dict& d) { s.bias_burst = dict_to_map(d); })
        .def_property("predicted",
            [](const Shifter& s) {
                py::dict d;
                for (const auto& [k, v] : s.predicted) d[py::str(k)] = py::make_tuple(v.first, v.second);
                return d;
            },
            [](Shifter& s, const py::dict& d) {
                s.predicted.clear();
                for (const auto& [k, v] : d) s.predicted[k.cast<std::string>()] = v.cast<std::pair<double, double>>();
            })
        .def_property("log",
            [](const Shifter& s) {
                py::list out;
                for (const auto& e : s.log) out.append(py::make_tuple(e.data, e.hint, e.reply));
                return out;
            },
            [](Shifter& s, const py::list& l) {
                s.log.clear();
                for (const auto& e : l) {
                    auto t = e.cast<py::tuple>();
                    s.log.push_back({t[0].cast<std::string>(), t[1].cast<int>(), t[2].cast<std::string>()});
                }
            })
        .def("choose", [](const Shifter& s, const py::object& st, int escalation) {
            const auto [name, n] = s.choose(station(st), escalation);
            return py::make_tuple(std::string(name), n);
        })
        .def("next_capacity", [](const Shifter& s, const py::object& st) { return s.next_capacity(station(st)); })
        .def("observe", [](Shifter& s, const py::dict& md, const std::string& submode, double now) {
            s.observe(measured(md), submode, now);
        })
        .def("update_measured", [](Shifter& s, const py::dict& md) { s.update_measured(measured(md)); })
        .def("outcome", [](Shifter& s, const std::string& submode, int decoded, int sent, std::optional<bool> usable) {
            s.outcome(submode, decoded, sent, usable);
        }, py::arg("submode"), py::arg("decoded"), py::arg("sent"), py::arg("usable") = py::none())
        .def("gate", &Shifter::gate)
        .def("weak_path", &Shifter::weak_path)
        .def("robust_started", [](Shifter& s) { s.start_bound = true; })
        .def("gap", [](const Shifter& s, const py::object& st) { return s.gap(station(st)); })
        .def("recommend", [](Shifter& s, const py::object& st) {
            const auto r = s.recommend(station(st));
            return py::make_tuple(r.data, r.hint, r.reply);
        })
        .def("reply_hold", [](const Shifter& s, const py::object& st, const std::string& submode) {
            return s.reply_hold(station(st), submode);
        });
}

}  // namespace data2g::bind
