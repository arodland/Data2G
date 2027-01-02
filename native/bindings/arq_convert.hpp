// data2g.arq values <-> Python, shared by the arq bindings: bytes, mask
// ids, link.TxBurst, predictor measurement dicts, received bursts.
#pragma once

#include "arq/engine.hpp"
#include "arq/link.hpp"
#include "arq/predictor.hpp"
#include "arq/session.hpp"
#include "convert.hpp"

namespace data2g::bind {

// bind_arq_link's adapters: a Python policy object, a random.Random, and a
// Session whose stations see a test's build override.
std::shared_ptr<arq::Policy> py_policy(py::object o);
// bind_engine's Engine object as the C++ engine (bind_host).
arq::Engine& engine_of(const py::handle& h);
std::shared_ptr<arq::Rng> py_rng(py::object o);
std::shared_ptr<arq::Session> py_session(const std::string& call, std::shared_ptr<arq::Policy> policy,
                                         std::shared_ptr<arq::Rng> rng, const std::vector<std::string>& aliases,
                                         double stats_interval_s);

// A received burst, modem.receive's / cpm.receive's dict, as the PHY's
// Heard; its soft bits, made once and cached in r["_soft"] in Python's
// format; a Python clock (None: monotonic). bind_arq_phy.cpp, used by
// bind_kisslink.cpp too.
arq::Heard heard_of(const py::dict& r);
py::object soft_py(const arq::Heard& h, const arq::SlotSoft& s);
std::shared_ptr<const arq::SlotSoft> cached_soft(py::dict r, const arq::Heard& h);
std::function<double()> clock_of(const py::object& c);

// FM's movable bands (bind_movable.cpp)
movable::Layout layout_of(const py::handle& o);
py::object layout_py(const movable::Layout& l);
py::dict movable_lock_dict(const movable::Lock& l);
py::dict movable_received_dict(const movable::Received& r);
movable::Received movable_received_of(const py::dict& d);
std::optional<arq::place::Place> place_of(const py::handle& o);
py::object place_py(const std::optional<arq::place::Place>& p);
arq::probe::Analysis analysis_of(const py::dict& d);
py::dict analysis_py(const arq::probe::Analysis& a);
std::optional<arq::place::Path> path_of(const py::handle& o);

using arq::Bytes;
using arq::MaskId;
using arq::TxBurst;
using arq::TxBurstPtr;

inline Bytes bytes_of(const py::handle& h) {
    const std::string_view s = py::isinstance<py::bytes>(h) ? std::string_view(h.cast<py::bytes>())
                                                            : std::string_view(py::bytes(py::reinterpret_borrow<py::object>(h)));
    return {s.begin(), s.end()};
}

inline py::bytes pyb(const Bytes& b) { return py::bytes(reinterpret_cast<const char*>(b.data()), b.size()); }

inline py::tuple mask_tuple(const MaskId& m) { return py::make_tuple(m.key, m.direction, m.seq); }

inline MaskId mask_of(const py::handle& t) {
    auto s = t.cast<py::sequence>();
    return {s[0].cast<int>(), s[1].cast<int>(), s[2].cast<int>()};
}

inline py::object link_attr(const char* name) { return py::module_::import("data2g.arq.link").attr(name); }

inline py::object burst_py(const TxBurstPtr& b) {
    if (!b) return py::none();
    auto Slot = link_attr("Slot");
    py::list slots;
    for (const auto& s : b->slots) slots.append(Slot(mask_tuple(s.mask_id), s.rv, pyb(s.payload)));
    py::object out = link_attr("TxBurst")(b->submode, slots, b->burst_seq, b->cap);
    out.attr("place") = place_py(b->place);
    out.attr("probe") = b->probe;
    out.attr("connect_callee") = b->connect_callee;
    out.attr("front") = b->front;
    if (b->nod) {
        const auto& k = b->nod->second;
        out.attr("nod") = py::make_tuple(b->nod->first, py::make_tuple(k[0], k[1], k[2], k[3]));
    }
    return out;
}

inline TxBurstPtr burst_cpp(const py::handle& o) {
    if (o.is_none()) return nullptr;
    auto b = std::make_shared<TxBurst>();
    b->submode = o.attr("submode").cast<std::string>();
    for (auto s : o.attr("slots")) b->slots.push_back({mask_of(s.attr("mask_id")), s.attr("rv").cast<int>(), bytes_of(s.attr("payload"))});
    b->burst_seq = o.attr("burst_seq").cast<std::int64_t>();
    b->cap = o.attr("cap").cast<int>();
    b->place = place_of(py::getattr(o, "place", py::none()));
    b->probe = py::getattr(o, "probe", py::bool_(false)).cast<bool>();
    b->connect_callee = py::getattr(o, "connect_callee", py::str("")).cast<std::string>();
    b->front = py::getattr(o, "front", py::bool_(true)).cast<bool>();
    if (py::object n = py::getattr(o, "nod", py::none()); !n.is_none()) {
        auto t = n.cast<py::tuple>();
        auto k = t[1].cast<py::tuple>();
        b->nod = std::make_pair(t[0].cast<int>(), std::array<int, 4>{k[0].cast<int>(), k[1].cast<int>(),
                                                                       k[2].cast<int>(), k[3].cast<int>()});
    }
    return b;
}

inline arq::Measured measured(const py::dict& d) {
    arq::Measured m;
    m.snr_est = d["snr_est"].cast<double>();
    if (d.contains("spread_est")) m.spread_est = d["spread_est"].cast<double>();
    if (d.contains("delay_est_ms")) m.delay_est_ms = d["delay_est_ms"].cast<double>();
    for (std::size_t i = 0; i < arq::CONSTS.size(); ++i) {
        const py::str k("mi_" + std::string(arq::CONSTS[i]));
        if (d.contains(k)) m.mi[i] = d[k].cast<double>();
    }
    if (d.contains("headroom")) m.headroom = d["headroom"].cast<double>();
    if (d.contains("frames")) m.frames = d["frames"].cast<double>();
    if (d.contains("n0_spread_db")) m.n0_spread_db = d["n0_spread_db"].cast<double>();
    if (d.contains("mer_db") && !d["mer_db"].is_none()) m.mer_db = d["mer_db"].cast<double>();
    if (d.contains("movable") && !d["movable"].is_none()) {
        const auto t = d["movable"].cast<py::tuple>();
        m.movable = arq::Measured::Movable{layout_of(t[0]), {}};
        const auto v = t[1].cast<In<double>>();
        m.movable->snr_db.assign(v.data(), v.data() + v.size());
    }
    if (d.contains("noise") && !d["noise"].is_none()) {
        const auto n = d["noise"].cast<py::dict>();
        arq::NoiseLevels l;
        const auto db = n["noise_db"].cast<std::vector<double>>(), tail = n["noise_tail_db"].cast<std::vector<double>>();
        std::copy_n(db.begin(), l.db.size(), l.db.begin());
        std::copy_n(tail.begin(), l.tail_db.size(), l.tail_db.begin());
        l.impulses_per_min = n["impulses_per_min"].cast<double>();
        m.noise = l;
    }
    if (d.contains("uneven"))
        for (const auto& [band, db] : d["uneven"].cast<std::map<std::string, double>>()) m.uneven[band] = db;
    if (d.contains("energy") && !d["energy"].is_none()) {
        const auto e = d["energy"].cast<std::vector<double>>();
        m.energy = std::array<double, 3>{e.at(0), e.at(1), e.at(2)};
    }
    return m;
}

inline py::dict to_dict(const arq::Measured& m) {
    py::dict d;
    d["snr_est"] = m.snr_est;
    d["spread_est"] = m.spread_est;
    d["delay_est_ms"] = m.delay_est_ms;
    for (std::size_t i = 0; i < arq::CONSTS.size(); ++i) d[py::str("mi_" + std::string(arq::CONSTS[i]))] = m.mi[i];
    d["headroom"] = m.headroom;
    d["frames"] = m.frames;
    d["n0_spread_db"] = m.n0_spread_db;
    if (m.mer_db) d["mer_db"] = *m.mer_db;
    if (m.noise) {
        py::dict n;
        n["noise_db"] = std::vector<double>(m.noise->db.begin(), m.noise->db.end());
        n["noise_tail_db"] = std::vector<double>(m.noise->tail_db.begin(), m.noise->tail_db.end());
        n["impulses_per_min"] = m.noise->impulses_per_min;
        d["noise"] = n;
    }
    if (!m.uneven.empty()) {
        py::dict u;
        for (const auto& [band, db] : m.uneven) u[py::str(band)] = db;
        d["uneven"] = u;
    }
    if (m.movable) d["movable"] = py::make_tuple(layout_py(m.movable->lay), np(m.movable->snr_db));
    if (m.energy) d["energy"] = std::vector<double>(m.energy->begin(), m.energy->end());
    return d;
}

}  // namespace data2g::bind
