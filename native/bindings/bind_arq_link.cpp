// data2g.arq frames, link and session over the C++ core. Station and
// Session are wrapped to look like the Python dataclasses to everything
// that reads them (policies, the engine, the host, the tests):
// - the policy, the received burst and the session's random.Random stay
//   Python objects, called through adapters in the same order and with the
//   same arguments as the Python, so seeded runs draw the same numbers;
// - a TxBurst crosses as data2g.arq.link.TxBurst / Slot;
// - logging goes to Python's "data2g.link" / "data2g.session" loggers.

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "arq/session.hpp"
#include "arq_convert.hpp"

namespace data2g::bind {

using namespace data2g::arq;

namespace {

// --- adapters to the Python objects ---------------------------------------------------

// A member the Python policy leaves at link.Policy's default (or lacks)
// takes the C++ default, which is the same.
class PyPolicy : public Policy {
public:
    explicit PyPolicy(py::object o) : obj(std::move(o)) {}
    py::object obj;

    bool overrides(const char* name) const {
        py::object f = py::getattr(obj, name, py::none());
        if (f.is_none()) return false;
        static const py::handle Policy = link_attr("Policy").release();  // kept for the process
        py::object base = py::getattr(Policy, name, py::none());
        return base.is_none() || !py::getattr(f, "__func__", f).is(base);
    }

    std::pair<std::string, int> choose(Station& st, int escalation) override {
        auto r = obj.attr("choose")(py::cast(&st, py::return_value_policy::reference), escalation).cast<py::sequence>();
        return {r[0].cast<std::string>(), r[1].cast<int>()};
    }
    int payload_bytes(const std::string& m) override { return obj.attr("payload_bytes")(m).cast<int>(); }
    int ctl_payload_bytes(const std::string& m) override {
        return overrides("ctl_payload_bytes") ? obj.attr("ctl_payload_bytes")(m).cast<int>() : payload_bytes(m);
    }
    int max_ctl(const std::string& m) override { return overrides("max_ctl") ? obj.attr("max_ctl")(m).cast<int>() : MAX_CTL; }
    std::optional<Recommendation> recommend(Station& st) override {
        if (!overrides("recommend")) return std::nullopt;
        auto r = obj.attr("recommend")(py::cast(&st, py::return_value_policy::reference)).cast<py::sequence>();
        return Recommendation{r[0].cast<int>(), r[1].cast<int>(), r[2].is_none() ? std::nullopt : std::optional<int>(r[2].cast<int>())};
    }
    bool want_dup() override { return py::bool_(py::getattr(obj, "want_dup", py::bool_(false))); }
    int rv_cycle(const std::string& m) override { return obj.attr("rv_cycle")(m).cast<int>(); }
    bool has_outcome() override { return overrides("outcome"); }
    void outcome(const std::string& m, int decoded, int sent, std::optional<bool> usable) override {
        obj.attr("outcome")(m, decoded, sent, py::arg("usable") = usable);
    }
    std::string mode_name(int rec) override {
        return overrides("mode_name") ? py::str(obj.attr("mode_name")(rec)).cast<std::string>() : std::to_string(rec);
    }
    bool has_airtime() override { return overrides("airtime"); }
    std::optional<double> snr_est() override {
        auto m = py::getattr(obj, "measured", py::none());
        if (!py::bool_(m) || !m.contains("snr_est")) return std::nullopt;
        return m["snr_est"].cast<double>();
    }
    // dup only when set: session.py's on_header passes two arguments
    double airtime(const std::string& m, int n_cw, bool dup) override {
        return (dup ? obj.attr("airtime")(m, n_cw, true) : obj.attr("airtime")(m, n_cw)).cast<double>();
    }
    double peer_airtime(const std::string& m, int n_cw, bool dup) override {
        if (!overrides("peer_airtime")) return airtime(m, n_cw, dup);
        return (dup ? obj.attr("peer_airtime")(m, n_cw, true) : obj.attr("peer_airtime")(m, n_cw)).cast<double>();
    }
    // FM's movable bands
    std::pair<std::string, int> shorten(const std::string& m, int max_cw, std::int64_t queued) override {
        if (!overrides("shorten")) return {m, max_cw};
        return obj.attr("shorten")(m, max_cw, queued).cast<std::pair<std::string, int>>();
    }
    std::optional<std::pair<Bytes, bool>> place_request() override {
        if (!overrides("place_request")) return std::nullopt;
        const py::object r = obj.attr("place_request")();
        if (r.is_none()) return std::nullopt;
        const auto t = r.cast<py::tuple>();
        return std::pair{bytes_of(t[0]), t[1].cast<bool>()};
    }
    void take_place(ByteView b) override {
        if (overrides("take_place")) obj.attr("take_place")(pyb(Bytes(b.begin(), b.end())));
    }
    std::optional<place::Place> place_for(const std::string& m) override {
        return overrides("place_for") ? place_of(obj.attr("place_for")(m)) : std::nullopt;
    }
    bool sound_now(std::int64_t queued) override { return overrides("sound_now") && obj.attr("sound_now")(queued).cast<bool>(); }
    void sounded(const probe::Analysis& a) override {
        if (overrides("sounded")) obj.attr("sounded")(analysis_py(a));
    }
    void heard_start(bool whole) override {
        if (overrides("heard_start")) obj.attr("heard_start")(whole);
    }
    bool take_key_earlier() override {
        if (!py::getattr(obj, "key_earlier", py::bool_(false)).cast<bool>()) return false;
        obj.attr("key_earlier") = false;
        return true;
    }
    const place::Path* path() const override {
        path_ = path_of(py::getattr(obj, "path", py::none()));
        return path_ ? &*path_ : nullptr;
    }
    void keep_path(const place::Path& p) override {
        if (overrides("keep_path")) obj.attr("keep_path")(p);
    }
    mutable std::optional<place::Path> path_;  // path()'s
    void set_front(bool on) override {
        if (py::hasattr(obj, "front")) obj.attr("front") = on;
    }
    void set_rx_front(bool on) override {
        if (py::hasattr(obj, "rx_front")) obj.attr("rx_front") = on;
    }
    std::optional<bool> front() const override {
        if (!py::hasattr(obj, "front")) return std::nullopt;
        return obj.attr("front").cast<bool>();
    }
    void set_tx_const_env(bool on) override {
        if (py::hasattr(obj, "tx_const_env")) obj.attr("tx_const_env") = on;
    }
    void set_peer_const_env(bool on) override {
        if (py::hasattr(obj, "peer_const_env")) obj.attr("peer_const_env") = on;
    }
    void set_single(bool on) override {
        if (py::hasattr(obj, "single")) obj.attr("single") = on;
    }
    // last only when set: a Python policy written before it takes (cap, tries)
    std::string connect_mode(int cap, int tries, bool last) override {
        return (last ? obj.attr("connect_mode")(cap, tries, true) : obj.attr("connect_mode")(cap, tries)).cast<std::string>();
    }
    std::string peer_connect_mode(int cap) override {
        return overrides("peer_connect_mode") ? obj.attr("peer_connect_mode")(cap).cast<std::string>()
                                              : connect_mode(cap, 0, false);
    }
    bool weak_path() override { return overrides("weak_path") && obj.attr("weak_path")().cast<bool>(); }
    void robust_started() override {
        if (overrides("robust_started")) obj.attr("robust_started")();
    }
    bool robust(const std::string& m) override { return overrides("robust") && obj.attr("robust")(m).cast<bool>(); }
    std::optional<double> reply_hold(Station& st, const TxBurst& burst) override {
        if (!overrides("reply_hold")) return std::nullopt;
        return obj.attr("reply_hold")(py::cast(&st, py::return_value_policy::reference),
                                      burst_py(std::make_shared<TxBurst>(burst))).cast<std::optional<double>>();
    }
    void observe(const Measured& m, const std::string& submode, double now) override {
        obj.attr("observe")(to_dict(m), submode, now);
    }
    std::optional<Measured> last_measured() const override {
        auto m = py::getattr(obj, "measured", py::none());
        if (m.is_none() || !py::isinstance<py::dict>(m) || !m.contains("snr_est")) return std::nullopt;
        return measured(m.cast<py::dict>());
    }
    std::optional<std::array<double, 4>> last_mi() const override {
        auto m = py::getattr(obj, "measured", py::none());
        if (m.is_none() || !py::isinstance<py::dict>(m)) return std::nullopt;
        std::array<double, 4> out{};
        for (std::size_t i = 0; i < arq::CONSTS.size(); ++i) {
            const py::str k("mi_" + std::string(arq::CONSTS[i]));
            if (!m.contains(k)) return std::nullopt;
            out[i] = m[k].cast<double>();
        }
        return out;
    }
    void update_measured(const Measured& m) override {
        if (overrides("update_measured")) obj.attr("update_measured")(to_dict(m));
    }
    // the engine's energy readings and the reply it waits for (carrier hold, missed energy): without these a
    // C++ Engine driving a Python policy (tools/with_native.py) never fed the shifter's energy inputs
    void observe_energy(double snr_db, double now) override {
        if (overrides("observe_energy")) obj.attr("observe_energy")(snr_db, now);
    }
    void observe_nod(double now) override {
        if (overrides("observe_nod")) obj.attr("observe_nod")(now);
    }
    std::optional<std::pair<std::string, double>> expected_reply() const override {
        if (!overrides("expected_reply")) return std::nullopt;
        return obj.attr("expected_reply")().cast<std::optional<std::pair<std::string, double>>>();
    }
    std::optional<int> next_capacity(const Station& st) const override {
        if (!overrides("next_capacity")) return std::nullopt;
        return obj.attr("next_capacity")(py::cast(const_cast<Station*>(&st), py::return_value_policy::reference))
            .cast<std::optional<int>>();
    }
};

std::shared_ptr<Policy> policy_of(py::object o) { return std::make_shared<PyPolicy>(std::move(o)); }
py::object policy_py(const std::shared_ptr<Policy>& p) {
    auto* a = dynamic_cast<PyPolicy*>(p.get());
    return a ? a->obj : py::none();
}

class PyRx : public RxBurst {
public:
    explicit PyRx(py::object o) : obj(std::move(o)), sub(obj.attr("submode").cast<std::string>()), n(obj.attr("n_cw").cast<int>()) {}
    py::object obj;
    std::string sub;
    int n;

    const std::string& submode() const override { return sub; }
    int n_cw() const override { return n; }
    py::object key(const SoftKey* k) const {
        if (!k) return py::none();
        if (k->ctl && k->peer) return py::make_tuple("rep", k->peer, 0);  // REPEAT_KEY, REPEAT_SESSION_KEY
        if (k->ctl) return py::make_tuple("ctl", py::module_::import("builtins").attr("id")(obj), k->index);
        return py::make_tuple(k->peer, k->seq);
    }
    std::optional<Bytes> decode(int slot, const MaskId& mask, int rv, const SoftKey* k) override {
        auto r = obj.attr("decode")(slot, mask_tuple(mask), rv, key(k));
        if (r.is_none()) return std::nullopt;
        return bytes_of(r);
    }
    void forget(const SoftKey& k) override { obj.attr("forget")(key(&k)); }
    // link.py asks hasattr(rx, "decode_known"), and getattr(rx, "n_ctl_slots", 0)
    bool can_prime() const override { return py::hasattr(obj, "decode_known"); }
    std::optional<Bytes> decode_known(int slot, const MaskId& mask, ByteView tmpl, ByteView tmask, bool pair) override {
        auto r = obj.attr("decode_known")(slot, mask_tuple(mask), pyb(Bytes(tmpl.begin(), tmpl.end())),
                                          pyb(Bytes(tmask.begin(), tmask.end())), pair);
        if (r.is_none()) return std::nullopt;
        return bytes_of(r);
    }
    bool can_repeat() const override { return py::hasattr(obj, "decode_repeat"); }
    std::optional<Bytes> decode_repeat(int slot, const MaskId& mask, const SoftKey& k) override {
        auto r = obj.attr("decode_repeat")(slot, mask_tuple(mask), key(&k));
        if (r.is_none()) return std::nullopt;
        return bytes_of(r);
    }
    int n_ctl_slots() const override { return py::getattr(obj, "n_ctl_slots", py::int_(0)).cast<int>(); }
    // link.py asks getattr(rx, "nod", False)
    const probe::Analysis* sounding() const override {
        if (!sounding_ && py::hasattr(obj, "sounding")) sounding_ = analysis_of(obj.attr("sounding"));
        return sounding_ ? &*sounding_ : nullptr;
    }
    mutable std::optional<probe::Analysis> sounding_;
    bool is_nod() const override { return py::getattr(obj, "nod", py::bool_(false)).cast<bool>(); }
    std::optional<Measured> measure_data(const Measured& m) override {
        if (!py::hasattr(obj, "measure_data")) return std::nullopt;
        auto r = obj.attr("measure_data")(to_dict(m));
        if (r.is_none()) return std::nullopt;
        return measured(r.cast<py::dict>());
    }
};

class PyRng : public Rng {
public:
    explicit PyRng(py::object o) : obj(std::move(o)) {}
    py::object obj;
    std::int64_t randrange(std::int64_t n) override { return obj.attr("randrange")(n).cast<std::int64_t>(); }
    double uniform(double a, double b) override { return obj.attr("uniform")(a, b).cast<double>(); }
};

// link.COMPRESS, which tests monkeypatch, read at each build as Python does.
void sync_compress(Station& s) {
    s.compress = py::bool_(link_attr("COMPRESS"));
    s.inline_data = py::bool_(link_attr("INLINE"));  // link.INLINE likewise
    s.prime = py::bool_(link_attr("PRIME"));  // link.PRIME likewise (read at each handle)
}

// A Station whose internal builds (from on_timeout, or the session) see an
// instance override of the Python method, as Python's self.build would.
class PyStation : public Station {
public:
    using Station::Station;
    TxBurstPtr build(bool fresh, bool nod) override {
        py::handle self = py::detail::get_object_handle(static_cast<Station*>(this), py::detail::get_type_info(typeid(Station)));
        if (self) {
            py::dict d = py::getattr(self, "__dict__");
            if (d.contains("build")) {
                py::object f = d["build"];
                py::dict kw;
                if (!fresh) kw["fresh"] = false;
                if (nod) kw["nod"] = true;
                return burst_cpp(f(**kw));
            }
        }
        sync_compress(*this);
        return Station::build(fresh, nod);
    }
};

// session.py's tunables as Python has them now (a study patches the module).
SessionTuning py_tuning() {
    auto S = py::module_::import("data2g.arq.session");
    auto d = [&](const char* n) { return S.attr(n).cast<double>(); };
    auto i = [&](const char* n) { return S.attr(n).cast<int>(); };
    auto pair = [&](const char* n) { return S.attr(n).cast<std::pair<double, double>>(); };
    SessionTuning t;
    t.connect_tries = i("CONNECT_TRIES");
    t.disc_tries = i("DISC_TRIES");
    t.reply_start_s = d("REPLY_START_S");
    t.disc_budget_s = d("DISC_BUDGET_S");
    t.idle_close_s = d("IDLE_CLOSE_S");
    std::tie(t.keepalive_lo_s, t.keepalive_hi_s) = pair("KEEPALIVE_S");
    std::tie(t.chat_keepalive_lo_s, t.chat_keepalive_hi_s) = pair("CHAT_KEEPALIVE_S");
    t.keepalive_doubling = py::bool_(S.attr("KEEPALIVE_DOUBLING"));
    t.link_lost_s = d("LINK_LOST_S");
    t.wake_guard_s = d("WAKE_GUARD_S");
    t.wake_jitter_s = d("WAKE_JITTER_S");
    t.wake_tries = i("WAKE_TRIES");
    t.chat_wake_tries = i("CHAT_WAKE_TRIES");
    t.repeat_max_s = d("REPEAT_MAX_S");
    return t;
}

// A Session that takes session.py's tunables when made, and whose timeouts
// go through an instance override of _on_timeout, as Python's self._on_timeout
// would (scripts/linksim.py wraps it to count timeouts).
class PySession : public Session {
public:
    template <typename... A>
    explicit PySession(A&&... a) : Session(std::forward<A>(a)...) {
        tune = py_tuning();
    }

    void on_timeout(double now) override {
        {
            py::gil_scoped_acquire gil;
            py::handle self = py::detail::get_object_handle(static_cast<Session*>(this), py::detail::get_type_info(typeid(Session)));
            if (self) {
                py::dict d = py::getattr(self, "__dict__");
                if (d.contains("_on_timeout")) {
                    d["_on_timeout"](now);
                    return;
                }
            }
        }
        Session::on_timeout(now);
    }

    // One Python object per C++ burst, so a repeat (station.last_sent sent
    // again) is the same object, as in Python: scripts/linksim.py and
    // test_arq_session's channel key on burst identity. Holding the pointer
    // keeps its address from being reused while cached.
    py::object burst_obj(const TxBurstPtr& b) {
        if (!b) return py::none();
        for (const auto& [p, o] : bursts)
            if (p == b) return o;
        py::object o = burst_py(b);
        bursts.emplace_back(b, o);
        if (bursts.size() > 8) bursts.erase(bursts.begin());  // repeats are of the latest few
        return o;
    }
    // The C++ burst behind a Python one it handed out, so on_tx_end's
    // identity check (nak) holds; a burst made in Python is converted.
    TxBurstPtr burst_ptr(const py::object& o) {
        for (const auto& [p, c] : bursts)
            if (c.is(o)) return p;
        return burst_cpp(o);
    }
    std::vector<std::pair<TxBurstPtr, py::object>> bursts;

protected:
    std::shared_ptr<Station> make_station(int direction, bool master_, int key) override {
        auto st = std::make_shared<PyStation>(direction, policy, master_, key, std::nullopt, cap, chat);
        st->nod = nods;  // as Session::make_station
        policy->set_front((peer_caps & CAP_NOFRONT) == 0);
        policy->set_rx_front((local_caps() & CAP_NOFRONT) == 0);
        policy->set_tx_const_env((local_req() & REQ_TX_CONST_ENV) != 0);
        policy->set_peer_const_env((peer_req & REQ_TX_CONST_ENV) != 0);
        st->single = (local_caps() & peer_caps & CAP_SINGLE) != 0;
        policy->set_single(st->single);
        st->nod_peer = (peer_caps & CAP_NODS) != 0;
        st->nofront_peer = (peer_caps & CAP_NOFRONT) != 0;
        return st;
    }
};

// One Python object per C++ burst (PySession::burst_obj), so `is` holds across poll and _out.
static py::object burst_of(Session& s, const TxBurstPtr& b) {
    auto* p = dynamic_cast<PySession*>(&s);
    return p ? p->burst_obj(b) : burst_py(b);
}

template <typename K, typename V, typename F>
py::dict dict_of(const std::map<K, V>& m, F f) {
    py::dict d;
    for (const auto& [k, v] : m) d[py::cast(k)] = f(v);
    return d;
}

py::set set_of(const std::set<std::int64_t>& s) {
    py::set out;
    for (auto x : s) out.add(py::int_(x));
    return out;
}

py::object counter(const std::map<std::string, std::int64_t>& m) {
    py::dict d;
    for (const auto& [k, v] : m) d[py::str(k)] = v;
    return py::module_::import("collections").attr("Counter")(d);
}

}  // namespace

std::shared_ptr<Policy> py_policy(py::object o) { return policy_of(std::move(o)); }
std::shared_ptr<Rng> py_rng(py::object o) { return std::make_shared<PyRng>(std::move(o)); }
std::shared_ptr<Session> py_session(const std::string& call, std::shared_ptr<Policy> policy, std::shared_ptr<Rng> rng,
                                    const std::vector<std::string>& aliases, double stats_interval_s) {
    return std::make_shared<PySession>(call, std::move(policy), 1.0, std::move(rng), aliases, stats_interval_s);
}

void bind_arq_link(py::module_& m) {
    // the GIL taken: an engine's worker logs too
    set_log_sink({[](const char* name, int level) {
                      py::gil_scoped_acquire gil;
                      return py::module_::import("logging").attr("getLogger")(name).attr("isEnabledFor")(level).cast<bool>();
                  },
                  [](const char* name, int level, const std::string& msg) {
                      py::gil_scoped_acquire gil;
                      py::module_::import("logging").attr("getLogger")(name).attr("log")(level, "%s", msg);
                  }});

    // bind_arq (the gear shifter) made the submodule and registers first
    auto a = py::reinterpret_borrow<py::module_>(m.attr("arq"));

    // --- frames ---
    py::class_<Core, std::shared_ptr<Core>>(a, "Core")
        .def(py::init([](int ftype, int n_ctl, int burst_seq, int acted_on, int cum, bool reply_lost, int k, int recommend,
                         int size_hint) {
                 return std::make_shared<Core>(Core{ftype, n_ctl, burst_seq, acted_on, cum, reply_lost, k, recommend, size_hint});
             }),
             py::arg("ftype") = ARQ, py::arg("n_ctl") = 1, py::arg("burst_seq") = 0, py::arg("acted_on") = 0, py::arg("cum") = 0,
             py::arg("reply_lost") = false, py::arg("k") = 0, py::arg("recommend") = 0, py::arg("size_hint") = 1)
        .def_readwrite("ftype", &Core::ftype)
        .def_readwrite("n_ctl", &Core::n_ctl)
        .def_readwrite("burst_seq", &Core::burst_seq)
        .def_readwrite("acted_on", &Core::acted_on)
        .def_readwrite("cum", &Core::cum)
        .def_readwrite("reply_lost", &Core::reply_lost)
        .def_readwrite("k", &Core::k)
        .def_readwrite("recommend", &Core::recommend)
        .def_readwrite("size_hint", &Core::size_hint)
        .def("pack", [](const Core& c) { return pyb(c.pack()); })
        .def_static("unpack", [](const py::bytes& b) { return std::make_shared<Core>(Core::unpack(bytes_of(b))); })
        .def("__eq__", [](const Core& x, const py::object& y) { return py::isinstance<Core>(y) && x == y.cast<const Core&>(); })
        .def("__repr__", [](const Core& c) {
            return format("Core(ftype=%d, n_ctl=%d, burst_seq=%d, acted_on=%d, cum=%d, reply_lost=%s, k=%d, recommend=%d, size_hint=%d)",
                          c.ftype, c.n_ctl, c.burst_seq, c.acted_on, c.cum, c.reply_lost ? "True" : "False", c.k, c.recommend,
                          c.size_hint);
        });

    // Control holds its Core by reference and its ext as a dict, as the dataclass does.
    struct PyControl {
        std::shared_ptr<Core> core;
        py::dict ext;
    };
    auto to_ext = [](const py::dict& d) {
        Ext e;
        for (auto [k, v] : d) e[k.cast<int>()] = bytes_of(v);
        return e;
    };
    py::class_<PyControl>(a, "Control")
        .def(py::init([](std::shared_ptr<Core> core, std::optional<py::dict> ext) {
                 return PyControl{std::move(core), ext ? *ext : py::dict()};
             }),
             py::arg("core"), py::arg("ext") = py::none())
        .def_readwrite("core", &PyControl::core)
        .def_readwrite("ext", &PyControl::ext)
        .def("pack", [to_ext](PyControl& c, int pb) {
            Control ctl{*c.core, to_ext(c.ext)};
            auto out = ctl.pack(pb);
            c.core->n_ctl = ctl.core.n_ctl;
            py::list l;
            for (const auto& p : out) l.append(pyb(p));
            return l;
        })
        .def_static("unpack", [](const py::iterable& payloads) {
            std::vector<Bytes> ps;
            for (auto p : payloads) ps.push_back(bytes_of(p));
            const Control c = Control::unpack(ps);
            return PyControl{std::make_shared<Core>(c.core), dict_of(c.ext, pyb)};
        });

    a.def("nod_family", [](int key, int direction, int bn8, int acted8) {
        const auto f = nod::family({key, direction, bn8, acted8});
        py::array_t<std::int64_t> out({nod::M, nod::L});
        auto o = out.mutable_unchecked<2>();
        for (int k = 0; k < nod::M; ++k)
            for (int l = 0; l < nod::L; ++l) o(k, l) = f[static_cast<std::size_t>(k)][static_cast<std::size_t>(l)];
        return out;
    });
    a.def("nod_detect", [](const py::array_t<double, py::array::c_style | py::array::forcecast>& x, std::int64_t lo,
                           std::int64_t hi, double cfo, const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& fam)
              -> py::object {
        nod::Family f(nod::M);
        auto fr = fam.unchecked<2>();
        for (int k = 0; k < nod::M; ++k)
            for (int l = 0; l < nod::L; ++l) f[static_cast<std::size_t>(k)][static_cast<std::size_t>(l)] = static_cast<int>(fr(k, l));
        const auto d = nod::detect({x.data(), static_cast<std::size_t>(x.size())}, lo, hi, cfo, f);
        if (!d) return py::none();
        return py::make_tuple(d->meaning, d->start, d->score);
    });
    a.def("pack_bitmap", [](const py::iterable& received, int cum) {
        std::set<int> r;
        for (auto x : received) r.insert(x.cast<int>());
        return pyb(pack_bitmap(r, cum));
    });
    a.def("unpack_bitmap", [](const py::bytes& b, int cum) {
        py::set out;
        for (int x : unpack_bitmap(bytes_of(b), cum)) out.add(py::int_(x));
        return out;
    });
    a.def("pack_rv", [](const std::vector<int>& rvs) { return pyb(pack_rv(rvs)); });
    a.def("unpack_rv", [](const py::bytes& b, int k) { return unpack_rv(bytes_of(b), k); });
    a.def("pack_flags", [](const py::iterable& flags) {
        std::vector<bool> f;
        for (auto x : flags) f.push_back(py::bool_(py::reinterpret_borrow<py::object>(x)));
        return pyb(pack_flags(f));
    });
    a.def("unpack_flags", [](const py::bytes& b, int n) {
        py::list out;
        for (bool x : unpack_flags(bytes_of(b), n)) out.append(py::bool_(x));
        return out;
    });
    a.def("deflate", [](const py::bytes& hist, const py::bytes& data) { return pyb(deflate(bytes_of(hist), bytes_of(data))); });
    a.def("deflate_fit", [](const py::bytes& hist, const py::bytes& data, int pb) -> py::object {
        auto r = deflate_fit(bytes_of(hist), bytes_of(data), pb);
        if (!r) return py::none();
        return py::make_tuple(r->first, pyb(r->second));
    });
    a.def("inflate", [](const py::bytes& hist, const py::bytes& payload) { return pyb(inflate(bytes_of(hist), bytes_of(payload))); });
    a.def("pack_call", [](const std::string& c) { return pyb(pack_call(c)); });
    a.def("unpack_call", [](const py::bytes& b) { return unpack_call(bytes_of(b)); });
    a.def("pack_call_b40", &pack_call_b40);
    a.def("unpack_call_b40", &unpack_call_b40);
    a.attr("COMPACT_BYTES") = COMPACT_BYTES;
    a.def("to_records", [](const py::bytes& b) { return pyb(to_records(bytes_of(b))); });
    py::class_<RecordReader>(a, "RecordReader")
        .def(py::init<>())
        .def_property_readonly("buf", [](const RecordReader& r) { return pyb(r.buf); })
        .def_readwrite("delivered", &RecordReader::delivered)
        .def("feed", [](RecordReader& r, const py::bytes& b) { return pyb(r.feed(bytes_of(b))); });

    // --- link ---
    a.def("unwrap", &unwrap);
    a.def("ctl_mask", [](int d, int i, int key) { return mask_tuple(ctl_mask(d, i, key)); }, py::arg("direction"), py::arg("i"),
          py::arg("key") = 0);
    a.def("data_mask",
          [](int d, std::int64_t seq, int key, bool comp, int epoch) { return mask_tuple(data_mask(d, seq, key, comp, epoch)); },
          py::arg("direction"), py::arg("seq"), py::arg("key") = 0, py::arg("comp") = false, py::arg("epoch") = 0);

    py::class_<Codeword>(a, "Codeword")
        .def_readonly("seq", &Codeword::seq)
        .def_readonly("start", &Codeword::start)
        .def_readonly("length", &Codeword::length)
        .def_readonly("submode", &Codeword::submode)
        .def_property_readonly("payload", [](const Codeword& c) { return pyb(c.payload); })
        .def_readonly("heard", &Codeword::heard)
        .def_readonly("comp", &Codeword::comp)
        .def_readonly("cstart", &Codeword::cstart)
        .def_readonly("first_bn", &Codeword::first_bn)
        .def_readonly("comp_known", &Codeword::comp_known);

    py::class_<TxSide>(a, "TxSide")
        .def(py::init<>())
        .def("write", [](TxSide& t, const py::object& b) { t.write(bytes_of(b)); })
        .def("new_codeword", [](TxSide& t, const std::string& submode, int pb, bool compress, std::int64_t bn) {
            return t.new_codeword(submode, pb, compress, bn);  // a copy
        })
        .def_property_readonly("buf", [](const TxSide& t) { return pyb(t.buf); })
        .def_readonly("buf_off", &TxSide::buf_off)
        .def_readonly("stream_end", &TxSide::stream_end)
        .def_property_readonly("cws", [](const TxSide& t) { return dict_of(t.cws, [](const Codeword& c) { return py::cast(c); }); })
        .def_readonly("base", &TxSide::base)
        .def_readonly("next", &TxSide::next)
        .def_property_readonly("ack", [](const TxSide& t) -> py::object {
            if (!t.ack) return py::none();
            return py::make_tuple(t.ack->first, py::module_::import("builtins").attr("frozenset")(set_of(t.ack->second)));
        })
        .def_readonly("acked", &TxSide::acked)
        .def_readonly("acked_wire", &TxSide::acked_wire)
        .def_readonly("acked_plain", &TxSide::acked_plain)
        .def_property_readonly("hist", [](const TxSide& t) { return pyb(t.hist); })
        .def_readonly("hist_off", &TxSide::hist_off)
        .def("pending", &TxSide::pending)
        .def("unsent", &TxSide::unsent)
        .def("unacked", &TxSide::unacked)
        .def("missing", &TxSide::missing)
        .def("clean", &TxSide::clean, py::arg("upto") = py::none())
        .def("queued", &TxSide::queued, py::arg("vara") = false)
        .def("end_limbo", &TxSide::end_limbo)
        .def_readonly("limbo", &TxSide::limbo)
        .def_readwrite("cleaned", &TxSide::cleaned);

    py::class_<RxSide>(a, "RxSide")
        .def_readonly("cum", &RxSide::cum)
        .def_readonly("submode", &RxSide::submode)
        .def_property_readonly("buf", [](const RxSide& r) {
            return dict_of(r.buf, [](const std::pair<Bytes, bool>& v) { return py::make_tuple(pyb(v.first), v.second); });
        })
        .def_property_readonly("harq", [](const RxSide& r) {
            return dict_of(r.harq, [](const std::vector<RxSide::HarqTx>& txs) {
                py::list out;
                for (const auto& t : txs)
                    out.append(py::make_tuple(t.rv, py::make_tuple(t.mi[0], t.mi[1], t.mi[2], t.mi[3])));
                return out;
            });
        })
        .def_property_readonly("reader", [](RxSide& r) { return &r.reader; }, py::return_value_policy::reference_internal)
        .def_property_readonly("out", [](const RxSide& r) { return pyb(r.out); })
        .def_property_readonly("hist", [](const RxSide& r) { return pyb(r.hist); })
        .def_readonly("wire", &RxSide::wire)
        .def_readonly("plain", &RxSide::plain)
        .def_property_readonly("comp_seqs", [](const RxSide& r) { return set_of(r.comp_seqs); });

    py::class_<Station, std::shared_ptr<Station>>(a, "Station", py::dynamic_attr())
        .def(py::init([](int direction, py::object policy, bool master, int key, std::optional<int> max_misses, int cap, bool chat,
                         bool nod, bool nod_peer, bool nofront_peer, bool single) {
                 auto s = std::make_shared<PyStation>(direction, policy_of(std::move(policy)), master, key, max_misses, cap, chat);
                 s->nod = nod;
                 s->nod_peer = nod_peer;
                 s->nofront_peer = nofront_peer;
                 s->single = single;
                 return std::shared_ptr<Station>(s);
             }),
             py::arg("direction"), py::arg("policy"), py::arg("master") = false, py::arg("key") = 0,
             py::arg("max_misses") = LINK_LOST_MISSES, py::arg("cap") = 2, py::arg("chat") = false, py::arg("nod") = false,
             py::arg("nod_peer") = false, py::arg("nofront_peer") = false, py::arg("single") = false)
        .def_readwrite("nod", &Station::nod)
        .def_readwrite("nofront_peer", &Station::nofront_peer)
        .def_readwrite("single", &Station::single)
        .def("_said", [](const Station& s, std::int64_t bn) -> py::object {
            const int v = s.said(bn);
            return v == REPLY_NONE ? py::object(py::none()) : py::object(py::int_(v));
        })
        .def_readwrite("nod_peer", &Station::nod_peer)
        .def("nod_family", [](const Station& s) -> py::object {
            const auto k = s.nod_family();
            if (!k) return py::none();
            return py::make_tuple((*k)[0], (*k)[1], (*k)[2], (*k)[3]);
        })
        .def("nod_payload", [](const Station& s, int meaning) -> py::object {
            const auto p = s.nod_payload(meaning);
            return p ? py::object(pyb(*p)) : py::none();
        })
        .def("nod_rx", [](const Station& s, int meaning) {
            const auto p = s.nod_payload(meaning);
            return py::module_::import("data2g.arq.nod").attr("NodRx")(
                NOD_MODE, mask_tuple(ctl_mask(s.peer(), 0, s.key)), p ? py::object(pyb(*p)) : py::none());
        })
        .def_readonly("direction", &Station::direction)
        .def_property_readonly("policy", [](const Station& s) { return policy_py(s.policy); })
        .def_readonly("master", &Station::master)
        .def_readonly("key", &Station::key)
        .def_readwrite("max_misses", &Station::max_misses)
        .def_readwrite("cap", &Station::cap)
        .def_readonly("last_rx_data", &Station::last_rx_data)
        .def_readwrite("peer_recommend", &Station::peer_recommend)
        .def_readwrite("peer_size_hint", &Station::peer_size_hint)
        .def_readwrite("chat", &Station::chat)
        .def_readonly("peer_chat", &Station::peer_chat)
        .def_readonly("peer_queued", &Station::peer_queued)
        .def_property_readonly("peer_drained", &Station::peer_drained)
        .def_readonly("sent_drained", &Station::sent_drained)
        .def_readwrite("sounding_due", &Station::sounding_due)
        .def_readonly("peer_wants_dup", &Station::peer_wants_dup)
        .def_readonly("peer_reply_lost", &Station::peer_reply_lost)
        .def_readonly("peer_abandon", &Station::peer_abandon)
        .def_readwrite("peer_reply_recommend", &Station::peer_reply_recommend)
        .def_readwrite("now", &Station::now)
        .def_readonly("tx_end", &Station::tx_end)
        .def_property_readonly("tx", [](Station& s) { return &s.tx; }, py::return_value_policy::reference_internal)
        .def_property_readonly("rx", [](Station& s) { return &s.rx; }, py::return_value_policy::reference_internal)
        .def_property_readonly("stats", [](const Station& s) { return counter(s.stats); })
        .def_property_readonly("state", [](const Station& s) { return s.state == LinkState::FAILED ? "failed" : "active"; })
        .def_readonly("fail_reason", &Station::fail_reason)
        .def_readonly("bursts_sent", &Station::bursts_sent)
        .def_property_readonly("last_sent", [](const Station& s) { return burst_py(s.last_sent); })
        .def_readonly("peer_burst", &Station::peer_burst)
        .def_readonly("reply_lost", &Station::reply_lost)
        .def_readonly("misses", &Station::misses)
        .def_readonly("reply_escalation", &Station::reply_escalation)
        .def_property_readonly("recovering", &Station::recovering)
        .def_readonly("esc_floor", &Station::esc_floor)
        .def_readonly("_clean", &Station::clean_)
        .def_readonly("_sent_esc", &Station::sent_esc_)
        .def_readonly("no_progress", &Station::no_progress)
        .def_readonly("resyncs", &Station::resyncs)
        .def_readonly("resync_due", &Station::resync_due)
        .def_readonly("_latest", &Station::latest)
        .def_readonly("_confirmed", &Station::confirmed)
        .def_property_readonly("_sent_seqs", [](const Station& s) { return dict_of(s.sent_seqs, [](const auto& v) { return py::cast(v); }); })
        .def_property_readonly("peer", &Station::peer)
        .def("write", [](Station& s, const py::object& b) { s.write(bytes_of(b)); })
        .def("read", [](Station& s) { return pyb(s.read()); })
        .def("build", [](Station& s, bool fresh, bool nod) {
            sync_compress(s);
            return burst_py(s.Station::build(fresh, nod));
        }, py::arg("fresh") = true, py::arg("nod") = false)
        .def("on_timeout", [](Station& s, bool allow_repeat) { return burst_py(s.on_timeout(allow_repeat)); },
             py::arg("allow_repeat") = true)
        .def("handle", [](Station& s, py::object rx) {
            sync_compress(s);
            PyRx r(std::move(rx));
            return s.handle(r);
        })
        .def("expect", [](const Station& s, py::object rx) {
            PyRx r(std::move(rx));
            py::list out;
            for (const auto& h : s.expect(r)) out.append(py::make_tuple(pyb(h.tmpl), pyb(h.mask), h.pair));
            return out;
        })
        .def("answered", &Station::answered)
        .def("settle_limbo", &Station::settle_limbo)
        .def("_ctl_pair", [](Station& s, py::object rx, int slot, int i) -> py::object {
            PyRx r(std::move(rx));
            auto p = s.ctl_pair(r, slot, i);
            return p ? py::object(pyb(*p)) : py::none();
        })
        .def("expected_modes", &Station::expected_modes)
        .def("new_available", &Station::new_available)
        .def("data_in_flight", &Station::data_in_flight);

    // --- session ---
    a.def("session_key", &session_key);
    a.def("_frame_desc", [](const py::bytes& b, std::optional<int> sub) { return frame_desc(bytes_of(b), sub.value_or(0)); },
          py::arg("body"), py::arg("sub") = py::none());

    // The session's Python view keeps one wrapper per station in its
    // __dict__, so attributes set on it (a test's build override) last.
    auto station_py = [](Session& s, py::object self) -> py::object {
        py::dict d = py::getattr(self, "__dict__");
        if (d.contains("_station_override")) return d["_station_override"];
        if (!s.station) return py::none();
        if (d.contains("_station_obj")) {
            py::object o = d["_station_obj"];
            if (o.cast<Station*>() == s.station.get()) return o;
        }
        py::object o = py::cast(s.station);
        d["_station_obj"] = o;
        return o;
    };
    py::class_<Session, std::shared_ptr<Session>>(a, "Session", py::dynamic_attr())
        .def(py::init([](std::string call, py::object policy, double t_turn, py::object rng, std::vector<std::string> aliases,
                         double stats_interval_s, std::function<bool(const std::string&, const std::string&)> accept_connect) {
                 std::shared_ptr<Rng> r;
                 if (!rng.is_none()) r = std::make_shared<PyRng>(rng);
                 auto* s = new PySession(std::move(call), policy_of(std::move(policy)), t_turn, r, std::move(aliases), stats_interval_s);
                 s->accept_connect = std::move(accept_connect);
                 return static_cast<Session*>(s);
             }),
             py::arg("call"), py::arg("policy"), py::arg("t_turn") = 1.0, py::arg("rng") = py::none(),
             py::arg("aliases") = std::vector<std::string>{}, py::arg("stats_interval_s") = 60.0,
             py::arg("accept_connect") = py::none())
        .def_readwrite("call", &Session::call)
        .def_property_readonly("policy", [](const Session& s) { return policy_py(s.policy); })
        .def_readwrite("t_turn", &Session::t_turn)
        .def_readwrite("peer_t_turn", &Session::peer_t_turn)
        .def("peer_turn", &Session::peer_turn)
        .def_property_readonly("rng", [](const Session& s) -> py::object {
            auto* r = dynamic_cast<PyRng*>(s.rng.get());
            return r ? r->obj : py::none();
        })
        .def_property_readonly("state", [](const Session& s) { return state_name(s.state); })
        .def_readwrite("peer", &Session::peer)
        .def_readwrite("cap", &Session::cap)
        .def_readwrite("own_cap", &Session::own_cap)
        .def_property("station", [station_py](py::object self) { return station_py(self.cast<Session&>(), self); },
                      [](py::object self, py::object v) { py::getattr(self, "__dict__")["_station_override"] = v; })
        .def_property_readonly("events", [](py::object self) {
            // a list the engine clears in place (events[:] = []): new events
            // are moved into it at each read
            auto& s = self.cast<Session&>();
            py::dict d = py::getattr(self, "__dict__");
            if (!d.contains("_events_list")) d["_events_list"] = py::list();
            py::list l = d["_events_list"];
            for (const auto& e : s.events) l.append(e);
            s.events.clear();
            return l;
        })
        .def_readonly("close_reason", &Session::close_reason)
        .def_readwrite("chat", &Session::chat)  // Python's attribute: set_chat() is the one that reaches the station
        .def_readwrite("nods", &Session::nods)
        .def_readwrite("nofront", &Session::nofront)
        .def_readwrite("single", &Session::single)
        .def_readwrite("tx_const_env", &Session::tx_const_env)
        .def("band_search", &Session::band_search)
        .def_readwrite("caps", &Session::caps)
        .def_readwrite("req", &Session::req)
        .def_readwrite("peer_caps", &Session::peer_caps)
        .def_readwrite("peer_req", &Session::peer_req)
        .def("local_caps", &Session::local_caps)
        .def("local_req", &Session::local_req)
        .def_property_readonly("aliases", [](const Session& s) { return py::tuple(py::cast(s.aliases)); })
        .def_readwrite("stats_interval_s", &Session::stats_interval_s)
        .def_readwrite("accept_connect", &Session::accept_connect)
        .def_property_readonly("_out", [](Session& s) { return burst_of(s, s.out); })
        .def_property_readonly("_nak", [](Session& s) { return burst_of(s, s.nak); })
        .def_readonly("_due", &Session::due)
        .def_readonly("_deadline", &Session::deadline)
        .def_readonly("_build_at", &Session::build_at)
        .def_readonly("_hold", &Session::hold)
        .def("idle", &Session::idle_connected)
        .def("reply_late", &Session::reply_late)
        .def_property_readonly("master", &Session::master)
        .def("expecting", &Session::expecting)
        .def_property_readonly("_pending_write", [](const Session& s) { return pyb(s.pending_write); })
        .def_readonly("_nonce", &Session::nonce)
        .def_readonly("_tries", &Session::tries)
        .def_property("connect_tries", [](const Session& s) { return s.tune.connect_tries; },  // None: CONNECT_TRIES
                      [](Session& s, std::optional<int> n) { s.tune.connect_tries = n ? *n : py_tuning().connect_tries; })
        .def_readonly("_wakes", &Session::wakes)
        .def("_on_timeout", [](Session& s, double now) { s.Session::on_timeout(now); })
        .def("set_chat", &Session::set_chat)
        .def("listen", &Session::listen)
        .def("connect", &Session::connect)
        .def("disconnect", &Session::disconnect)
        .def("abort", &Session::abort)
        .def("write", [](Session& s, const py::object& b) { s.write(bytes_of(b)); })
        .def("read", [](Session& s) { return pyb(s.read()); })
        .def("queued_bytes", [](const Session& s, bool vara) {
            const auto [unsent, unacked] = s.queued_bytes(vara);
            return py::make_tuple(unsent, unacked);
        }, py::arg("vara") = false)
        .def("poll", [](Session& s, double now) { return burst_of(s, s.poll(now)); })
        .def("next_event", &Session::next_event)
        .def("claims", [](const Session& s, py::object rx) {
            PyRx r(std::move(rx));
            return s.claims(r);
        })
        .def("foreign", [](Session& s, py::object rx) {
            PyRx r(std::move(rx));
            return s.foreign(r);
        })
        .def("on_tx_end", [](Session& s, const py::object& burst, double now) {
            auto* p = dynamic_cast<PySession*>(&s);
            s.on_tx_end(p ? p->burst_ptr(burst) : burst_cpp(burst), now);
        })
        .def("on_header", &Session::on_header)
        .def("on_cw", &Session::on_cw)
        .def("on_rx", [](Session& s, py::object rx, double now) {
            PyRx r(std::move(rx));
            s.on_rx(r, now);
        })
        .def("answer_disc", [](Session& s, py::object rx, double now) {
            PyRx r(std::move(rx));
            return s.answer_disc(r, now);
        });
}

}  // namespace data2g::bind
