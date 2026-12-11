// data2g.codes over native/core/codes. Specs cross by name (a submode, a
// CPM mode or a CPM control codeword); per-row arguments may be scalars;
// bits and soft bits are numpy arrays, payloads bytes.
#include "convert.hpp"
#include <optional>

namespace data2g::bind {

namespace {

const codes::Spec& cspec(const std::string& name) {
    const auto* s = codes::spec(name);
    if (!s) throw py::key_error("no code spec " + name);
    return *s;
}

// A scalar or per-row argument (crc_mask, index, rvs); None: the default.
template <typename T>
std::vector<T> per_row(const py::object& o) {
    if (o.is_none()) return {};
    const auto a = In<std::int64_t>::ensure(o);
    if (!a) throw py::type_error("expected an integer or an integer array");
    std::vector<T> v(static_cast<std::size_t>(a.size()));
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<T>(a.data()[i]);
    return v;
}

py::list payload_list(const std::vector<codes::Payload>& ps) {
    py::list out;
    for (const auto& p : ps) out.append(py::make_tuple(to_bytes(p.data), p.ok));
    return out;
}

py::array_t<bool> flags(const std::vector<std::uint8_t>& v) { return np<bool>(std::span<const std::uint8_t>(v)); }

// spread / despread on (rows, n_cw * N) uint8 or float64, dtype kept.
template <bool Spread>
py::array shuffle(const py::array& x, int n_cw, int m, int group, int nc) {
    auto go = [&]<typename T>(T) -> py::array {
        const auto a = mat(In<T>(x));
        Mat<T> out(a.rows, a.cols);
        for (std::size_t r = 0; r < a.rows; ++r) {
            const auto v = Spread ? codes::spread(a.row(r), n_cw, m, group, nc) : codes::despread(a.row(r), n_cw, m, group, nc);
            std::copy(v.begin(), v.end(), out[r]);
        }
        return np(out);
    };
    if (x.dtype().is(py::dtype::of<std::uint8_t>())) return go(std::uint8_t{});
    if (x.dtype().is(py::dtype::of<double>())) return go(double{});
    throw py::type_error("spread: uint8 or float64 only");
}

void bind_codec(py::module_& c) {
    using codes::Spec;
    auto by_name = [](auto f) { return [f](const std::string& name) { return f(cspec(name)); }; };
    c.def("crc_bits", by_name([](const Spec& s) { return s.crc_bits; }));
    c.def("payload_bytes", by_name([](const Spec& s) { return s.payload_bytes; }));
    c.def("rv_cycle", by_name([](const Spec& s) { return codes::rv_cycle(s); }));
    c.def("buffer_len", by_name([](const Spec& s) { return codes::buffer_len(s); }));
    c.def("ir_extent", [](const std::string& name, int max_rv) { return codes::ir_extent(cspec(name), max_rv); });
    c.def("rv_positions", [](const std::string& name, int rv) {
        return np<std::int64_t>(std::span<const int>(codes::rv_positions(cspec(name), rv)));
    });
    c.def("info_bits", [](const std::string& name, const py::bytes& payload, std::int64_t mask, int index) {
        return np(codes::info_bits(cspec(name), bytes_view(payload), static_cast<std::uint32_t>(mask), index));
    }, py::arg("spec"), py::arg("payload"), py::arg("crc_mask") = 0, py::arg("index") = 0);
    c.def("encode", [](const std::string& name, const py::bytes& payload, int rv, std::int64_t mask, int index) {
        return np(codes::encode(cspec(name), bytes_view(payload), rv, static_cast<std::uint32_t>(mask), index));
    }, py::arg("spec"), py::arg("payload"), py::arg("rv") = 0, py::arg("crc_mask") = 0, py::arg("index") = 0);
    c.def("encode_info", [](const std::string& name, const In<std::uint8_t>& bits, int rv) {
        return np(codes::encode_info(cspec(name), mat(bits), rv));
    }, py::arg("spec"), py::arg("bits"), py::arg("rv") = 0);
    c.def("flip", [](const std::string& name, int index, int rv) { return np(codes::flip(cspec(name), index, rv)); },
          py::arg("spec"), py::arg("index"), py::arg("rv") = 0);
    c.def("plain", [](const std::string& name, const In<double>& soft, int index, int rv) {
        return np(codes::plain(cspec(name), vec(soft), index, rv));
    }, py::arg("spec"), py::arg("soft"), py::arg("index"), py::arg("rv") = 0);
    c.def("soft_len", by_name([](const Spec& s) { return codes::soft_len(s); }));
    c.def("spread", &shuffle<true>, py::arg("x"), py::arg("n_cw"), py::arg("m"), py::arg("group") = 0, py::arg("nc") = 0);
    c.def("despread", &shuffle<false>, py::arg("x"), py::arg("n_cw"), py::arg("m"), py::arg("group") = 0, py::arg("nc") = 0);

    // codes.combine; a float64 C-contiguous writable buf is added to in place, as np.add.at does.
    c.def("combine", [](const std::string& name, py::object buf, const In<double>& soft, py::object rvs) {
        const auto& s = cspec(name);
        Mat<double> b;
        std::optional<py::array_t<double>> target;  // a default array_t is a real (empty) array
        if (!buf.is_none()) {
            auto arr = py::cast<py::array>(buf);
            if (arr.dtype().is(py::dtype::of<double>()) && (arr.flags() & py::array::c_style) && arr.writeable() &&
                arr.ndim() == 2)
                target = py::array_t<double>::ensure(arr);
            b = mat(In<double>(arr));
        }
        codes::combine(s, b, mat(soft), per_row<int>(rvs));
        if (!target) return np(b);
        std::copy(b.data.begin(), b.data.end(), target->mutable_data());
        return *target;
    }, py::arg("spec"), py::arg("buf"), py::arg("soft"), py::arg("rvs"));

    c.def("payloads", [](const std::string& name, const In<std::uint8_t>& bits, const In<std::uint8_t>& conv,
                         py::object masks, py::object index) {
        return payload_list(codes::payloads(cspec(name), mat(bits), vec(conv), per_row<std::uint32_t>(masks),
                                            per_row<int>(index)));
    }, py::arg("spec"), py::arg("bits"), py::arg("converged"), py::arg("crc_mask") = py::none(),
       py::arg("index") = py::none());
    c.def("ldpc_iters", &codes::ldpc_iters);
    c.def("set_ldpc_iters", &codes::set_ldpc_iters, py::arg("n"));
    // iters 0: the configured cap (codes::ldpc_iters)
    c.def("decode_llrs", [](const std::string& name, const In<float>& llr, int iters, py::object masks, py::object index) {
        const auto& s = cspec(name);
        const auto in = mat(llr);
        const auto m = per_row<std::uint32_t>(masks);
        const auto i = per_row<int>(index);
        codes::Info r;
        {
            py::gil_scoped_release unlocked;
            r = codes::decode_llrs(s, in, iters, m, i);
        }
        return py::make_tuple(np(r.bits), flags(r.ok));
    }, py::arg("spec"), py::arg("llr"), py::arg("iters") = 0, py::arg("crc_mask") = py::none(),
       py::arg("index") = py::none());
    c.def("decode_many", [](const std::string& name, const In<float>& soft, py::object masks, py::object index) {
        const auto& s = cspec(name);
        const auto in = mat(soft);
        const auto m = per_row<std::uint32_t>(masks);
        const auto i = per_row<int>(index);
        std::vector<codes::Payload> r;
        {
            py::gil_scoped_release unlocked;
            r = codes::decode_many(s, in, m, i);
        }
        return payload_list(r);
    }, py::arg("spec"), py::arg("soft"), py::arg("crc_mask") = py::none(), py::arg("index") = py::none());
    c.def("decode_buffer", [](const std::string& name, const In<double>& buf, int max_rv, py::object masks,
                              py::object index) {
        const auto& s = cspec(name);
        const auto in = mat(buf);
        const auto m = per_row<std::uint32_t>(masks);
        const auto i = per_row<int>(index);
        std::vector<codes::Payload> r;
        {
            py::gil_scoped_release unlocked;
            r = codes::decode_buffer(s, in, max_rv, m, i);
        }
        return payload_list(r);
    }, py::arg("spec"), py::arg("buf"), py::arg("max_rv") = 0, py::arg("crc_mask") = py::none(),
       py::arg("index") = py::none());
    // codes.decode_posterior: soft a slot's (coded_bits,) soft bits, or buf one (1, L) combined buffer.
    c.def("decode_posterior", [](const std::string& name, std::optional<In<double>> soft,
                                 std::optional<In<double>> buf, int max_rv, int rv) {
        const auto& s = cspec(name);
        if (!buf && !soft) throw py::value_error("decode_posterior: soft or buf");
        if (buf && buf->ndim() == 2 && buf->shape(0) != 1) throw py::value_error("decode_posterior: one buffer row");
        const auto b = buf ? view(*buf) : std::span<const double>{};
        const auto x = buf ? std::span<const double>{} : view(*soft);
        codes::Posterior r;
        {
            py::gil_scoped_release unlocked;
            r = codes::decode_posterior(s, x, b, max_rv, rv);
        }
        return py::make_tuple(np(r.bits), r.ok, np(r.post));
    }, py::arg("spec"), py::arg("soft") = py::none(), py::arg("buf") = py::none(), py::arg("max_rv") = 0,
       py::arg("rv") = 0);
    c.def("decode_raw", [](const std::string& name, const In<float>& soft, py::object index) {
        const auto& s = cspec(name);
        const auto in = mat(soft);
        const auto i = per_row<int>(index);
        codes::Raw r;
        {
            py::gil_scoped_release unlocked;
            r = codes::decode_raw(s, in, i);
        }
        const py::ssize_t B = static_cast<py::ssize_t>(r.cands.rows), L = r.list, k = s.k;
        py::array_t<std::uint8_t> cands({B, L, k});
        std::copy(r.cands.data.begin(), r.cands.data.end(), cands.mutable_data());
        py::array_t<bool> usable({B, L});
        std::copy(r.usable.data.begin(), r.usable.data.end(), usable.mutable_data());
        return py::make_tuple(cands, usable);
    }, py::arg("spec"), py::arg("soft"), py::arg("index") = py::none());
    c.def("check", [](const std::string& name, const In<std::uint8_t>& cands, const In<std::uint8_t>& usable,
                      std::int64_t mask) -> py::object {
        const auto r = codes::check(cspec(name), vec(cands), vec(usable), static_cast<std::uint32_t>(mask));
        return r ? py::object(to_bytes(*r)) : py::object(py::none());
    });
    // (..., n) bits -> descrambled, same shape.
    c.def("descramble", [](const std::string& name, const In<std::uint8_t>& bits, int index) {
        const auto& s = cspec(name);
        py::array_t<std::uint8_t> out(std::vector<py::ssize_t>(bits.shape(), bits.shape() + bits.ndim()));
        const std::size_t n = bits.ndim() ? static_cast<std::size_t>(bits.shape(bits.ndim() - 1)) : 1;
        for (std::size_t r = 0; n && r < static_cast<std::size_t>(bits.size()) / n; ++r) {
            const auto v = codes::descramble(s, std::span(bits.data() + r * n, n), index);
            std::copy(v.begin(), v.end(), out.mutable_data() + r * n);
        }
        return out;
    });
    c.def("systematic_positions", [](const std::string& name) {
        return np<std::int64_t>(std::span<const int>(codes::systematic_positions(cspec(name))));
    });
    c.def("zero_tail", [](const std::string& name, int nbytes) {
        return np<std::int8_t>(std::span<const std::int8_t>(codes::zero_tail(cspec(name), nbytes)));
    });
    c.def("pin", [](const std::string& name, const In<double>& soft, const In<std::int64_t>& known, int index) {
        std::vector<std::int8_t> k(static_cast<std::size_t>(known.size()));
        for (std::size_t i = 0; i < k.size(); ++i) k[i] = static_cast<std::int8_t>(known.data()[i]);
        return np<float>(std::span<const float>(codes::pin(cspec(name), vec(soft), k, index)));
    });
    c.def("pin_buffer", [](const std::string& name, const In<double>& buf, const In<std::int64_t>& known) {
        const auto& s = cspec(name);
        const auto b = mat(buf);
        std::vector<std::int8_t> k(static_cast<std::size_t>(known.size()));
        for (std::size_t i = 0; i < k.size(); ++i) k[i] = static_cast<std::int8_t>(known.data()[i]);
        Mat<double> out(b.rows, b.cols);
        for (std::size_t r = 0; r < b.rows; ++r) {
            const auto v = codes::pin_buffer(s, b.row(r), k);
            std::copy(v.begin(), v.end(), out[r]);
        }
        return np(out);
    });
    c.def("info_llrs", [](const std::string& name, const In<double>& soft, int index) {
        return np<double>(std::span<const double>(codes::info_llrs(cspec(name), vec(soft), index)));
    });
    c.def("info_llrs_buffer", [](const std::string& name, const In<double>& buf) {
        return np<double>(std::span<const double>(codes::info_llrs_buffer(cspec(name), vec(buf))));
    });
    c.def("pad_prior", [](const std::string& name, const In<double>& llr) {
        return np<double>(std::span<const double>(codes::pad_prior(cspec(name), vec(llr))));
    });
    c.def("known_bits", [](const std::string& name, const py::bytes& tmpl, const py::bytes& mask) {
        const std::string t = tmpl, m = mask;
        const auto k = codes::known_bits(cspec(name), std::span(reinterpret_cast<const std::uint8_t*>(t.data()), t.size()),
                                         std::span(reinterpret_cast<const std::uint8_t*>(m.data()), m.size()));
        return np<std::int8_t>(std::span<const std::int8_t>(k));
    });
    c.def("score", [](const std::string& name, const In<double>& soft, const py::bytes& payload, std::uint32_t crc_mask,
                      int index) {
        const std::string p = payload;
        return codes::score(cspec(name), vec(soft), std::span(reinterpret_cast<const std::uint8_t*>(p.data()), p.size()),
                            crc_mask, index);
    });
    c.def("add_prior", [](const std::string& name, const In<double>& soft, const In<double>& prior, int index) {
        return np<float>(std::span<const float>(codes::add_prior(cspec(name), vec(soft), vec(prior), index)));
    });
    c.def("add_prior_buffer", [](const std::string& name, const In<double>& buf, const In<double>& prior) {
        const auto& s = cspec(name);
        const auto b = mat(buf);
        Mat<double> out(b.rows, b.cols);
        for (std::size_t r = 0; r < b.rows; ++r) {
            const auto v = codes::add_prior_buffer(s, b.row(r), vec(prior));
            std::copy(v.begin(), v.end(), out[r]);
        }
        return np(out);
    });
    c.def("polar_order", [](const std::string& name) {
        return np<std::int64_t>(std::span<const int>(codes::polar_order(cspec(name))));
    });
    c.def("decode_raw_pinned", [](const std::string& name, const In<float>& soft, const In<std::int64_t>& known,
                                  int index) {
        const auto& s = cspec(name);
        std::vector<std::int8_t> k(static_cast<std::size_t>(known.size()));
        for (std::size_t i = 0; i < k.size(); ++i) k[i] = static_cast<std::int8_t>(known.data()[i]);
        const auto in = mat(soft);
        codes::Raw r;
        {
            py::gil_scoped_release unlocked;
            r = codes::decode_raw_pinned(s, in, k, index);
        }
        const py::ssize_t B = static_cast<py::ssize_t>(r.cands.rows), L = r.list, K = s.k;
        py::array_t<std::uint8_t> cands({B, L, K});
        std::copy(r.cands.data.begin(), r.cands.data.end(), cands.mutable_data());
        py::array_t<bool> usable({B, L});
        std::copy(r.usable.data.begin(), r.usable.data.end(), usable.mutable_data());
        return py::make_tuple(cands, usable);
    });
    c.def("decode_buffer_raw", [](const std::string& name, const In<double>& buf, int max_rv, py::object known) {
        const auto& s = cspec(name);
        std::vector<std::int8_t> k;
        if (!known.is_none()) {
            const auto a = known.cast<In<std::int64_t>>();
            for (py::ssize_t i = 0; i < a.size(); ++i) k.push_back(static_cast<std::int8_t>(a.data()[i]));
        }
        const auto in = mat(buf);
        codes::Raw r;
        {
            py::gil_scoped_release unlocked;
            r = codes::decode_buffer_raw(s, in, max_rv, k);
        }
        const py::ssize_t B = static_cast<py::ssize_t>(r.cands.rows), L = r.list, K = s.k;
        py::array_t<std::uint8_t> cands({B, L, K});
        std::copy(r.cands.data.begin(), r.cands.data.end(), cands.mutable_data());
        py::array_t<bool> usable({B, L});
        std::copy(r.usable.data.begin(), r.usable.data.end(), usable.mutable_data());
        return py::make_tuple(cands, usable);
    }, py::arg("spec"), py::arg("buf"), py::arg("max_rv") = 0, py::arg("known") = py::none());
    c.def("decode_buffer_pinned", [](const std::string& name, const In<double>& buf, int max_rv,
                                     const In<std::int64_t>& known, std::int64_t mask) {
        const auto& s = cspec(name);
        std::vector<std::int8_t> k(static_cast<std::size_t>(known.size()));
        for (std::size_t i = 0; i < k.size(); ++i) k[i] = static_cast<std::int8_t>(known.data()[i]);
        return payload_list(codes::decode_buffer_pinned(s, mat(buf), max_rv, k, static_cast<std::uint32_t>(mask)));
    });
    c.def("crc_ok", [](const std::string& name, const In<std::uint8_t>& bits, py::object masks, py::object index) {
        return flags(codes::crc_ok(cspec(name), mat(bits), per_row<std::uint32_t>(masks), per_row<int>(index)));
    }, py::arg("spec"), py::arg("bits"), py::arg("crc_mask") = py::none(), py::arg("index") = py::none());
}

}  // namespace

void bind_codes(py::module_& m) {
    auto c = m.def_submodule("codes");
    c.attr("PLAIN") = codes::PLAIN;
    c.def("crc16", [](const py::bytes& b) { return codes::crc16(bytes_view(b)); });
    c.def("crc24", [](const py::bytes& b, std::uint32_t crc) { return codes::crc24(bytes_view(b), crc); },
          py::arg("data"), py::arg("crc") = 0xFFFFFF);
    c.def("crc32", [](const py::bytes& b) { return codes::crc32(bytes_view(b)); });
    c.def("with_crc", [](const py::bytes& payload, int n_crc, std::int64_t mask) {
        return to_bytes(codes::with_crc(bytes_view(payload), n_crc, static_cast<std::uint32_t>(mask)));
    }, py::arg("payload"), py::arg("n_crc"), py::arg("mask") = 0);
    c.def("scramble_seed", &codes::scramble_seed, py::arg("index") = 0);
    c.def("scrambler", [](int k, int seed) { return np(codes::scrambler(k, seed)); },
          py::arg("k"), py::arg("seed") = 0x1FF);
    // Submodes, CPM modes and CPM control codewords, by name.
    c.def("interleaver", [](const std::string& name) { return np<std::int64_t>(cspec(name).perm); });
    c.def("info_pos", [](const std::string& name) { return np<std::int64_t>(cspec(name).info_pos); });
    bind_codec(c);
}

}  // namespace data2g::bind
