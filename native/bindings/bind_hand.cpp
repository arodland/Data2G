// data2g.hand over native/core/hand, for tests/test_native_hand.py's parity checks.
#include "convert.hpp"
#include "hand/hand.hpp"
#include "hand/handcall.hpp"

namespace data2g::bind {

void bind_hand(py::module_& m) {
    auto h = m.def_submodule("hand");
    h.def("channel_freq", &hand::channel_freq);
    h.def("channels_within", &hand::channels_within);
    h.def("crc_init", &hand::crc_init);
    h.def("modulate", [](int tag, std::uint64_t payload, int c) {
        return np(hand::modulate(tag, hand::payload_bits(payload), c));
    });
    h.def("tx_audio", [](int tag, std::uint64_t payload, int channel, double cfo) {
        return np(hand::tx_audio(tag, payload, channel, cfo));
    });
    h.def("decode_window", [](const In<double>& y, std::optional<int> tag, const std::vector<int>& channels, std::int64_t nominal,
                              const std::string& round) {  // tag None: any (hand.decode_window's)
        const hand::Round grids = round == "cheap" ? hand::ROUND_CHEAP : hand::ROUND_FULL;
        py::list out;
        for (const auto& r : hand::decode_window(vec(y), tag.value_or(-1), channels, nominal, grids))
            out.append(py::dict(py::arg("c") = r.c, py::arg("payload") = r.payload, py::arg("snr") = r.snr, py::arg("dt_ms") = r.dt_ms,
                                py::arg("tag") = r.tag));
        return out;
    }, py::arg("y"), py::arg("tag"), py::arg("channels"), py::arg("nominal"), py::arg("round") = "full");
    // data2g.handcall, for tests/test_handcall.py
    auto c = m.def_submodule("handcall");
    c.def("pack_call", [](const std::string& call) { return handcall::pack_call(call); });
    c.def("unpack_call", &handcall::unpack_call);
    c.def("pack", [](const std::string& call, int tag, double delay_s, int channels, int client) {
        return handcall::pack(call, tag, delay_s, channels, client);
    });
    c.def("unpack", [](std::uint64_t p) -> py::object {
        const auto u = handcall::unpack(p);
        if (!u) return py::none();
        return py::make_tuple(u->call, u->tag, u->delay_s, u->channels, u->client);
    });
    c.def("tx_audio", [](std::uint64_t payload, const std::string& form, int cap) {
        return np(handcall::tx_audio(payload, handcall::form(form).value(), cap));
    }, py::arg("payload"), py::arg("form"), py::arg("cap") = 0);
}

}  // namespace data2g::bind
