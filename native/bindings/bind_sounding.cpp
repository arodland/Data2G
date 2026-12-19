// scripts/sounding.py's sequence over native/core/arq/sounding, for tests/test_native_sounding.py.
#include <chrono>

#include "arq/sounding.hpp"
#include "convert.hpp"

namespace data2g::bind {

void bind_sounding(py::module_& m) {
    namespace S = arq::sounding;
    auto s = m.def_submodule("sounding");
    s.def("random_bytes", [](std::uint32_t seed, std::uint32_t n, std::uint32_t slot, std::size_t count) {
        const auto b = S::random_bytes(seed, n, slot, count);
        return py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
    });
    s.def("bands", [](const std::string& set) {
        const auto b = S::bands(set);
        return std::vector<std::string>(b.begin(), b.end());
    });
    s.def("samples", [](const std::string& call, const std::string& set, int rounds) { return S::samples(call, set, rounds); },
          py::arg("call"), py::arg("set"), py::arg("rounds") = S::ROUNDS);
    // (submode, cap, [payload per slot]) per burst
    s.def("bursts", [](const std::string& set) {
        py::list out;
        for (const auto& b : S::bursts(set)) {
            py::list slots;
            for (const auto& sl : b.slots)
                slots.append(py::make_tuple(py::make_tuple(sl.mask_id.key, sl.mask_id.direction, sl.mask_id.seq),
                                            py::bytes(reinterpret_cast<const char*>(sl.payload.data()), sl.payload.size())));
            out.append(py::make_tuple(b.submode, b.cap, slots));
        }
        return out;
    });
    s.def("audio", [](const std::string& call, const std::string& set, int rounds) {
        const auto a = S::audio(call, set, rounds);
        {
            py::gil_scoped_release release;
            while (!a->wait(a->size(), std::chrono::seconds(1))) {}
        }
        const auto v = a->view();
        return np(std::vector<double>(v.begin(), v.end()));
    }, py::arg("call"), py::arg("set"), py::arg("rounds") = S::ROUNDS);
}

}  // namespace data2g::bind
