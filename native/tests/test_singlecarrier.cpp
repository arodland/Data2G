// core/singlecarrier without Python: the turbo decoder on audio that holds no burst (noise, silence, too little of it),
// where it must come through with finite LLRs, the same for any pool size; linalg::eigh_ql, which its fits stand on.
// Its accuracy is tests/test_native_singlecarrier.py's. Run under the sanitizers and TSan too.
#include "singlecarrier/singlecarrier.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <vector>

#include "check.hpp"
#include "generated/config.hpp"
#include "util/linalg.hpp"
#include "util/pool.hpp"

using namespace data2g;
namespace sc = singlecarrier;
using cd = std::complex<double>;

int main() {
    std::mt19937 rng(3);
    std::normal_distribution<double> normal;

    for (const int n : {1, 2, 3, 30}) {  // A = V diag(lam) V^H, V unitary; with a repeated eigenvalue
        const auto N = static_cast<std::size_t>(n);
        std::vector<cd> a(N * N), v;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j <= i; ++j) {
                a[i * N + j] = i == j ? cd(1.0) : (i > 2 ? cd(normal(rng), normal(rng)) : cd(0.0));
                a[j * N + i] = std::conj(a[i * N + j]);
            }
        auto work = a;
        const auto lam = linalg::eigh_ql(work, v, n);
        double off = 0.0;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j) {
                cd x = 0.0, one = 0.0;
                for (std::size_t k = 0; k < N; ++k) {
                    x += v[i * N + k] * lam[k] * std::conj(v[j * N + k]);
                    one += v[i * N + k] * std::conj(v[j * N + k]);
                }
                off = std::max({off, std::abs(x - a[i * N + j]), std::abs(one - (i == j ? 1.0 : 0.0))});
            }
        check::is_true(off < 1e-12, "eigh_ql: A = V lam V^H, V unitary");
    }

    if (config::PROFILE != "hf") return check::report("test_singlecarrier");  // the modes are HF's: symbols at 8 kHz
    const auto* mode = sc::mode("sc24-16-r3/4");
    check::is_true(mode != nullptr, "a mode by its name");
    check::is_true(sc::mode("w48-16qam-r3/4") == nullptr, "no other mode");
    constexpr int CW = 9;
    const auto n = static_cast<std::size_t>(sc::burst_seconds(*mode, CW) * config::FS);
    std::vector<double> noise(n);
    for (auto& x : noise) x = normal(rng);
    auto decode = [&](const std::vector<double>& y, int threads) {
        pool::set_threads(threads);
        sc::Turbo t(*mode, CW, 10.0);
        for (std::size_t have = 0; have < y.size(); have = std::min(have + 1600, y.size())) t.first(std::span(y).first(have), 0, false);
        t.first(y, 0);
        check::is_true(t.looked() == t.blocks(), "every block looked at");
        t.again(y, 0, t.soft(), std::vector<std::uint8_t>(CW, 0));
        const auto out = t.soft();
        bool finite = true;
        for (const double x : out.data) finite = finite && std::isfinite(x);
        check::is_true(finite, "finite LLRs");
        check::is_true(y.size() < n || t.dark_s() > 3, "the known words are not there");
        return out.data;
    };
    check::is_true(decode(noise, 1) == decode(noise, 4), "any pool size, the same bits");
    decode(std::vector<double>(n, 0.0), 2);
    decode(std::vector<double>(noise.begin(), noise.begin() + 9000), 2);
    check::is_true(!sc::read_header(noise, 4000, 0.0, sc::band(*mode)), "no header in noise");
    check::is_true(!sc::read_header({}, 0, 0.0, sc::band(*mode)), "no header in nothing");
    return check::report("test_singlecarrier");
}
