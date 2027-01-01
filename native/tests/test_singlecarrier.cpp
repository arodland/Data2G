// core/singlecarrier without Python: the turbo decoder on audio that holds no burst (noise, silence, too little of it),
// where it must come through with finite LLRs, the same for any pool size; linalg::eigh_ql, which its fits stand on.
// Then bursts through receiver::Receiver, their first looks run on another thread as the engine's worker does, and two
// decoders of one burst at once. Accuracy is tests/test_native_singlecarrier.py's. Run under the sanitizers and TSan too.
#include "singlecarrier/singlecarrier.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <optional>
#include <random>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "arq/phy.hpp"
#include "check.hpp"
#include "codes/codes.hpp"
#include "generated/config.hpp"
#include "receiver/receiver.hpp"
#include "util/linalg.hpp"
#include "util/pool.hpp"

using namespace data2g;
namespace sc = singlecarrier;
using cd = std::complex<double>;

namespace {

// Three bursts, the second cut short, through a receiver fed `feed` samples at a time; `worker`: its decode steps on a thread.
void receives(int feed, bool worker) {
    std::mt19937 rng(7);
    std::normal_distribution<double> normal(0.0, 0.02);
    const auto& mode = *sc::mode("sc24-16-r2/3");
    const auto& spec = codes::spec(mode);
    std::vector<arq::Bytes> sent;
    std::vector<double> y(4000, 0.0);
    for (int b = 0; b < 3; ++b) {
        constexpr int N = 5;
        Mat<std::uint8_t> coded(N, static_cast<std::size_t>(mode.coded_bits));
        for (int i = 0; i < N; ++i) {
            arq::Bytes p(static_cast<std::size_t>(spec.payload_bytes));
            for (auto& x : p) x = static_cast<std::uint8_t>(rng());
            const auto c = codes::encode(spec, p, 0, 0, i);
            std::copy(c.begin(), c.end(), coded[static_cast<std::size_t>(i)]);
            if (b != 1) sent.push_back(std::move(p));
        }
        auto x = sc::modulate_coded(coded, mode);
        if (b == 1) std::fill(x.begin() + 8000, x.end(), 0.0), x.resize(x.size() + 6 * config::FS, 0.0);
        for (const double v : x) y.push_back(v / sc::full_level(mode));
    }
    y.resize(y.size() + 4000, 0.0);
    for (auto& v : y) v += normal(rng);

    auto accept = modem::Accept::of();
    accept.single_s = 16.0;
    receiver::Receiver rx(accept);
    std::vector<receiver::BurstEvent> bursts;
    const auto step = [&](std::vector<receiver::Receiver::Item> items) {
        for (auto& it : items) {
            if (auto* f = std::get_if<receiver::StreamFeed>(&it)) receiver::run(*f);
            else if (auto* d = std::get_if<receiver::DecodeRequest>(&it)) bursts.push_back(receiver::decode(std::move(*d), accept));
            else if (auto* b = std::get_if<receiver::BurstEvent>(&it)) bursts.push_back(std::move(*b));
        }
    };
    std::thread busy;
    for (std::size_t at = 0; at < y.size(); at += static_cast<std::size_t>(feed)) {
        auto items = rx.feed_deferred(std::span(y).subspan(at, std::min(y.size() - at, static_cast<std::size_t>(feed))));
        if (busy.joinable()) busy.join();
        if (worker) busy = std::thread(step, std::move(items));
        else step(std::move(items));
    }
    if (busy.joinable()) busy.join();
    // (the cut one is let go once its known words have been gone release_s, or ends unread)
    std::vector<arq::Bytes> got[2];
    for (auto& b : bursts) {
        if (!b.rx) continue;
        const arq::Heard heard{.single = std::make_shared<const sc::Received>(std::move(std::get<sc::Received>(*b.rx)))};
        const auto read = [&heard](std::vector<arq::Bytes>& out) {
            arq::ModemRx m(heard);
            for (int i = 0; i < m.n_cw(); ++i)
                for (auto& p : m.raw(i)) out.push_back(std::move(p));
        };
        std::thread other(read, std::ref(got[1]));
        read(got[0]);
        other.join();
    }
    check::is_true(got[0] == sent, "both whole bursts read, nothing of the one that stopped");
    check::is_true(got[1] == got[0], "two decoders of one burst at once read the same");
    check::is_true(!rx.busy(), "nothing pending at the end");
}

// A burst that never reads: every pass it may have, no more, none past a spent budget.
void passes() {
    std::mt19937 rng(9);
    std::normal_distribution<double> normal;
    const auto& mode = *sc::mode("sc24-16-r3/4");
    std::vector<double> y(static_cast<std::size_t>(sc::burst_seconds(mode, 3) * config::FS));
    for (auto& v : y) v = normal(rng);
    const sc::Lock lock{&mode, 3, 0, static_cast<std::int64_t>(y.size()), 2000, 0.0, 1.0};
    const arq::Heard heard{.single = std::make_shared<const sc::Received>(sc::Stream(lock, y).finish(y.size()))};
    arq::ModemRx all(heard);
    check::is_true(all.raw(0).empty() && all.dd_refines() == sc::TURBO - 1, "every pass");
    check::is_true(all.raw(1).empty() && all.dd_refines() == sc::TURBO - 1, "and no more for the next slot");
    double now = 0.0;
    arq::ModemRx timed(heard, nullptr, 10.0, nullptr, true, [&now] { return now += 1.0; });
    timed.raw(0);
    check::is_true(timed.dd_refines() > 0 && timed.dd_refines() < sc::TURBO - 1, "until one more would not fit the budget");
    now = 0.0;
    arq::ModemRx slow(heard, nullptr, 1.5, nullptr, true, [&now] { return now += 1.0; });
    // looks at the clock: made, may a pass start, its start, its decodes in. Then given up, and never timed as a whole
    check::is_true(slow.raw(0).empty() && now == 4.0, "a first pass far too slow is given up after its first decodes");
    check::is_true(slow.raw(1).empty() && now == 4.0, "and the other slots are not decoded once more");
    arq::ModemRx none(heard, nullptr, 0.0);
    check::is_true(none.raw(0).empty() && none.dd_refines() == 0, "no budget, no pass");
}

// What is decoded at once after a pass is what is decoded one at a time (one thread): alone, and as a session asks.
void decodes_ahead() {
    const auto& mode = *sc::mode("sc24-256-r3/4");
    const auto& spec = codes::spec(mode);
    constexpr int N = 9;
    int some = 0;
    for (const double level : {0.021, 0.022, 0.023, 0.024, 0.026}) {  // from most read to few
        std::mt19937 rng(11);
        std::normal_distribution<double> normal(0.0, level);
        Mat<std::uint8_t> coded(N, static_cast<std::size_t>(mode.coded_bits));
        for (int i = 0; i < N; ++i) {
            arq::Bytes p(static_cast<std::size_t>(spec.payload_bytes));
            for (auto& x : p) x = static_cast<std::uint8_t>(rng());
            const auto c = codes::encode(spec, p, 0, arq::mask_value({1, 0, i}), i);
            std::copy(c.begin(), c.end(), coded[static_cast<std::size_t>(i)]);
        }
        const auto x = sc::modulate_coded(coded, mode);
        std::vector<double> y(4000, 0.0);
        for (std::size_t i = 0; i < x.size(); ++i)  // a weaker echo, 1 ms late
            y.push_back((x[i] + (i >= 8 ? 0.7 * x[i - 8] : 0.0)) / sc::full_level(mode) / 1.7);
        y.resize(y.size() + 4000, 0.0);
        for (auto& v : y) v += normal(rng);
        const auto b = receiver::receive_any(y, 8000, std::nullopt, false, true);
        const arq::Heard heard{.single = std::make_shared<const sc::Received>(std::get<sc::Received>(*b))};
        std::vector<std::vector<arq::Bytes>> alone[2];
        std::vector<std::optional<arq::Bytes>> asked[2];
        std::map<arq::SoftKey, std::vector<double>> kept[2];
        int passes[2][2];
        for (const int w : {0, 1}) {
            pool::set_threads(w ? 4 : 1);
            arq::ModemRx rx(heard);
            for (int i = 0; i < N; ++i) alone[w].push_back(rx.raw(i));
            passes[w][0] = rx.dd_refines();
            arq::SoftStore store;
            arq::ModemRx session(heard, &store);
            std::vector<arq::DecodeRequest> reqs;
            for (int i = 0; i < N; ++i) reqs.push_back({i, {1, 0, i}, 0, arq::SoftKey{false, 0, i, 0}});
            session.prepare(reqs);
            for (const auto& q : reqs) asked[w].push_back(session.decode(q.slot, q.mask, q.rv, &q.key));
            passes[w][1] = session.dd_refines();
            for (const auto& [k, v] : store) kept[w][k] = v.buf;
        }
        check::is_true(alone[0] == alone[1] && passes[0][0] == passes[1][0], "one thread and four read the same");
        check::is_true(asked[0] == asked[1] && passes[0][1] == passes[1][1], "as a session asks too");
        check::is_true(kept[0] == kept[1], "and keep the same soft bits of what fails");
        some += passes[0][0] > 0 && std::any_of(alone[0].begin(), alone[0].end(), [](const auto& g) { return !g.empty(); });
    }
    check::is_true(some > 0, "a pass was made and something was read");
    pool::set_threads(0);
}

}  // namespace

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
    pool::set_threads(3);
    receives(800, false);
    receives(1777, true);
    passes();
    decodes_ahead();
    return check::report("test_singlecarrier");
}
