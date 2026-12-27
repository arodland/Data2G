// data2g-bench-tx: time to build a burst's audio (arq::tx_audio: encode, modulate, clip, filter, front) for the
// longest burst a receiver accepts in each selectable mode, up to MAX_AIR_S on air: OFDM at receive_accept's codewords
// (one control, the rest data), CPM a dup control and tables::CPM.max_data data codewords; as the engine sends it
// (full_scale), and streamed (tx_stream: until the first second is ready, and in all). Two arms: every data codeword at RV 0, and
// every second one at RV 1 (modes whose rv_cycle > 1). "enc" is codes::encode of the slots alone. Median of --reps.
//
//   data2g-bench-tx [--reps N] [--threads N] [--mode NAME]... [--tx-path mic|flat]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "arq/engine.hpp"
#include "arq/phy.hpp"
#include "codes/codes.hpp"
#include "cpm/cpm.hpp"
#include "modem/modem.hpp"
#include "util/pool.hpp"

using namespace data2g;
using namespace data2g::arq;
using Steady = std::chrono::steady_clock;

constexpr double MAX_AIR_S = 20.0;  // benchmark cap: longer bursts are not worth timing (the shifter plans up to 12 s)

namespace {

template <class F>
double median_ms(int reps, F&& f) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Steady::now();
        f();
        t.push_back(std::chrono::duration<double, std::milli>(Steady::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    int reps = 5, threads = 0;
    std::vector<std::string> only;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 < argc && a == "--reps") reps = std::atoi(argv[++i]);
        else if (i + 1 < argc && a == "--threads") threads = std::atoi(argv[++i]);
        else if (i + 1 < argc && a == "--mode") only.emplace_back(argv[++i]);
        else if (i + 1 < argc && a == "--tx-path") modem::set_tx_path(argv[++i]);  // FM's; default mic
        else {
            std::fprintf(stderr, "usage: data2g-bench-tx [--reps N] [--threads N] [--mode NAME]... [--tx-path mic|flat]\n");
            return 2;
        }
    }
    if (threads > 0) pool::set_threads(threads);
    const auto accept = receive_accept();
    std::mt19937 rng(1);
    std::printf("%-22s %4s %7s %9s %9s %9s %9s %9s %9s\n", "mode", "n_cw", "air_s", "rv0_ms", "rv0_enc", "rv1_ms",
                "rv1_enc", "first_1s", "stream");
    for (const Mode& m : modes()) {
        if (!selectable(m) || (!only.empty() && std::find(only.begin(), only.end(), m.name) == only.end())) continue;
        int n_ctl = 1, n_data = 0;
        if (m.is_cpm()) {
            n_ctl = 2, n_data = tables::CPM.max_data;
        } else {
            const auto it = std::find_if(accept.max_cw.begin(), accept.max_cw.end(),
                                         [&](const auto& p) { return p.first == m.ofdm; });
            if (it == accept.max_cw.end()) continue;
            n_data = it->second - 1;
        }
        while (n_data > 0 && burst_seconds(m, n_ctl + n_data, n_ctl == 2) > MAX_AIR_S) --n_data;
        TxBurst b{std::string(m.name)};
        const auto pay = [&](int n) {
            Bytes p(static_cast<std::size_t>(n));
            for (auto& v : p) v = static_cast<std::uint8_t>(rng());
            return p;
        };
        for (int i = 0; i < n_ctl; ++i) b.slots.push_back({ctl_mask(0, 0), i, pay(ctl_payload_bytes(m))});
        for (int i = 0; i < n_data; ++i) b.slots.push_back({data_mask(0, i), 0, pay(payload_bytes(m))});
        const auto& ctl_spec = m.is_cpm() ? codes::spec(cpm::ctl(cpm::grid_of(*m.cpm))) : codes::spec(*m.ofdm);
        const auto& data_spec = m.is_cpm() ? codes::spec(*m.cpm) : codes::spec(*m.ofdm);
        const auto run = [&](double& total, double& enc) {
            total = median_ms(reps, [&] { volatile auto n = full_scale(tx_audio(b), &b).size(); (void)n; });
            enc = median_ms(reps, [&] {
                for (std::size_t i = 0; i < b.slots.size(); ++i) {
                    const auto& s = b.slots[i];
                    volatile auto n = codes::encode(static_cast<int>(i) < n_ctl ? ctl_spec : data_spec, s.payload, s.rv,
                                                    mask_value(s.mask_id), static_cast<int>(i)).size();
                    (void)n;
                }
            });
        };
        double t0, e0, t1 = NAN, e1 = NAN;
        run(t0, e0);
        if (rv_cycle(m) > 1) {
            for (int i = 0; i < n_data; ++i) b.slots[static_cast<std::size_t>(n_ctl + i)].rv = i % 2;
            run(t1, e1);
        }
        const double air = static_cast<double>(tx_audio(b).size()) / config::FS;
        // streamed (#412): until the first second is ready, and the whole burst a piece at a time
        double first = NAN, all = NAN;
        if (tx_stream(b)) {
            first = median_ms(reps, [&] { volatile auto n = tx_stream(b)->produce(config::FS); (void)n; });
            all = median_ms(reps, [&] {
                auto s = tx_stream(b);
                volatile auto n = s->produce(s->size());
                (void)n;
            });
        }
        std::printf("%-22s %4d %7.2f %9.1f %9.2f %9.1f %9.2f %9.1f %9.1f\n", std::string(m.name).c_str(), n_ctl + n_data,
                    air, t0, e0, t1, e1, first, all);
        std::fflush(stdout);
    }
}
