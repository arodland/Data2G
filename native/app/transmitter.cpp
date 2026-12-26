#include "transmitter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <span>
#include <string>
#include <utility>

#ifdef __linux__
#include <pthread.h>
#endif

#include "app/log.hpp"
#include "audio/fifo.hpp"
#include "audio/filters.hpp"
#include "audio/thread.hpp"
#include "generated/config.hpp"
#include "rig/backend.hpp"

namespace data2g::app {

Transmitter::Transmitter(audio::PlaybackFifo& play, int rate, double gain, rig::Keyer::Ptt ptt,
                         rig::Keyer::MustRelease must_release, double off_delay_s, std::function<void(bool)> on_ptt,
                         std::function<void(double)> on_latency)
    : play_(play), rate_(rate), gain_(gain), on_ptt_(std::move(on_ptt)), on_latency_(std::move(on_latency)),
      keyer_(std::move(ptt), play, off_delay_s, [this](const std::string& s) {
          log_line(ERROR, s);
          if (ptt_error_.empty()) ptt_error_ = s;
      }, std::move(must_release)),
      thread_(&Transmitter::run, this) {}

Transmitter::~Transmitter() { stop(); }

void Transmitter::stop() {
    {
        std::lock_guard lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void Transmitter::submit(std::shared_ptr<const arq::TxBuffer> burst, double behind_s, std::size_t from, std::size_t to) {
    to = std::min(to, burst->size());
    const auto t = std::chrono::steady_clock::now() - std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(behind_s));
    {
        std::lock_guard lock(mu_);
        q_.push_back({std::move(burst), generation_.load(), t, std::min(from, to), to, std::nullopt});
    }
    cv_.notify_one();
}

std::future<void> Transmitter::test_ptt() {
    auto silence = std::make_shared<const arq::TxBuffer>(std::vector<double>(static_cast<std::size_t>(PTT_TEST_S * config::FS), 0.0));
    std::future<void> out;
    {
        std::lock_guard lock(mu_);
        if (stop_) throw rig::RigError("the modem is stopping");
        if (active_ || ptt_ || !q_.empty()) throw rig::RigError("the modem is transmitting");
        const std::size_t n = silence->size();
        q_.push_back({std::move(silence), generation_.load(), std::chrono::steady_clock::now(), 0, n, std::promise<void>()});
        out = q_.back().tested->get_future();
    }
    cv_.notify_one();
    return out;
}

void Transmitter::abort() {
    std::lock_guard lock(mu_);
    ++generation_;
    q_.clear();
    cv_.notify_all();
}

// For each burst: key, feed the playback FIFO a block at a time (never more than half a second ahead of the
// card, so an abort is quick), wait for the card to finish, and unkey.
void Transmitter::run() {
#ifdef __linux__
    pthread_setname_np(pthread_self(), "d2g-tx");
#endif
    audio::thread_init("tx");
    const std::size_t block = config::FS / 10;
    const std::size_t ahead = static_cast<std::size_t>(rate_) / 2;
    for (;;) {
        Job job;
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return stop_ || !q_.empty(); });
            if (stop_) break;
            job = std::move(q_.front());
            q_.pop_front();
        }
        if (job.generation != generation_) continue;  // aborted before it began
        ptt_error_.clear();
        const auto tested = [&](const std::string& failed) {  // test_ptt's answer
            if (!job.tested) return;
            if (failed.empty()) job.tested->set_value();
            else job.tested->set_exception(std::make_exception_ptr(rig::RigError(failed)));
        };
        if (play_.stopped()) {
            logf(WARNING, "transmit: no audio output: a %.1f s burst not sent", static_cast<double>(job.to - job.from) / config::FS);
            tested("the audio output has stopped");
            continue;
        }
        const auto stopped = [&] { return stop_ || job.generation != generation_; };
        std::string failed;
        try {
            active_ = true;
            keyer_.key();  // PTT on, the lead queued
            ptt_ = true;
            on_ptt_(true);
            audio::Interpolator interp(rate_);
            const auto& buf = *job.audio;
            const auto a = buf.view().subspan(job.from, job.to - job.from);
            // this burst's account (logged at its end): underruns, waits on the build, and the least audio queued
            // ahead of the card when a block went in (the margin a dropout would have used up)
            const std::uint64_t under0 = play_.underruns();
            int build_waits = 0;
            double build_wait_s = 0.0, least_ahead_s = INFINITY;
            bool stalled = false;  // the card stopped pulling: the radio must not stay keyed waiting for it
            for (std::size_t pos = 0; pos < a.size() && !stopped(); pos += block) {
                auto moved = std::chrono::steady_clock::now();
                for (std::size_t left = play_.queued(); left > ahead && !stopped() && !stalled;) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    const std::size_t now = play_.queued();
                    if (now < left) moved = std::chrono::steady_clock::now();
                    else stalled = std::chrono::steady_clock::now() - moved > std::chrono::duration<double>(audio::PlaybackFifo::STALL_S);
                    left = now;
                }
                if (stalled || play_.stopped()) {
                    stalled = true;
                    logf(ERROR, "transmit: the audio output stopped %.1f s into a burst: PTT off", static_cast<double>(pos) / config::FS);
                    break;
                }
                // streaming TX (#412): the build is far ahead of the air; a wait here is what an underrun would be
                const std::size_t end = std::min(a.size(), pos + block);
                if (buf.ready() < job.from + end) {
                    logf(WARNING, "transmit: build behind the air at %.2f s", static_cast<double>(pos) / config::FS);
                    const auto t0 = std::chrono::steady_clock::now();
                    while (!buf.wait(job.from + end, std::chrono::milliseconds(50)) && !stopped()) {}
                    ++build_waits;
                    build_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                }
                if (stopped()) break;
                if (pos > 0) least_ahead_s = std::min(least_ahead_s, static_cast<double>(play_.queued()) / rate_);
                if (pos == 0 && on_latency_)  // what is queued (the lead) and the card go out ahead of this block
                    on_latency_(std::chrono::duration<double>(std::chrono::steady_clock::now() - job.engine_t).count() +
                                static_cast<double>(play_.queued()) / rate_ + play_.output_latency());
                auto y = interp(a.subspan(pos, std::min(block, a.size() - pos)));
                const double gain = gain_;
                for (auto& v : y) v = std::clamp(v * gain, -1.0, 1.0);
                play_.write(y);
            }
            if (stopped() || stalled) play_.flush();
            if (stalled) failed = "the audio output has stopped";
            else if (stopped()) failed = "the test was interrupted";
            keyer_.unkey([this] { active_ = false; });  // drain, off delay, unmute, PTT off
            const auto under = play_.underruns() - under0;
            const double least_ms = std::isfinite(least_ahead_s) ? 1000 * least_ahead_s : 0.0;
            if (under || build_waits)  // "underrun" only when there was one: tests and users grep for it
                logf(WARNING, "transmit: %.2f s burst, %llu underruns, %d waits on the build (%.0f ms), least queued ahead %.0f ms",
                     static_cast<double>(a.size()) / config::FS, static_cast<unsigned long long>(under), build_waits,
                     1000 * build_wait_s, least_ms);
            else
                logf(INFO, "transmit: %.2f s burst, no gaps, least queued ahead %.0f ms",
                     static_cast<double>(a.size()) / config::FS, least_ms);
            // a PTT off the rig didn't take stays pending in the keyer, and is tried again (it gives up after a few)
            for (int i = 0; keyer_.keyed() && i < 10; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                keyer_.unkey();
            }
        } catch (const std::exception& e) {
            logf(ERROR, "transmit: %s", e.what());
            failed = e.what();
            try {
                keyer_.unkey();  // never leave the radio transmitting
            } catch (...) {
            }
        }
        if (ptt_) on_ptt_(false);  // clients that key the rig themselves release it now
        ptt_ = false;
        active_ = false;
        tested(ptt_error_.empty() ? failed : ptt_error_);
    }
}

}  // namespace data2g::app
