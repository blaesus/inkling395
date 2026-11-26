// Shared helpers: half floats, timing, errors and a small thread pool for the CPU reference.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ink {

[[noreturn]] inline void fail(const std::string & msg) {
    throw std::runtime_error(msg);
}

#define INK_CHECK(cond, msg) do { if (!(cond)) ::ink::fail(std::string(msg) + " (" #cond ")"); } while (0)

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal: normalise
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) { mant <<= 1; --exp; }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// round to nearest even, as the GPU's packHalf2x16 and ggml's FP32_TO_FP16 do
inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x7f800000u) {                       // inf or nan
        return uint16_t(sign | 0x7c00u | (absx > 0x7f800000u ? 0x200u : 0));
    }
    if (absx >= 0x477ff000u) {                       // overflows to inf
        return uint16_t(sign | 0x7c00u);
    }
    if (absx < 0x38800000u) {                        // subnormal or zero in half
        if (absx < 0x33000000u) return uint16_t(sign);
        const uint32_t e = absx >> 23;
        uint32_t m = (absx & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126 - e;              // 14 + (113 - e)
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return uint16_t(sign | r);
    }
    uint32_t r = absx - 0x38000000u;                 // rebias exponent 127 -> 15
    const uint32_t rem = r & 0x1fffu;
    r >>= 13;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return uint16_t(sign | r);
}

inline float round_f16(float f) { return f16_to_f32(f32_to_f16(f)); }

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// A fixed pool: parallel_for(n, fn) runs fn(i) for i in [0, n) on all threads, chunked by an atomic counter.
class ThreadPool {
public:
    explicit ThreadPool(unsigned n = 0) {
        if (n == 0) n = std::max(1u, std::thread::hardware_concurrency());
        n_ = n;
        for (unsigned t = 1; t < n_; ++t) workers_.emplace_back([this] { loop(); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto & w : workers_) w.join();
    }
    unsigned size() const { return n_; }

    void parallel_for(int64_t n, const std::function<void(int64_t)> & fn, int64_t grain = 1) {
        if (n <= 0) return;
        if (n <= grain || n_ == 1) {
            for (int64_t i = 0; i < n; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = &fn;
            n_items_ = n;
            grain_ = grain;
            next_.store(0);
            pending_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return pending_ == 0; });
        job_ = nullptr;
    }

private:
    void work() {
        for (;;) {
            const int64_t i0 = next_.fetch_add(grain_);
            if (i0 >= n_items_) break;
            const int64_t i1 = std::min(n_items_, i0 + grain_);
            for (int64_t i = i0; i < i1; ++i) (*job_)(i);
        }
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
            }
            work();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--pending_ == 0) done_cv_.notify_one();
            }
        }
    }

    unsigned n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int64_t)> * job_ = nullptr;
    std::atomic<int64_t> next_{0};
    int64_t n_items_ = 0, grain_ = 1;
    unsigned pending_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

} // namespace ink
