// A small thread pool for splitting a range of rows across threads.
// Workers spin between jobs (the model issues hundreds of small jobs per token,
// so waking threads through a condition variable would cost more than the work).
#pragma once
#include <atomic>
#include <functional>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#define GOLD_PAUSE() _mm_pause()
#else
#define GOLD_PAUSE() ((void)0)
#endif

class Pool {
public:
    explicit Pool(int n) : n_(n < 1 ? 1 : n) {
        for (int i = 1; i < n_; i++) workers_.emplace_back([this, i] { loop(i); });
    }
    ~Pool() {
        stop_ = true;
        gen_.fetch_add(1, std::memory_order_release);
        for (auto& t : workers_) t.join();
    }
    int size() const { return n_; }

    // Calls fn(begin, end) on n contiguous chunks of [0, total).
    void run(int total, const std::function<void(int, int)>& fn) {
        if (n_ == 1 || total < 2 * n_) { fn(0, total); return; }
        fn_ = &fn;
        total_ = total;
        remaining_.store(n_ - 1, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        chunk(0);
        while (remaining_.load(std::memory_order_acquire) != 0) GOLD_PAUSE();
    }

private:
    int n_;
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> remaining_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int, int)>* fn_ = nullptr;
    int total_ = 0;

    void chunk(int i) {
        long long b = (long long)total_ * i / n_, e = (long long)total_ * (i + 1) / n_;
        if (b < e) (*fn_)((int)b, (int)e);
    }
    void loop(int i) {
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            uint64_t g;
            while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                if (++spins < (1 << 16)) GOLD_PAUSE();
                else std::this_thread::yield();
            }
            seen = g;
            if (stop_) return;
            chunk(i);
            remaining_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
};
