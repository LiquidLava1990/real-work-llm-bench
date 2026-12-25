// Core WorkerPool (engine/include/banz/core/worker_pool.hpp): every chunk of every job runs once, a late or never
// waking worker cannot hang a job, a throwing share is rethrown only after the whole job is done, callers from two
// threads take turns, a job started inside a share runs on that thread. Mode "old" plants the BuildThreadPool wake
// pattern from before d84ed38 (notify_one a needed worker) and passes when that pattern hangs within the given runs,
// which is the fault the new pool rules out. It runs in a forced order, so it hangs on its first run at any load.
// Usage: test_core_worker_pool [runs]   |   test_core_worker_pool old [runs]
#include "banz/core/worker_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using banz::core::WorkerPool;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kWorkers  = 15u;  // as MmeAttnCache: kMaxBuildWorkers - 1
constexpr uint32_t kChunks   = 64u;
constexpr uint32_t kThreads[5] = {2u, 3u, 4u, 5u, 8u};

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
        std::fflush(stdout);
    }
}

void spin(uint32_t t, uint64_t run) {
    const uint32_t n = static_cast<uint32_t>(((t * 7u) + run) % 5u) * 40u;
    for (uint32_t i = 0u; i < n; ++i) __asm__ __volatile__("" ::: "memory");
}

// One job; true when every chunk ran exactly once.
template <typename PoolT>
bool one_run(PoolT& pool, uint32_t threads, uint64_t run) {
    std::vector<std::atomic<uint32_t>> hit(kChunks);
    for (auto& h : hit) h.store(0u, std::memory_order_relaxed);
    pool.run(threads, kChunks, [&](uint32_t t, uint32_t b, uint32_t e) {
        spin(t, run);
        for (uint32_t c = b; c < e; ++c) hit[c].fetch_add(1u, std::memory_order_relaxed);
    });
    return std::all_of(hit.begin(), hit.end(), [](const auto& h) { return h.load() == 1u; });
}

// Runs `body(done_counter)` on a thread; false when the counter stops moving for `stall` (a hang). A hung loop is
// left behind on purpose: the process ends with _Exit in that case.
template <typename Body>
bool runs_without_stall(Body body, std::chrono::milliseconds stall, std::atomic<uint64_t>& done) {
    std::atomic<bool> finished{false};
    std::thread       loop([&] {
        body();
        finished.store(true);
    });
    uint64_t last   = done.load();
    auto     last_t = Clock::now();
    while (!finished.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const uint64_t now_done = done.load();
        if (now_done != last) {
            last   = now_done;
            last_t = Clock::now();
        } else if (Clock::now() - last_t > stall) {
            loop.detach();
            return false;
        }
    }
    loop.join();
    return true;
}

void check_stress(uint64_t runs) {
    WorkerPool            pool(kWorkers);
    std::atomic<uint64_t> done{0u};
    bool                  all_once = true;
    const bool            moved    = runs_without_stall(
        [&] {
            for (uint64_t r = 0u; r < runs && all_once; ++r) {
                all_once = one_run(pool, kThreads[r % 5u], r);
                done.store(r + 1u);
            }
        },
        std::chrono::seconds(5), done);
    check(moved, "stress: no job hangs (" + std::to_string(done.load()) + " runs done)");
    if (!moved) {
        std::printf("test_core_worker_pool: %d checks, %d failures\n", g_checks, g_fails);
        std::fflush(stdout);
        std::_Exit(1);
    }
    check(all_once, "stress: every chunk once in " + std::to_string(runs) + " runs of 2 to 5 and 8 threads");
}

// Every worker sleeps before it looks for work: the caller runs the shares itself, every job still ends.
void check_late_workers() {
    WorkerPool::Hooks hooks;
    hooks.before_wait = [](uint32_t) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); };
    WorkerPool pool(kWorkers, hooks);
    bool       ok = true;
    for (uint64_t r = 0u; r < 2000u && ok; ++r) ok = one_run(pool, kThreads[r % 5u], r);
    check(ok, "late workers: 2,000 jobs, every chunk once");
}

// No worker ever wakes (each blocks before its first wait until the end): every job still ends, on the caller alone.
void check_workers_never_wake() {
    std::mutex              gate_mu;
    std::condition_variable gate_cv;
    bool                    open = false;
    WorkerPool::Hooks       hooks;
    hooks.before_wait = [&](uint32_t) {
        std::unique_lock<std::mutex> lk(gate_mu);
        gate_cv.wait(lk, [&] { return open; });
    };
    {
        WorkerPool            pool(kWorkers, hooks);
        std::atomic<uint64_t> done{0u};
        bool                  ok    = true;
        const bool            moved = runs_without_stall(
            [&] {
                for (uint64_t r = 0u; r < 1000u && ok; ++r) {
                    ok = one_run(pool, kThreads[r % 5u], r);
                    done.store(r + 1u);
                }
            },
            std::chrono::seconds(5), done);
        check(moved && ok, "workers that never wake: 1,000 jobs end on the caller, every chunk once");
        {
            const std::lock_guard<std::mutex> lk(gate_mu);
            open = true;
        }
        gate_cv.notify_all();
    }
}

// A share throws (on whichever thread ran it): run() rethrows it, only after every other share finished, every other
// chunk ran once, and the pool takes the next job.
void check_throw(uint32_t thrower) {
    WorkerPool                         pool(kWorkers);
    std::vector<std::atomic<uint32_t>> hit(kChunks);
    for (auto& h : hit) h.store(0u);
    std::atomic<uint32_t> finished{0u};
    bool                  caught = false;
    uint32_t              seen_finished = 0u;
    try {
        pool.run(4u, kChunks, [&](uint32_t s, uint32_t b, uint32_t e) {
            if (s == thrower) throw std::runtime_error("planted");
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            for (uint32_t c = b; c < e; ++c) hit[c].fetch_add(1u);
            finished.fetch_add(1u);
        });
    } catch (const std::runtime_error& ex) {
        caught        = std::strcmp(ex.what(), "planted") == 0;
        seen_finished = finished.load();
    }
    const std::string tag = "throw in share " + std::to_string(thrower) + ": ";
    check(caught, tag + "run() rethrows the share's exception");
    check(seen_finished == 3u, tag + "run() waits for the 3 other shares first (" + std::to_string(seen_finished) + ")");
    uint32_t ran = 0u;
    for (uint32_t c = 0u; c < kChunks; ++c) ran += hit[c].load();
    check(ran == kChunks - kChunks / 4u, tag + "every other chunk once (" + std::to_string(ran) + ")");
    check(one_run(pool, 4u, 0u), tag + "the pool runs the next job");
}

void check_inline_and_turns() {
    WorkerPool pool(kWorkers);
    uint32_t   calls = 0u, cover = 0u;
    pool.run(1u, kChunks, [&](uint32_t s, uint32_t b, uint32_t e) {
        calls += 1u;
        cover += (s == 0u && b == 0u) ? e : 0u;
    });
    check(calls == 1u && cover == kChunks, "one thread: one share on the caller over every chunk");
    WorkerPool none(0u);
    check(one_run(none, 8u, 0u), "a pool of no workers runs every share on the caller");
    std::atomic<bool> ok{true};
    auto              caller = [&] {
        for (uint64_t r = 0u; r < 5000u; ++r) {
            if (!one_run(pool, kThreads[r % 5u], r)) ok.store(false);
        }
    };
    std::thread a(caller), b(caller);
    a.join();
    b.join();
    check(ok.load(), "two callers take turns: 2 x 5,000 jobs, every chunk once");
}

void check_split() {
    WorkerPool            pool(kWorkers);
    std::mutex            mu;
    std::vector<uint32_t> begins(5u, 99u), ends(5u, 99u);
    pool.run(5u, 64u, [&](uint32_t s, uint32_t b, uint32_t e) {
        const std::lock_guard<std::mutex> lk(mu);
        begins[s] = b;
        ends[s]   = e;
    });
    const std::vector<uint32_t> want_b = {0u, 12u, 25u, 38u, 51u}, want_e = {12u, 25u, 38u, 51u, 64u};
    check(begins == want_b && ends == want_e, "the split of BuildThreadPool: share s over [64 s / 5, 64 (s + 1) / 5)");
}

// A job started from inside a share runs on that thread (a worker's share and the caller's share alike), every inner
// chunk once, and the outer job still ends. Before the per thread re-entry flag this hung on run_mu_.
void check_nested() {
    WorkerPool            pool(kWorkers);
    std::atomic<bool>     from_caller{false}, from_worker{false}, all_once{true};
    std::atomic<uint64_t> done{0u};
    const auto            nested_runs = [&] {
        const std::thread::id caller = std::this_thread::get_id();  // the outer job's calling thread
        for (uint64_t r = 0u; r < 200u; ++r) {
            pool.run(16u, 16u, [&](uint32_t t, uint32_t, uint32_t) {
                (std::this_thread::get_id() == caller ? from_caller : from_worker).store(true);
                if (!one_run(pool, 4u, t)) all_once.store(false);
                std::this_thread::sleep_for(std::chrono::microseconds(50));  // leaves shares for the workers
            });
            done.store(r + 1u);
        }
    };
    const bool moved = runs_without_stall(nested_runs, std::chrono::seconds(5), done);
    check(moved, "nested: a job started inside a share does not hang (" + std::to_string(done.load()) + " of 200)");
    if (!moved) {
        std::printf("test_core_worker_pool: %d checks, %d failures\n", g_checks, g_fails);
        std::fflush(stdout);
        std::_Exit(1);
    }
    check(from_caller.load() && from_worker.load(), "nested: started from the caller's share and from a worker's");
    check(all_once.load(), "nested: every inner chunk once");
}

// ---- mode "old": BuildThreadPool before d84ed38, with a deadline on its last wait so the test can see the hang ----
// The old pattern loses a wake when a notify_one reaches a worker that already did its share of this job (it is
// waiting again, its condition false, so it sleeps on) while a needed worker is never woken. The standard lets
// notify_one wake any waiter; the test takes the newest one, and lets the woken worker get back into the wait before
// the next notify. That order loses the wake on the first job with two or more needed workers, at any load.
class NewestFirstCv {
public:
    explicit NewestFirstCv(std::mutex& mu) : mu_(mu) {}
    template <typename Pred>
    void wait(std::unique_lock<std::mutex>& lk, Pred pred) {  // lk holds mu_
        while (!pred()) {
            Waiter w;
            waiters_.push_back(&w);
            w.cv.wait(lk, [&] { return w.woken; });
        }
    }
    void notify_one() {
        const std::lock_guard<std::mutex> lk(mu_);
        if (waiters_.empty()) return;
        wake(waiters_.back());
        waiters_.pop_back();
    }
    void notify_all() {
        const std::lock_guard<std::mutex> lk(mu_);
        for (Waiter* w : waiters_) wake(w);
        waiters_.clear();
    }
    size_t waiting() {
        const std::lock_guard<std::mutex> lk(mu_);
        return waiters_.size();
    }

private:
    struct Waiter {
        std::condition_variable cv;
        bool                    woken = false;
    };
    static void wake(Waiter* w) {  // under mu_: the waiter cannot leave before the notify
        w->woken = true;
        w->cv.notify_one();
    }
    std::mutex&          mu_;
    std::vector<Waiter*> waiters_;
};

// Forced order: wait (at most 2 s) until `count` workers wait again, so the one just woken is back before the next
// notify.
void wait_until_waiting(NewestFirstCv& cv, size_t count) {
    const auto until = Clock::now() + std::chrono::seconds(2);
    while (cv.waiting() < count && Clock::now() < until) std::this_thread::sleep_for(std::chrono::microseconds(50));
}

struct OldPool {
    using TaskFn = void (*)(void*, uint32_t, uint32_t, uint32_t);
    std::mutex               mu;
    NewestFirstCv            cv_work{mu};
    std::condition_variable  cv_done;
    std::vector<std::thread> workers;
    TaskFn                   fn_ptr = nullptr;
    void*                    fn_ctx = nullptr;
    uint64_t                 gen = 0u;
    uint32_t                 n_qchunks = 0u, n_thr = 1u, active_claimed = 0u;
    std::atomic<uint32_t>    remaining{0u};
    bool                     stop = false, hung = false;

    explicit OldPool(uint32_t n) {
        for (uint32_t w = 0u; w < n; ++w) workers.emplace_back([this] { loop(); });
    }
    ~OldPool() {
        {
            const std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& th : workers) th.join();
    }
    void loop() {
        uint64_t seen = 0u;
        for (;;) {
            TaskFn   f = nullptr;
            void*    c = nullptr;
            uint32_t tid = 0u, n = 1u, q = 0u;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&] { return stop || (gen != seen && active_claimed < n_thr); });
                if (stop) return;
                seen = gen;
                tid  = active_claimed++;
                n = n_thr, q = n_qchunks, f = fn_ptr, c = fn_ctx;
            }
            f(c, tid, (q * tid) / n, (q * (tid + 1u)) / n);
            if (remaining.fetch_sub(1u) == 1u) {
                const std::lock_guard<std::mutex> lk(mu);
                cv_done.notify_one();
            }
        }
    }
    template <typename Fn>
    void run(uint32_t threads, uint32_t nqc, Fn&& task) {
        const uint32_t eff  = std::min<uint32_t>(threads, uint32_t(workers.size()) + 1u);
        const uint32_t need = eff - 1u;
        wait_until_waiting(cv_work, workers.size());  // forced order: every worker idle when the job starts
        {
            const std::lock_guard<std::mutex> lk(mu);
            fn_ptr = [](void* x, uint32_t t, uint32_t b, uint32_t e) { (*static_cast<std::remove_reference_t<Fn>*>(x))(t, b, e); };
            fn_ctx = &task, n_thr = eff, n_qchunks = nqc, active_claimed = 1u;
            remaining.store(need);
            ++gen;
        }
        if (need >= uint32_t(workers.size())) {
            cv_work.notify_all();
        } else {
            for (uint32_t k = 0u; k < need; ++k) {
                const size_t waiting = cv_work.waiting();
                cv_work.notify_one();
                wait_until_waiting(cv_work, waiting);
            }
        }
        task(0u, 0u, nqc / eff);
        std::unique_lock<std::mutex> lk(mu);
        if (!cv_done.wait_for(lk, std::chrono::seconds(2), [&] { return remaining.load() == 0u; })) {
            hung = stop = true;  // a share nobody claims: stop the pool so it can be torn down
        }
    }
};

int old_pattern(uint64_t runs) {
    uint64_t r = 0u;
    {
        OldPool pool(kWorkers);
        for (; r < runs && !pool.hung; ++r) (void)one_run(pool, kThreads[(r + 1u) % 5u], r);  // 3 threads first
        if (!pool.hung) {
            std::printf("[FAIL] old wake pattern ran %llu runs without a hang\n", static_cast<unsigned long long>(runs));
            return 1;
        }
    }
    std::printf("PASS old wake pattern hangs at run %llu (a share stays unclaimed); the core pool rules this out\n",
                static_cast<unsigned long long>(r));
    return 0;
}

// Mean wall time of one job with empty shares (as test_dsv41_build_pool bench), after a warm up of a tenth.
int bench(uint64_t runs) {
    WorkerPool            pool(kWorkers);
    std::atomic<uint32_t> sink{0u};
    for (const uint32_t threads : {2u, 3u, 4u, 8u, 16u}) {
        auto task = [&](uint32_t, uint32_t b, uint32_t e) { sink.fetch_add(e - b, std::memory_order_relaxed); };
        for (uint64_t r = 0u; r < runs / 10u; ++r) pool.run(threads, kChunks, task);
        const auto t0 = Clock::now();
        for (uint64_t r = 0u; r < runs; ++r) pool.run(threads, kChunks, task);
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(runs);
        std::printf("BENCH threads %u: %.3f us a run\n", threads, us);
    }
    return sink.load() == 0u ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "old") == 0) {
        return old_pattern(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 10000u);
    }
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
        return bench(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 10000u);
    }
    const uint64_t runs = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 200000u;
    check_split();
    check_inline_and_turns();
    check_nested();
    for (uint32_t thrower = 0u; thrower < 4u; ++thrower) check_throw(thrower);
    check_late_workers();
    check_workers_never_wake();
    check_stress(runs);
    std::printf("test_core_worker_pool: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
