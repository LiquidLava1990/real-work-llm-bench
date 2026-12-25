// Core worker pool: one job at a time, split into shares that the calling thread and the workers claim.
//
// Why no job can hang on a lost wake-up: a share is claimed (one atomic step) by whoever gets there first, and the
// calling thread keeps claiming shares itself until none is left. A worker that wakes late, or never, only means the
// caller runs more shares; the caller then waits only for shares a worker already holds and is running. No share is
// ever addressed to a particular worker, so no notify can be "used up" by the wrong one (the BuildThreadPool hang of
// 12-22 23:17).
//
// Why a throwing share is safe: every share runs inside a catch, the first exception is kept, and run() always waits
// for every share of the job before it returns or rethrows that exception. No worker can touch the task after run()
// is gone, and the pool takes the next job as usual.
//
// Same split as BuildThreadPool::run: `threads` shares (at most workers + 1), share s covers chunks
// [chunks * s / shares, chunks * (s + 1) / shares). The share index is passed to the task as its thread slot, so per
// thread scratch indexed by it stays exclusive (each share is claimed once).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace banz::core {

class Watchdog;

class WorkerPool {
public:
    // Test seam: `before_wait(worker)` runs in each worker before it looks for the next job (plants a late worker).
    struct Hooks {
        std::function<void(uint32_t)> before_wait;
    };

    explicit WorkerPool(uint32_t workers, Hooks hooks = {});
    ~WorkerPool();
    WorkerPool(const WorkerPool&)            = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    uint32_t workers() const noexcept { return static_cast<uint32_t>(threads_.size()); }

    // Optional: every wait of run() for shares in flight opens a watchdog wait named "worker_pool.run" with this
    // deadline in milliseconds (nullptr: no watchdog). Set before the first run().
    void set_watchdog(Watchdog* watchdog, uint32_t deadline_ms) noexcept;

    // Runs task(share, begin, end) over `chunks` chunks in `threads` shares; returns after every share ran. Rethrows
    // the first exception a share threw, after the whole job is done. Calls from several threads run one at a time.
    // A call from inside this pool's job (a share, on a worker or the caller) runs as one share on that thread.
    // Not covered: two pools whose jobs start jobs in each other can deadlock (a share of A waits for B's job while a
    // share of B waits for A's); keep the calls between pools one way.
    template <typename Fn>
    void run(uint32_t threads, uint32_t chunks, Fn&& task) {
        using Task = std::remove_reference_t<Fn>;
        const ShareRef ref{static_cast<void*>(&task), [](void* ctx, uint32_t s, uint32_t b, uint32_t e) {
                               (*static_cast<Task*>(ctx))(s, b, e);
                           }};
        run_shares(threads, chunks, ref);
    }

private:
    struct ShareRef {
        void* ctx                                     = nullptr;
        void (*call)(void*, uint32_t, uint32_t, uint32_t) = nullptr;
    };
    // A job as one thread took it under the lock; claims check its generation, so they never mix two jobs.
    struct Job {
        ShareRef fn;
        uint32_t shares = 0u;
        uint32_t chunks = 0u;
        uint32_t gen    = 0u;
    };

    void run_shares(uint32_t threads, uint32_t chunks, ShareRef fn);
    void worker_loop(uint32_t worker);
    bool unclaimed() const noexcept;  // under mu_: the current job has a share left
    bool claim(const Job& job, uint32_t& share) noexcept;
    void run_share(const Job& job, uint32_t share) noexcept;
    void drain(const Job& job) noexcept;
    void wait_done(std::unique_lock<std::mutex>& lock);

    Hooks                    hooks_;
    std::mutex               run_mu_;  // one job at a time
    std::mutex               mu_;      // guards job_, gen_, stop_, error_, the watchdog and the waits
    std::condition_variable  work_cv_;
    std::condition_variable  done_cv_;
    Job                      job_;
    uint32_t                 gen_  = 0u;
    bool                     stop_ = false;
    std::exception_ptr       error_;
    std::atomic<uint64_t>    claims_{0u};  // generation << 32 | next unclaimed share
    std::atomic<uint32_t>    done_{0u};    // shares of the current job finished (or thrown)
    Watchdog*                watchdog_    = nullptr;
    uint32_t                 deadline_ms_ = 0u;
    std::vector<std::thread> threads_;
};

}  // namespace banz::core
