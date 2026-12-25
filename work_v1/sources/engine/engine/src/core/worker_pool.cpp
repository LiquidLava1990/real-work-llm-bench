// Core worker pool (worker_pool.hpp): shares claimed by whoever comes first, the caller among them.
#include "banz/core/worker_pool.hpp"

#include "banz/core/watchdog.hpp"

#include <algorithm>
#include <chrono>

namespace banz::core {

namespace {

constexpr uint64_t tag(uint32_t gen, uint32_t next) noexcept { return (uint64_t(gen) << 32u) | next; }

// The pools this thread is inside (as a job's caller or running a share), innermost first, on the thread's stack.
struct InsideFrame {
    const WorkerPool*  pool;
    const InsideFrame* up;
};
thread_local const InsideFrame* t_inside = nullptr;

bool inside(const WorkerPool* pool) noexcept {
    for (const InsideFrame* f = t_inside; f != nullptr; f = f->up) {
        if (f->pool == pool) return true;
    }
    return false;
}

class Enter {
public:
    explicit Enter(const WorkerPool* pool) noexcept : frame_{pool, t_inside} { t_inside = &frame_; }
    ~Enter() { t_inside = frame_.up; }
    Enter(const Enter&)            = delete;
    Enter& operator=(const Enter&) = delete;

private:
    InsideFrame frame_;
};

}  // namespace

WorkerPool::WorkerPool(uint32_t workers, Hooks hooks) : hooks_(std::move(hooks)) {
    threads_.reserve(workers);
    for (uint32_t w = 0u; w < workers; ++w) threads_.emplace_back([this, w] { worker_loop(w); });
}

WorkerPool::~WorkerPool() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    work_cv_.notify_all();
    for (std::thread& t : threads_) t.join();
}

void WorkerPool::set_watchdog(Watchdog* watchdog, uint32_t deadline_ms) noexcept {
    const std::lock_guard<std::mutex> lock(mu_);
    watchdog_    = watchdog;
    deadline_ms_ = deadline_ms;
}

void WorkerPool::run_shares(uint32_t threads, uint32_t chunks, ShareRef fn) {
    // One thread, or a job started from inside this pool's job (a share or its caller): one share on this thread.
    // Waiting for run_mu_ there would wait on the job this thread is part of.
    if (threads <= 1u || inside(this)) {
        fn.call(fn.ctx, 0u, 0u, chunks);
        return;
    }
    const std::lock_guard<std::mutex> one_job(run_mu_);
    const Enter                       caller(this);
    Job job;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        job_ = Job{fn, std::min<uint32_t>(threads, workers() + 1u), chunks, ++gen_};
        job  = job_;
        error_ = nullptr;
        done_.store(0u, std::memory_order_relaxed);
        claims_.store(tag(job.gen, 0u), std::memory_order_release);
    }
    work_cv_.notify_all();
    drain(job);  // the caller claims shares until none is left: no share waits on a wake-up
    std::unique_lock<std::mutex> lock(mu_);
    wait_done(lock);
    std::exception_ptr error = std::move(error_);
    error_                   = nullptr;
    lock.unlock();
    if (error) std::rethrow_exception(error);
}

void WorkerPool::worker_loop(uint32_t worker) {
    uint32_t seen = 0u;
    for (;;) {
        if (hooks_.before_wait) hooks_.before_wait(worker);
        Job job;
        {
            std::unique_lock<std::mutex> lock(mu_);
            work_cv_.wait(lock, [&] { return stop_ || (gen_ != seen && unclaimed()); });
            if (stop_) return;
            seen = gen_;
            job  = job_;
        }
        drain(job);
    }
}

bool WorkerPool::unclaimed() const noexcept {
    const uint64_t c = claims_.load(std::memory_order_acquire);
    return uint32_t(c >> 32u) == job_.gen && uint32_t(c) < job_.shares;
}

// One share of `job`, or false once its shares are all taken or a newer job replaced it.
bool WorkerPool::claim(const Job& job, uint32_t& share) noexcept {
    uint64_t c = claims_.load(std::memory_order_acquire);
    for (;;) {
        if (uint32_t(c >> 32u) != job.gen || uint32_t(c) >= job.shares) return false;
        if (claims_.compare_exchange_weak(c, c + 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
            share = uint32_t(c);
            return true;
        }
    }
}

void WorkerPool::run_share(const Job& job, uint32_t share) noexcept {
    const uint32_t begin = static_cast<uint32_t>((uint64_t(job.chunks) * share) / job.shares);
    const uint32_t end   = static_cast<uint32_t>((uint64_t(job.chunks) * (share + 1u)) / job.shares);
    try {
        const Enter worker(this);
        job.fn.call(job.fn.ctx, share, begin, end);
    } catch (...) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!error_) error_ = std::current_exception();
    }
    if (done_.fetch_add(1u, std::memory_order_acq_rel) + 1u == job.shares) {
        const std::lock_guard<std::mutex> lock(mu_);  // the caller tests done_ under mu_: no missed notify
        done_cv_.notify_all();
    }
}

void WorkerPool::drain(const Job& job) noexcept {
    uint32_t share = 0u;
    while (claim(job, share)) run_share(job, share);
}

// Waits for the shares workers still hold; with a watchdog the wait is a named wait with the pool's deadline.
void WorkerPool::wait_done(std::unique_lock<std::mutex>& lock) {
    const uint32_t shares   = job_.shares;
    const auto     all_done = [this, shares] { return done_.load(std::memory_order_acquire) == shares; };
    if (all_done()) return;
    if (watchdog_ == nullptr) {
        done_cv_.wait(lock, all_done);
        return;
    }
    Watchdog* const                 watchdog = watchdog_;
    const std::chrono::milliseconds deadline(deadline_ms_);
    lock.unlock();
    WaitTicket ticket(watchdog, "worker_pool.run", deadline);
    lock.lock();
    done_cv_.wait(lock, all_done);
}

}  // namespace banz::core
