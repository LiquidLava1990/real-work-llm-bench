// Core watchdog (watchdog.hpp): named waits with deadlines, a monitor thread, stall reports and stack dumps.
#include "banz/core/watchdog.hpp"

#include <csignal>
#include <cstdio>
#include <cstring>

#if defined(__linux__)
#include <execinfo.h>
#include <unistd.h>
#endif

namespace banz::core {

namespace {

#if defined(__linux__)
// The stuck thread prints its own stack (backtrace_symbols_fd writes straight to the fd, no malloc).
void stack_signal(int) {
    void*     frames[64];
    const int n = ::backtrace(frames, 64);
    static constexpr char kHead[] = "[WATCHDOG] stack of the stalled thread:\n";
    (void)!::write(STDERR_FILENO, kHead, sizeof(kHead) - 1u);
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
}

// SIGRTMIN + 7 for the dump, installed once, only where nothing else holds it.
int stack_signal_number() {
    static const int sig = [] {
        const int        s = SIGRTMIN + 7;
        struct sigaction old {};
        if (::sigaction(s, nullptr, &old) != 0 || old.sa_handler != SIG_DFL) return 0;
        void* warm[1];
        (void)::backtrace(warm, 1);  // loads libgcc before any signal needs it
        struct sigaction sa {};
        sa.sa_handler = stack_signal;
        sigemptyset(&sa.sa_mask);
        return ::sigaction(s, &sa, nullptr) == 0 ? s : 0;
    }();
    return sig;
}
#endif

}  // namespace

Watchdog::Watchdog(WatchdogConfig config) : config_(config) {}

Watchdog::~Watchdog() { stop(); }

void Watchdog::start() {
    const std::lock_guard<std::mutex> lock(run_mu_);
    if (running_) return;
    running_ = true;
    monitor_ = std::thread([this] { monitor(); });
}

void Watchdog::stop() {
    {
        const std::lock_guard<std::mutex> lock(run_mu_);
        if (!running_) return;
        running_ = false;
    }
    run_cv_.notify_all();
    monitor_.join();
}

uint64_t Watchdog::open(std::string what, std::chrono::milliseconds deadline) {
    const std::lock_guard<std::mutex> lock(mu_);
    const uint64_t ticket = next_ticket_++;
    waits_.emplace(ticket, Wait{std::move(what), deadline, Clock::now(), 0u, false, ::pthread_self()});
    return ticket;
}

void Watchdog::progress(uint64_t ticket) {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto it = waits_.find(ticket);
    if (it == waits_.end()) return;
    it->second.since = Clock::now();
    it->second.progress += 1u;
    clear_stall(it->second);
}

void Watchdog::close(uint64_t ticket) {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto it = waits_.find(ticket);
    if (it == waits_.end()) return;
    clear_stall(it->second);
    waits_.erase(it);
}

std::vector<StallReport> Watchdog::stalled() const {
    const std::lock_guard<std::mutex> lock(mu_);
    const Clock::time_point  now = Clock::now();
    std::vector<StallReport> out;
    for (const auto& [ticket, w] : waits_) {
        if (!w.stalled) continue;
        const auto age = std::chrono::duration_cast<std::chrono::milliseconds>(now - w.since);
        out.push_back(StallReport{ticket, w.what, age, w.deadline, w.progress});
    }
    return out;
}

size_t Watchdog::open_waits() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return waits_.size();
}

void Watchdog::on_stall(StallFn fn) {
    const std::lock_guard<std::mutex> lock(mu_);
    on_stall_ = std::move(fn);
}

size_t Watchdog::scan(Clock::time_point now) {
    std::vector<StallReport> fresh;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (auto& [ticket, w] : waits_) {
            if (w.stalled || now - w.since <= w.deadline) continue;
            w.stalled = true;
            open_stalls_.fetch_add(1u, std::memory_order_acq_rel);
            stalls_total_.fetch_add(1u, std::memory_order_acq_rel);
            const auto age = std::chrono::duration_cast<std::chrono::milliseconds>(now - w.since);
            fresh.push_back(StallReport{ticket, w.what, age, w.deadline, w.progress});
        }
    }
    report(fresh);
    return fresh.size();
}

void Watchdog::clear_stall(Wait& w) {
    if (!w.stalled) return;
    w.stalled = false;
    open_stalls_.fetch_sub(1u, std::memory_order_acq_rel);
}

void Watchdog::monitor() {
    std::unique_lock<std::mutex> lock(run_mu_);
    while (running_) {
        lock.unlock();
        (void)scan(Clock::now());
        lock.lock();
        run_cv_.wait_for(lock, config_.poll, [this] { return !running_; });
    }
}

// Outside the lock: the callback may read stalled(); each stall goes to stderr, its stack too when asked.
void Watchdog::report(const std::vector<StallReport>& fresh) {
    StallFn fn;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        fn = on_stall_;
    }
    for (const StallReport& r : fresh) {
        std::fprintf(stderr, "[WATCHDOG] stall: %s made no progress for %lld ms (deadline %lld ms, %llu progress)\n",
                     r.what.c_str(), static_cast<long long>(r.age.count()), static_cast<long long>(r.deadline.count()),
                     static_cast<unsigned long long>(r.progress));
        if (config_.dump_stacks) dump_stack(r.ticket);
        if (fn) fn(r);
    }
}

// Under the lock and only while the wait is open: its thread cannot leave the wait (close takes the lock), so the
// signal never reaches a thread that is gone.
void Watchdog::dump_stack(uint64_t ticket) {
#if defined(__linux__)
    const int sig = stack_signal_number();
    if (sig == 0) return;
    const std::lock_guard<std::mutex> lock(mu_);
    const auto it = waits_.find(ticket);
    if (it != waits_.end() && it->second.stalled) (void)::pthread_kill(it->second.thread, sig);
#else
    (void)ticket;
#endif
}

}  // namespace banz::core
