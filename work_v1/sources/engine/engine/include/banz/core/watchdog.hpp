// Core watchdog: every wait of the engine opens a named wait with a deadline. A wait that passes its deadline with no
// progress is a stall: ready() turns false while any stall is open (so /ready can no longer say ok while the engine
// hangs, as on 12-22), a stall report goes to the stall callback, and with stack dumps on the stuck thread prints its
// stack to stderr. The stall clears when the wait makes progress or closes.
//
// Waits come from any thread; a monitor thread (start) scans them every poll period. scan() is the same scan,
// callable directly (tests, or an engine without the monitor thread).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <pthread.h>

namespace banz::core {

struct StallReport {
    uint64_t                  ticket = 0u;
    std::string               what;          // the wait's name, e.g. "worker_pool.run" or "crew.step"
    std::chrono::milliseconds age{0};        // since the wait opened or last made progress
    std::chrono::milliseconds deadline{0};
    uint64_t                  progress = 0u; // progress() calls the wait saw before it stalled
};

struct WatchdogConfig {
    std::chrono::milliseconds poll{100};
    bool                      dump_stacks = false;  // signal the stuck thread to print its stack (Linux)
};

class Watchdog {
public:
    using Clock    = std::chrono::steady_clock;
    using StallFn  = std::function<void(const StallReport&)>;

    explicit Watchdog(WatchdogConfig config = {});
    ~Watchdog();
    Watchdog(const Watchdog&)            = delete;
    Watchdog& operator=(const Watchdog&) = delete;

    void start();  // the monitor thread; idempotent
    void stop();   // joins it; idempotent

    uint64_t open(std::string what, std::chrono::milliseconds deadline);
    void     progress(uint64_t ticket);
    void     close(uint64_t ticket);

    bool     ready() const noexcept { return open_stalls_.load(std::memory_order_acquire) == 0u; }
    uint64_t stalls_total() const noexcept { return stalls_total_.load(std::memory_order_acquire); }
    std::vector<StallReport> stalled() const;
    size_t   open_waits() const;

    void   on_stall(StallFn fn);
    size_t scan(Clock::time_point now);  // marks overdue waits stalled; returns how many are newly stalled

private:
    struct Wait {
        std::string               what;
        std::chrono::milliseconds deadline{0};
        Clock::time_point         since;
        uint64_t                  progress = 0u;
        bool                      stalled  = false;
        pthread_t                 thread{};
    };

    void clear_stall(Wait& w);
    void monitor();
    void report(const std::vector<StallReport>& fresh);
    void dump_stack(uint64_t ticket);

    WatchdogConfig             config_;
    mutable std::mutex         mu_;
    std::map<uint64_t, Wait>   waits_;
    uint64_t                   next_ticket_ = 1u;
    StallFn                    on_stall_;
    std::atomic<uint32_t>      open_stalls_{0u};
    std::atomic<uint64_t>      stalls_total_{0u};
    std::mutex                 run_mu_;
    std::condition_variable    run_cv_;
    bool                       running_ = false;
    std::thread                monitor_;
};

// One wait for the length of a scope; a null watchdog makes it a no-op.
class WaitTicket {
public:
    WaitTicket(Watchdog* watchdog, std::string what, std::chrono::milliseconds deadline)
        : watchdog_(watchdog), ticket_(watchdog != nullptr ? watchdog->open(std::move(what), deadline) : 0u) {}
    ~WaitTicket() {
        if (watchdog_ != nullptr) watchdog_->close(ticket_);
    }
    WaitTicket(const WaitTicket&)            = delete;
    WaitTicket& operator=(const WaitTicket&) = delete;
    void progress() {
        if (watchdog_ != nullptr) watchdog_->progress(ticket_);
    }

private:
    Watchdog* watchdog_;
    uint64_t  ticket_;
};

}  // namespace banz::core
