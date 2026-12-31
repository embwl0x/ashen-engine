#pragma once
// Lightweight Apple <dispatch/dispatch.h> compatibility header for Linux C++17.
// dispatch_apply_f shares a loop with as many threads as ashen_crew() allows. Library in mac/studio/threads.py
// calls that, because Ashen hands out all cores in one place. Without it every loop runs on the thread that asked.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#define DISPATCH_APPLY_AUTO nullptr

namespace ashen_dispatch {
struct Loop {
    size_t count;
    void *ctx;
    void (*fn)(void *, size_t);
    std::atomic<size_t> next{0};
    size_t inside = 0;                       // threads that help
    std::atomic<bool> stopped{false};
    std::exception_ptr wrong{};

    // An exception would end the process where a helper meets it. The first one ends the loop and waits for who asked.
    void run() {
        try {
            for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) fn(ctx, i);
        } catch (...) {
            if (!stopped.exchange(true)) wrong = std::current_exception();
            next = count;
        }
    }

    void done() { if (wrong) std::rethrow_exception(wrong); }
};

inline bool &in_loop() {
    thread_local bool flag = false;
    return flag;
}

class Pool {
public:
    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        start_.notify_all();
        for (auto &t : workers_) t.join();
    }

    void crew(int more) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            most_ += more;
        }
        if (more > 0) start_.notify_all();
    }

    void apply(size_t n, void *ctx, void (*fn)(void *, size_t)) {
        Loop loop{n, ctx, fn};
        if (n <= 1 || in_loop()) { loop.run(); return loop.done(); }
        std::unique_lock<std::mutex> lock(mutex_);
        const size_t want = std::min(size_t(std::max(most_, 0)), n - 1);
        // The system may refuse a thread. The others do its share.
        try {
            while (workers_.size() < want) workers_.emplace_back([this] { serve(); });
        } catch (const std::exception &) {}
        loops_.push_back(&loop);
        lock.unlock();
        if (want) start_.notify_all();
        in_loop() = true;
        loop.run();
        in_loop() = false;
        lock.lock();
        loops_.erase(std::find(loops_.begin(), loops_.end(), &loop));
        done_.wait(lock, [&] { return loop.inside == 0; });
        loop.done();
    }

private:
    // Several calls can go on at once. Whoever is free helps where the fewest do.
    Loop *open() {
        Loop *best = nullptr;
        for (Loop *l : loops_) if (l->next < l->count && (!best || l->inside < best->inside)) best = l;
        return best;
    }

    void serve() {
        in_loop() = true;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            Loop *loop = nullptr;
            start_.wait(lock, [&] { return stop_ || (busy_ < most_ && (loop = open())); });
            if (stop_) return;
            ++busy_;
            ++loop->inside;
            lock.unlock();
            loop->run();
            lock.lock();
            --busy_;
            if (--loop->inside == 0) done_.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::vector<std::thread> workers_;
    std::vector<Loop *> loops_;
    int most_ = 0, busy_ = 0;
    bool stop_ = false;
};

inline Pool &pool() {
    static Pool instance;
    return instance;
}

// Python cannot catch what C++ throws. A function it calls catches that itself, where all that can go wrong is that memory
// runs out, and leaves word here for the thread that called.
inline bool &failed() {
    thread_local bool flag = false;
    return flag;
}
} // namespace ashen_dispatch

// So many more threads may help from now on, or fewer.
extern "C" __attribute__((used, visibility("default"))) inline void ashen_crew(int more) {
    ashen_dispatch::pool().crew(more);
}

// Whether the last call on this thread ran out of memory. Library asks after each one and raises MemoryError.
extern "C" __attribute__((used, visibility("default"))) inline int ashen_failed() {
    return std::exchange(ashen_dispatch::failed(), false);
}

inline void dispatch_apply_f(size_t n, void *, void *ctx, void (*fn)(void *, size_t)) {
    ashen_dispatch::pool().apply(n, ctx, fn);
}
