// include/basalt/core/pinned_relay.hpp - a few pinned slots that ordinary RAM reaches the card through.
//
// A copy to the card from RAM the driver has not pinned makes the calling thread wait for the driver's own copying. The relay
// takes that work off the caller: fill() hands a thread of its own the copy into a pinned slot, and once ready() the slot's bytes
// go over the bus like any pinned ones. One thread takes, fills and gives slots back; the bytes a fill reads stay valid until
// its slot is given back.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::core {

class PinnedRelay {
public:
    PinnedRelay() = default;
    PinnedRelay(const PinnedRelay&) = delete;
    PinnedRelay& operator=(const PinnedRelay&) = delete;
    ~PinnedRelay() { close(); }

    /// `n` slots of `bytes` each; false (and no relay) when they cannot be pinned.
    bool open(int n, uint64_t bytes) {
        close();
        if (n <= 0 || bytes == 0) return false;
        stride_ = (bytes + 4095) & ~uint64_t{4095};
        void* p = nullptr;
        if (cudaMallocHost(&p, (size_t) n * stride_) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        base_ = static_cast<uint8_t*>(p);
        ready_ = std::make_unique<std::atomic<bool>[]>((size_t) n);
        for (int i = n - 1; i >= 0; --i) free_.push_back(i);
        stop_ = false;
        thread_ = std::thread([this] { run(); });
        return true;
    }
    void close() {
        if (thread_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_.notify_one();
            thread_.join();
        }
        jobs_.clear();
        free_.clear();
        if (base_) cudaFreeHost(base_);
        base_ = nullptr;
    }

    bool on() const { return base_ != nullptr; }
    uint64_t bytes(int n) const { return stride_ * (uint64_t) n; }
    uint8_t* at(int slot) const { return base_ + (size_t) slot * stride_; }
    /// A free slot, or -1.
    int take() {
        if (free_.empty()) return -1;
        const int i = free_.back();
        free_.pop_back();
        return i;
    }
    void give(int slot) { free_.push_back(slot); }
    void fill(int slot, const uint8_t* src, uint64_t bytes) {
        ready_[(size_t) slot].store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_.push_back({slot, src, bytes});
        }
        cv_.notify_one();
    }
    bool ready(int slot) const { return ready_[(size_t) slot].load(std::memory_order_acquire); }
    void wait(int slot) const { ready_[(size_t) slot].wait(false, std::memory_order_acquire); }

private:
    struct Job {
        int slot;
        const uint8_t* src;
        uint64_t bytes;
    };
    void run() {
        std::vector<Job> mine;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !jobs_.empty(); });
                if (jobs_.empty()) return;   // stopped, and every fill done
                mine.swap(jobs_);
            }
            for (const Job& j : mine) {
                std::memcpy(at(j.slot), j.src, (size_t) j.bytes);
                ready_[(size_t) j.slot].store(true, std::memory_order_release);
                ready_[(size_t) j.slot].notify_all();
            }
            mine.clear();
        }
    }

    uint8_t* base_ = nullptr;
    uint64_t stride_ = 0;
    std::unique_ptr<std::atomic<bool>[]> ready_;   // [slot] its fill is done
    std::vector<int> free_;                        // the caller's alone
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Job> jobs_;
    bool stop_ = false;
};

}  // namespace basalt::core
