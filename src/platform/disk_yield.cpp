// src/platform/disk_yield.cpp - see disk_yield.hpp.
#include "basalt/platform/disk_yield.hpp"

#include <atomic>

#ifdef _WIN32
#include <windows.h>
#include <io.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

namespace basalt::platform {
namespace {

constexpr int kEveryMs = 50;         // between two looks
constexpr int kHoldMs = 400;         // the reads stay back this long after the last one of another program
constexpr DWORD kTouchedMs = 10000;  // the PC is in use this long after the mouse or keyboard was touched
constexpr uint32_t kOthersReads = 16, kFaults = 4;   // reads of other programs, or pages fetched from disk, in one look: a program is waiting

struct Counts {
    uint32_t others = 0, faults = 0;
};

// The reads the other programs have asked for, and the reads page faults caused, since the PC started.
bool look(Counts& out) {
    using Query = LONG(WINAPI*)(int, void*, ULONG, ULONG*);
    static const Query query = reinterpret_cast<Query>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation")));
    alignas(8) uint8_t b[1024];
    ULONG n = 0;
    IO_COUNTERS own{};
    if (query == nullptr || query(2 /* SystemPerformanceInformation */, b, sizeof b, &n) != 0 || n < 88 ||
        !GetProcessIoCounters(GetCurrentProcess(), &own))
        return false;
    uint32_t reads = 0;
    std::memcpy(&reads, b + 32, 4);          // IoReadOperationCount
    std::memcpy(&out.faults, b + 84, 4);     // PageReadIoCount
    out.others = reads - (uint32_t) own.ReadOperationCount;
    return true;
}

bool touched() {
    LASTINPUTINFO in{sizeof in, 0};
    return GetLastInputInfo(&in) && GetTickCount() - in.dwTime < kTouchedMs;
}

}  // namespace

struct DiskYield::Impl {
    std::vector<HANDLE> files;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false, always = false;
    std::atomic<int> back_ms{0};
    std::thread watch;

    void priority(bool low) {
        FILE_IO_PRIORITY_HINT_INFO p{};
        p.PriorityHint = low ? IoPriorityHintLow : IoPriorityHintNormal;
        for (const HANDLE h : files) (void) SetFileInformationByHandle(h, FileIoPriorityHintInfo, &p, sizeof p);
    }

    void run() {
        using Clock = std::chrono::steady_clock;
        Counts last;
        if (!look(last)) return;
        bool low = false;
        auto at = Clock::now(), waited = at - std::chrono::seconds(10);
        std::unique_lock<std::mutex> lk(mu);
        while (!cv.wait_for(lk, std::chrono::milliseconds(kEveryMs), [&] { return stop; })) {
            Counts c;
            if (!look(c)) break;
            const auto now = Clock::now();
            const auto more = [](uint32_t a, uint32_t b) { return (int32_t) (a - b); };   // (the counters wrap)
            if (more(c.others, last.others) >= (int32_t) kOthersReads || more(c.faults, last.faults) >= (int32_t) kFaults) waited = now;
            if (low) back_ms += (int) std::chrono::duration_cast<std::chrono::milliseconds>(now - at).count();
            last = c;
            at = now;
            const bool want = now - waited < std::chrono::milliseconds(kHoldMs) && (always || touched());
            if (want != low) priority(low = want);
        }
        if (low) priority(false);
    }
};

DiskYield::DiskYield(const std::vector<int>& fds, bool always) : impl_(new Impl) {
    impl_->always = always;
    for (const int fd : fds) {
        if (fd < 0) continue;
        const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        if (h != INVALID_HANDLE_VALUE) impl_->files.push_back(h);
    }
    if (!impl_->files.empty()) impl_->watch = std::thread([this] { impl_->run(); });
}

DiskYield::~DiskYield() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop = true;
    }
    impl_->cv.notify_all();
    if (impl_->watch.joinable()) impl_->watch.join();
}

int DiskYield::stepped_back_ms() const { return impl_->back_ms.load(); }

}  // namespace basalt::platform

#else

namespace basalt::platform {
struct DiskYield::Impl {};
DiskYield::DiskYield(const std::vector<int>&, bool) {}
DiskYield::~DiskYield() = default;
int DiskYield::stepped_back_ms() const { return 0; }
}  // namespace basalt::platform

#endif
