// include/basalt/platform/disk_yield.hpp - a big read that steps back while someone uses the PC.
//
// A model's load keeps the drive's queue full for half a minute, and a small read of another program then takes ten times as long
// (0.25 to 2.8 ms on an NVMe drive): a program one switches to or starts, some thousands of them, stands still for seconds. Reads at
// Windows' low I/O priority let every other read pass first, but are half as fast even alone, so the load takes that priority only
// while others wait for the disk and the mouse or keyboard was touched in the last seconds.
#pragma once

#include <memory>
#include <vector>

namespace basalt::platform {

class DiskYield {
public:
    /// Watches from here to the destructor, which puts the normal priority back. `fds`: the descriptors the load reads through
    /// (-1 is skipped); they stay open while this lives. `always`: also while nobody touches the PC (a test). Elsewhere than on
    /// Windows it does nothing.
    explicit DiskYield(const std::vector<int>& fds, bool always = false);
    ~DiskYield();
    DiskYield(const DiskYield&) = delete;
    DiskYield& operator=(const DiskYield&) = delete;
    /// The milliseconds the reads stepped back so far.
    int stepped_back_ms() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::platform
