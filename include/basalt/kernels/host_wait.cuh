// include/basalt/kernels/host_wait.cuh - a kernel's wait for a word the host writes, with an end.
//
// A process killed in the middle of a window leaves its kernels waiting for a host that is gone.  Such a kernel never
// ends, so the driver cannot take the process's GPU memory back: the process stays, the card stays at 100%, and only a
// driver reset or a restart clears it.  So a wait gives up after kHostWaitNs, longer than the host's own limit on a window (20 s,
// after which it ends the engine): a window given up here is never read.  The first wait to give up marks the host
// as lost, and the window's other waits (one a layer) then pass at once.
#pragma once

#include <cstdint>

namespace basalt::kernels {
namespace {
constexpr unsigned long long kHostWaitNs = 40000000000ull;
__device__ unsigned g_host_lost = 0;

template <class Done>
__device__ __forceinline__ void host_wait(Done done, unsigned pause_ns) {
    if (done()) return;
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (unsigned spins = 1; !done(); ++spins) {
        __nanosleep(pause_ns);
        if ((spins & 4095u) != 0u) continue;
        if (*(volatile unsigned*) &g_host_lost != 0u) return;
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > kHostWaitNs) {
            *(volatile unsigned*) &g_host_lost = 1u;
            return;
        }
    }
}
}  // namespace
}  // namespace basalt::kernels
