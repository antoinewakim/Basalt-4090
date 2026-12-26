// src/models/mistral5/kernels/sdsa_select.cuh - the top_k keys of a decode window's few rows out of hundreds of thousands, in three
// short launches: a threshold from a sample of the row's scores that a little more than top_k of them pass, the positions of those that
// do, and the exact selection among them. The selection is sdsa_topk.cuh's, key for key: when at least top_k scores reach the
// threshold, the top_k best are among them. When fewer do, or too many for the lists, the last launch selects from the whole row.
#pragma once

#include "sdsa_topk.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kSelSamples = 8192;        // a multiple of kTopThreads; of a million keys some 17 of the 2,048 best are among them, and 37 are asked for
constexpr int kSelList = 4096;           // positions a chunk lists at most
constexpr int kSelCand = 8192;           // candidates a row's last selection takes (top_select_f32_reg8k_stage)
constexpr int64_t kSelMinKeys = 65536;   // below it a row's chunks merge in one launch
constexpr int kSelRows = 8;

__global__ void __launch_bounds__(kTopThreads) idx_sel_threshold_kernel(const float* __restrict__ scores, int64_t ld,
                                                                        const int32_t* __restrict__ pos, int top_k,
                                                                        uint32_t* __restrict__ thr) {
    basalt::kernels::pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* const s = scores + (size_t) r * ld;
    constexpr int kEach = kSelSamples / kTopThreads;
    uint32_t k[kEach];
#pragma unroll
    for (int a = 0; a < kEach; ++a) k[a] = order_key(s[(int64_t) (a * kTopThreads + tid) * n / kSelSamples]);
    // the sample's share of top_k, and four standard deviations more
    const float m = (float) top_k * (float) kSelSamples / (float) n;
    uint32_t want = (uint32_t) ceilf(m + 4.0f * sqrtf(m) + 4.0f), pre = 0u;
    __shared__ TopRadixShared sm;
    for (int pass = 0; pass < 2; ++pass) {   // the key's top 11 bits, then the next 11 within the bin
        sm.hist[tid] = 0u, sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
#pragma unroll
        for (int a = 0; a < kEach; ++a) {
            const bool in = pass == 0 || (k[a] >> 21) == (pre >> 21);
            hist_add_warp(sm.hist, in, in ? (pass == 0 ? k[a] >> 21 : (k[a] >> 10) & 0x7FFu) : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << (pass == 0 ? 21 : 10);
        want = sm.need;
        __syncthreads();
    }
    if (tid == 0) thr[r] = pre;
}

// The positions of chunk blockIdx.x of row blockIdx.y whose scores reach the row's threshold, ascending; `count` past kSelList: too many.
__global__ void __launch_bounds__(kTopThreads) idx_sel_gather_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k, int chunk, int chunks,
                                                                     const uint32_t* __restrict__ thr, uint32_t* __restrict__ list,
                                                                     int* __restrict__ count) {
    basalt::kernels::pdl_wait();
    const int c = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * chunk;
    if (n <= top_k || c0 >= n) return;
    const int64_t m = min((int64_t) chunk, n - c0);
    const float* const s = scores + (size_t) r * ld + c0;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const uint32_t th = thr[r];
    uint32_t* const out = list + ((size_t) r * chunks + c) * kSelList;
    __shared__ int32_t wsum[32];
    int base = 0;
    for (int64_t b = 0; b < m; b += 4 * kTopThreads) {
        const int64_t i = b + 4 * tid;
        uint32_t keep = 0u;
        if (aligned16 && i + 4 <= m) {
            const float4 v = *reinterpret_cast<const float4*>(s + i);
            keep = (uint32_t) (order_key(v.x) >= th) | (uint32_t) (order_key(v.y) >= th) << 1 | (uint32_t) (order_key(v.z) >= th) << 2 |
                   (uint32_t) (order_key(v.w) >= th) << 3;
        } else {
            for (int q = 0; q < 4; ++q)
                if (i + q < m && order_key(s[i + q]) >= th) keep |= 1u << q;
        }
        int total = 0;
        int at = base + block_excl_scan(wsum, __popc(keep), total);
        for (; keep; keep &= keep - 1u, ++at)
            if (at < kSelList) out[at] = (uint32_t) (c0 + i) + (uint32_t) (__ffs(keep) - 1);
        base += total;
        __syncthreads();
    }
    if (tid == 0) count[(size_t) r * chunks + c] = base;
}

__global__ void __launch_bounds__(kTopThreads) idx_sel_final_kernel(const float* __restrict__ scores, int64_t ld,
                                                                    const int32_t* __restrict__ pos, int top_k, int chunk, int chunks,
                                                                    const uint32_t* __restrict__ list, const int* __restrict__ count,
                                                                    float* __restrict__ cand, int32_t* __restrict__ sel) {
    basalt::kernels::pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* const s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    __shared__ int first[kTopMaxChunks + 1];   // the chunks' first candidates, then their number; -1 there: a list ran over
    const int used = (int) ((n + chunk - 1) / chunk);
    if (tid < used) first[tid + 1] = count[(size_t) r * chunks + tid];
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        bool over = false;
        for (int c = 0; c < used; ++c) {
            const int k = first[c + 1];
            first[c] = sum;
            sum += k;
            over |= k > kSelList;
        }
        first[used] = over ? -1 : sum;
    }
    __syncthreads();
    const int total = first[used];
    if (total < top_k || total > kSelCand) {
        top_select_f32_stage(sm, s, n, (uint32_t) top_k, [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
        return;
    }
    float* const cs = cand + (size_t) r * 2 * kSelCand;
    int32_t* const ci = reinterpret_cast<int32_t*>(cs + kSelCand);
    int c = 0;
    for (int i = tid; i < total; i += kTopThreads) {
        while (first[c + 1] <= i) ++c;
        const uint32_t at = list[((size_t) r * chunks + c) * kSelList + (i - first[c])];
        ci[i] = (int32_t) at;
        cs[i] = s[at];
    }
    __syncthreads();
    top_select_f32_reg8k_stage(sm, cs, total, (uint32_t) top_k, [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = ci[i]; });
}

// The scratch of the three launches: the lists, their counts, the thresholds, the last selection's candidates.
struct SelScratch {
    uint32_t* list;
    int* count;
    uint32_t* thr;
    float* cand;
    size_t bytes;
};
inline SelScratch sel_scratch(void* p, int rows, int chunks) {
    const size_t lists = (size_t) rows * chunks * kSelList * 4, counts = (size_t) rows * chunks * 4, thrs = (size_t) rows * 4;
    auto* const b = static_cast<uint8_t*>(p);
    const size_t cand = (lists + counts + thrs + 255) & ~(size_t) 255;
    return {reinterpret_cast<uint32_t*>(b), reinterpret_cast<int*>(b + lists), reinterpret_cast<uint32_t*>(b + lists + counts),
            reinterpret_cast<float*>(b + cand), cand + (size_t) rows * 2 * kSelCand * 4};
}

}  // namespace
}  // namespace basalt::models::mistral5
