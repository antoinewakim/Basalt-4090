// src/models/qwen4exp/kernels/qsa_select_sampled.cuh - the top-k of a long context on one block a query, for cards without
// thread-block clusters. block_topk_wide_kernel reads a query's scores six times. Here a threshold from a sample, which a little
// more than the wanted blocks reach, leaves some thousand candidates after one read, and the exact selection runs among them in
// shared memory.
//
// IDENTICAL IDS: when the candidates (every block whose key reaches the threshold) hold at least `width` cells, the selection's
// own threshold is at or above the sample's, so every block it takes is a candidate. Ties go to the lowest index and the
// cells come out ascending, as in block_topk_kernel. Too few cells or too many candidates: block_topk_wide_stage selects.
#pragma once

#include "qsa_select_common.cuh"
#include "qsa_select_topk.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {
constexpr int SMP_N = 2048;      // the sample: two blocks a thread
constexpr int SMP_CAP = 4096;    // candidates, and the blocks up to which no sample is taken
constexpr int SMP_BINS = 2048;
constexpr int64_t SMP_MAX_BLOCKS = 262144 + 64;   // a million cells
static_assert(2 * SMP_CAP >= TK_T / 32 * 256, "block_topk_wide_stage's histograms lie where the candidates were");

__host__ __device__ constexpr int64_t smp_words(int64_t max_blocks) { return max_blocks / 32 + 1; }
// the candidates' keys and blocks, the histogram, a bit a block, the cells before each word of bits
__host__ __device__ constexpr int64_t smp_shared_bytes(int64_t max_blocks) {
    return 4 * (2 * (int64_t) SMP_CAP + SMP_BINS + smp_words(max_blocks)) + 2 * ((smp_words(max_blocks) + 1) & ~(int64_t) 1);
}

// w for the digit d of every lane (d < 0: none), one atomic for each digit a warp holds. All 32 lanes call it.
__device__ __forceinline__ void smp_add(int* hist, int d, int w) {
    const unsigned grp = __match_any_sync(0xffffffffu, d);
    if (d >= 0 && (int) (threadIdx.x & 31) == __ffs(grp) - 1) atomicAdd(&hist[d], w * __popc(grp));
}

// The largest digit that reaches `need` together with the digits above it, and what those hold; digit stays -1 when none does.
__device__ __forceinline__ void smp_digit(const int* hist, int need, int* s_warp, int& s_digit, int& s_above) {
    const int hi = SMP_BINS - 1 - 2 * (int) threadIdx.x, a = hist[hi], b = hist[hi - 1];
    if (threadIdx.x == 0) s_digit = -1;
    int total;
    const int before = block_excl_scan(a + b, s_warp, total);   // ends synchronized
    if (before < need && before + a + b >= need) {
        const bool first = before + a >= need;
        s_digit = first ? hi : hi - 1;
        s_above = first ? before : before + a;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(TK_T) block_topk_sampled_kernel(const float* __restrict__ scores,
                                                                  const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                  int64_t cap, int32_t* __restrict__ ids) {
    extern __shared__ __align__(16) uint32_t smp_sm[];
    uint32_t* const c_key = smp_sm;                                         // [SMP_CAP]
    int32_t* const c_blk = reinterpret_cast<int32_t*>(smp_sm + SMP_CAP);    // [SMP_CAP]
    int* const hist = reinterpret_cast<int*>(smp_sm + 2 * SMP_CAP);         // [SMP_BINS]
    uint32_t* const bits = smp_sm + 2 * SMP_CAP + SMP_BINS;                 // [smp_words(max_blocks)]
    uint16_t* const first = reinterpret_cast<uint16_t*>(bits + smp_words(max_blocks));
    __shared__ int s_warp[33], s_gt[TK_T / 32], s_eq[TK_T / 32];
    __shared__ int s_digit, s_above, s_n, s_tail, s_ties, s_cut_blk, s_cut_take;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* const out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* const sc = scores + qi * max_blocks;
    const int w_tail = (int) (n_kv - n_bid * R);
    auto zero_hist = [&] {
        hist[2 * t] = 0;
        hist[2 * t + 1] = 0;
        __syncthreads();
    };
    if (t == 0) { s_n = 0; s_tail = 0; s_ties = 0; s_cut_blk = -1; s_cut_take = 0; }

    // 1. the threshold: the sample's share of the wanted blocks, and four standard deviations more
    uint32_t low = 0u;
    if (n_bid > SMP_CAP - 1) {
        const uint32_t k0 = order_key(sc[(int64_t) t * n_bid / SMP_N]), k1 = order_key(sc[(int64_t) (t + TK_T) * n_bid / SMP_N]);
        const float m = (float) ((width + R - 1) / R) * (float) SMP_N / (float) n_bid;
        int need = (int) ceilf(m + 4.0f * sqrtf(m) + 4.0f);
        if (need > SMP_N) need = SMP_N;
        zero_hist();
        smp_add(hist, (int) (k0 >> 21), 1);
        smp_add(hist, (int) (k1 >> 21), 1);
        __syncthreads();
        smp_digit(hist, need, s_warp, s_digit, s_above);
        const uint32_t d0 = (uint32_t) s_digit;
        need -= s_above;
        __syncthreads();
        zero_hist();
        smp_add(hist, (k0 >> 21) == d0 ? (int) ((k0 >> 10) & 2047u) : -1, 1);
        smp_add(hist, (k1 >> 21) == d0 ? (int) ((k1 >> 10) & 2047u) : -1, 1);
        __syncthreads();
        smp_digit(hist, need, s_warp, s_digit, s_above);
        low = d0 << 21 | (uint32_t) s_digit << 10;
    }
    __syncthreads();

    // 2. one read of the scores, 16 aligned bytes a thread: the candidates, in any order
    const int off = (int) ((reinterpret_cast<uintptr_t>(sc) >> 2) & 3u);
    for (int64_t c0 = -off; c0 < n_bid; c0 += 4 * TK_T) {
        const int64_t b = c0 + 4 * t;
        uint32_t k[4] = {0u, 0u, 0u, 0u};
        unsigned keep = 0u;
        if (b < n_bid) {
            const float4 v = *reinterpret_cast<const float4*>(sc + b);
            k[0] = order_key(v.x), k[1] = order_key(v.y), k[2] = order_key(v.z), k[3] = order_key(v.w);
#pragma unroll
            for (int j = 0; j < 4; ++j) keep |= (unsigned) (b + j >= 0 && b + j < n_bid && k[j] >= low) << j;
        }
        unsigned m[4];
        int n = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) { m[j] = __ballot_sync(0xffffffffu, (keep >> j) & 1u); n += __popc(m[j]); }
        if (n == 0) continue;
        int at = lane == 0 ? atomicAdd(&s_n, n) : 0;
        at = __shfl_sync(0xffffffffu, at, 0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = at + __popc(m[j] & ((1u << lane) - 1u));
            if (((keep >> j) & 1u) && pos < SMP_CAP) { c_key[pos] = k[j]; c_blk[pos] = (int32_t) (b + j); }
            at += __popc(m[j]);
        }
    }
    __syncthreads();
    if (t == 0 && w_tail > 0) {
        const uint32_t k = order_key(sc[n_bid]);
        if (k >= low) {
            if (s_n < SMP_CAP) { c_key[s_n] = k; c_blk[s_n] = (int32_t) n_bid; }
            ++s_n;
            s_tail = 1;
        }
    }
    __syncthreads();
    const int n = s_n;
    bool whole = n > SMP_CAP || (int64_t) (n - s_tail) * R + s_tail * w_tail < width;

    // 3. the selection's threshold among the candidates
    uint32_t thr = 0u;
    int left = (int) width;
    if (!whole) {
#pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
            const uint32_t digits = pass == 2 ? 1023u : 2047u, above = pass == 0 ? 0u : pass == 1 ? 0xffe00000u : 0xfffffc00u;
            zero_hist();
#pragma unroll
            for (int i = t; i < SMP_CAP; i += TK_T) {
                const bool in = i < n && ((c_key[i] ^ thr) & above) == 0u;
                const int d = in ? (int) ((c_key[i] >> shift) & digits) : -1;
                const bool tail = in && c_blk[i] == n_bid;
                smp_add(hist, tail ? -1 : d, R);
                if (tail) atomicAdd(&hist[d], w_tail);
            }
            __syncthreads();
            smp_digit(hist, left, s_warp, s_digit, s_above);
            thr |= (uint32_t) s_digit << shift;
            left -= s_above;
            __syncthreads();
        }
        // the blocks at the threshold, listed where the histogram was
#pragma unroll
        for (int i = t; i < SMP_CAP; i += TK_T)
            if (i < n && c_key[i] == thr) {
                const int at = atomicAdd(&s_ties, 1);
                if (at < SMP_BINS) hist[at] = c_blk[i];
            }
        __syncthreads();
        whole = s_ties > SMP_BINS;
    }
    if (whole) {
        __syncthreads();
        block_topk_wide_stage(qi, scores, steps, max_blocks, cap, ids, reinterpret_cast<int(*)[256]>(smp_sm), s_gt, s_eq, s_digit, s_above);
        return;
    }

    // 4. a bit for every block taken; of those at the threshold the lowest, the last of them perhaps in part
    const int words = (int) smp_words(n_bid + 1), ties = s_ties;
    for (int i = t; i < words; i += TK_T) bits[i] = 0u;
    __syncthreads();
    int take[SMP_CAP / TK_T];
#pragma unroll
    for (int a = 0; a < SMP_CAP / TK_T; ++a) {
        const int i = t + a * TK_T;
        take[a] = 0;
        if (i >= n || c_key[i] < thr) continue;
        const int b = c_blk[i], w = b == n_bid ? w_tail : R;
        take[a] = w;
        if (c_key[i] == thr) {
            int before = 0;
            for (int j = 0; j < ties; ++j)
                if (hist[j] < b) before += R;             // the tail block is the last: it is before no other
            const int fit = left - before;
            take[a] = fit <= 0 ? 0 : fit < w ? fit : w;
            if (take[a] > 0 && take[a] < w) { s_cut_blk = b; s_cut_take = take[a]; }
        }
        if (take[a] > 0) atomicOr(&bits[b >> 5], 1u << (b & 31));
    }
    __syncthreads();

    // 5. the cells before each word of bits, then every block writes its own
    {
        const int per = (words + TK_T - 1) / TK_T, i0 = t * per;
        int cells = 0;
        for (int i = i0; i < i0 + per && i < words; ++i) cells += R * __popc(bits[i]);
        int total;
        int at = block_excl_scan(cells, s_warp, total);
        for (int i = i0; i < i0 + per && i < words; ++i) { first[i] = (uint16_t) at; at += R * __popc(bits[i]); }
        __syncthreads();
    }
    const int cut = s_cut_blk, cut_less = cut >= 0 ? R - s_cut_take : 0;
#pragma unroll
    for (int a = 0; a < SMP_CAP / TK_T; ++a) {
        if (take[a] == 0) continue;
        const int b = c_blk[t + a * TK_T];
        int at = first[b >> 5] + R * __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
        if (cut >= 0 && cut < b) at -= cut_less;
#pragma unroll
        for (int c = 0; c < R; ++c)
            if (c < take[a]) out[at + c] = (int32_t) (b * R + c);
    }
}
}  // namespace
}  // namespace basalt::kernels
