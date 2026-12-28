// src/models/mistral5/kernels/sdsa_fused.cuh - a prompt chunk's key selection behind a long chat, without writing the scores: a sample
// of the keys gives each row a threshold a little more than top_k keys pass, one launch scores up to 1,024 rows against every key and
// lists those that pass, and the exact selection among them is sdsa_sampled.cuh's. The scores are idx_scores_wide_stage's, bit for bit
// (the same tensor core products and sums), so the selection is the one the stored scores give. Text that repeats itself gives thousands
// of keys the very same score: there the threshold is a score and a position (the selection's own order, the lower position first among
// equals), so the list stays as short as any other. A row whose list is too short or too long all the same has its scores computed
// again, stored, and selected from (rare, and slow: that is what the five standard deviations are for).
//
// Before, 32 rows' scores at a time were stored (450,000 a row), read again by the selection, and every key was read for every 32 rows.
#pragma once

// Included inside sdsa.cu's anonymous namespace, after sdsa_sampled.cuh and the wide scoring stage.


constexpr int kFuseList = kSampMaxCand;      // 5,120 candidates a row at most
constexpr int kFuseTiles = 32;               // key tiles a block runs
constexpr int kFuseRows = 1024;              // rows a launch
constexpr int kFuseSpare = 2;                // rows whose stored scores fit beside each other, at least
constexpr uint32_t kFuseTies = 16;           // sampled scores alike in 22 bits from which the threshold is taken to the last bit
constexpr int64_t kFuseMinKeys = 65536;
constexpr int64_t kFuseStride = ((int64_t) kIdxDim + 4 + 15) / 16 * 16;
inline int fuse_samples(int64_t keys) { return keys > 262144 ? 32768 : 16384; }

// Sample j's key: one at random out of the j-th of `samples` equal parts of the n keys. Every (n / samples)-th key would meet a text that
// repeats itself at the same place of its lines each time.
__device__ __forceinline__ int64_t fuse_sample_key(int j, int64_t n, int samples) {
    const int64_t lo = (int64_t) j * n / samples, hi = (int64_t) (j + 1) * n / samples;
    uint32_t h = (uint32_t) j * 2654435761u;
    h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
    return hi > lo + 1 ? lo + (int64_t) (h % (uint32_t) (hi - lo)) : lo;
}

struct FuseTile {
    uint8_t sb[2][kScoreKeys][kScoreLd];
    float sks[2][kScoreKeys];
};

// The rows a block's threads hold: group r0's 32 rows as in idx_scores_wide_stage, or (one) the one row r0 on every thread.
// Runs tiles tile0 .. tile1; sink(row, key, score) gets every score of a live row's keys below its own bound. Threads past 256 only wait.
template <class Sink>
__device__ __forceinline__ void fuse_stage(FuseTile& sm, const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos,
                                           int rows, int r0, bool one, const uint8_t* __restrict__ idx, int64_t cs, int tile0, int tile1,
                                           int64_t n_all, Sink sink) {
    const bool on = threadIdx.x < kScoreWarps * 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, khalf = warp >> 2;
    const int rq = one ? r0 : r0 + (warp & 3) * 8 + g;
    const bool live = on && rq < rows;
    const int64_t n_row = live ? (int64_t) pos[rq] + 1 : 0;
    float w[kIdxHeads];
    uint32_t a[2][kIdxDim / 32][4];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) w[h] = live ? qw[(size_t) rq * kIdxHeads + h] : 0.f;
#pragma unroll
    for (int tau = 0; tau < 2; ++tau)
#pragma unroll
        for (int ks = 0; ks < kIdxDim / 32; ++ks)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t word = 0;
                if (live) {
                    const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) rq * kIdxHeads + 2 * tau + (q & 1)) * kIdxDim + ks * 32 +
                                                                      (q >> 1) * 16 + 4 * t);
                    word = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 | (uint32_t) to_e4m3(v.w) << 24;
                }
                a[tau][ks][q] = word;
            }
    if (on) score_tile_issue(sm.sb[0], sm.sks[0], idx, cs, (int64_t) tile0 * kScoreKeys, n_all);
    cp_async_commit();
    int buf = 0;
    for (int tile = tile0; tile < tile1; ++tile, buf ^= 1) {
        cp_async_wait_all();
        __syncthreads();
        if (tile + 1 < tile1) {
            if (on) score_tile_issue(sm.sb[buf ^ 1], sm.sks[buf ^ 1], idx, cs, (int64_t) (tile + 1) * kScoreKeys, n_all);
            cp_async_commit();
        }
        if (!on) continue;
#pragma unroll 1
        for (int part = 0; part < 4; ++part) {
            float acc[2][2][4] = {};
#pragma unroll
            for (int ks = 0; ks < kIdxDim / 32; ++ks) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const uint8_t* brow = &sm.sb[buf][khalf * 64 + (part * 2 + jj) * 8 + g][ks * 32 + 4 * t];
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(brow), b1 = *reinterpret_cast<const uint32_t*>(brow + 16);
                    mma_e4m3(acc[0][jj], a[0][ks], b0, b1);
                    mma_e4m3(acc[1][jj], a[1][ks], b0, b1);
                }
            }
            float s[4];
            int key[4];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int kk = khalf * 64 + (part * 2 + jj) * 8 + 2 * t;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float h0 = __fmul_rn(w[0], fmaxf(acc[0][jj][e], 0.0f)), h1 = __fmul_rn(w[1], fmaxf(acc[0][jj][2 + e], 0.0f));
                    const float h2 = __fmul_rn(w[2], fmaxf(acc[1][jj][e], 0.0f)), h3 = __fmul_rn(w[3], fmaxf(acc[1][jj][2 + e], 0.0f));
                    s[2 * jj + e] = __fmul_rn(__fadd_rn(__fadd_rn(h0, h1), __fadd_rn(h2, h3)), sm.sks[buf][kk + e]);
                    key[2 * jj + e] = tile * kScoreKeys + kk + e;
                }
            }
            sink(rq, key, s, n_row);
        }
    }
    __syncthreads();
}

// The sample of the first row's `n` keys side by side; a thread a 16-byte word.
__global__ void idx_fuse_sample_kernel(const uint8_t* __restrict__ idx, int64_t cs, const int32_t* __restrict__ pos, int samples,
                                       uint8_t* __restrict__ out, int32_t* __restrict__ spos, int rows) {
    bk::pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, j = i / 9, c = i % 9;
    if (i < rows) spos[i] = samples - 1;
    if (j >= samples) return;
    const int64_t n = (int64_t) pos[0] + 1;
    const uint8_t* const from = idx + (size_t) fuse_sample_key(j, n, samples) * cs;
    uint8_t* const to = out + (size_t) j * kFuseStride;
    if (c < 8) *reinterpret_cast<uint4*>(to + 16 * c) = *reinterpret_cast<const uint4*>(from + 16 * c);
    else *reinterpret_cast<uint4*>(to + kIdxDim) = make_uint4(*reinterpret_cast<const uint32_t*>(from + kIdxDim), 0u, 0u, 0u);
}

// A block a row: the threshold that its sample's share of top_k and five standard deviations more reach. `last`: of the keys that score
// the threshold itself, the last position that counts (all of them, unless many of the sample do).
__global__ void __launch_bounds__(kTopThreads) idx_fuse_threshold_kernel(const float* __restrict__ scores, const int32_t* __restrict__ pos,
                                                                         int samples, int top_k, uint32_t* __restrict__ thr,
                                                                         uint32_t* __restrict__ last, uint32_t* __restrict__ count,
                                                                         uint32_t* __restrict__ redo) {
    bk::pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const float* const s = scores + (size_t) r * samples;
    const float m = (float) top_k * (float) samples / (float) (pos[0] + 1);
    uint32_t want = (uint32_t) ceilf(m + 5.0f * sqrtf(m) + 4.0f), pre = 0u;
    __shared__ TopRadixShared sm;
    for (int pass = 0; pass < 2; ++pass) {
        sm.hist[tid] = 0u, sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        for (int i = tid; i < samples; i += kTopThreads) {
            const uint32_t k = order_key(s[i]);
            const bool in = pass == 0 || (k >> 21) == (pre >> 21);
            hist_add_warp(sm.hist, in, in ? (pass == 0 ? k >> 21 : (k >> 10) & 0x7FFu) : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << (pass == 0 ? 21 : 10);
        want = sm.need;
        __syncthreads();
    }
    uint32_t upto = 0xFFFFFFFFu;
    if (sm.eq_total > kFuseTies) {   // the last 10 bits, then the place of the last one wanted among the equals
        sm.hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < samples; i += kTopThreads) {
            const uint32_t k = order_key(s[i]);
            const bool in = (k >> 10) == (pre >> 10);
            hist_add_warp(sm.hist, in, in ? k & 0x3FFu : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        want = sm.need;
        if (want < sm.eq_total) {
            __syncthreads();
            uint32_t seen = 0u;
            for (int i = tid; seen < want; i += kTopThreads) {   // the sample is in the order of the keys
                const bool eq = i < samples && order_key(s[i]) == pre;
                int total = 0;
                const uint32_t rank = seen + (uint32_t) block_excl_scan(sm.wsum, eq ? 1 : 0, total);
                if (eq && rank + 1u == want) sm.hist[0] = (uint32_t) fuse_sample_key(i, (int64_t) pos[0] + 1, samples);
                seen += (uint32_t) total;
                __syncthreads();
            }
            upto = sm.hist[0];
        }
    }
    if (tid == 0) thr[r] = pre, last[r] = upto, count[r] = 0u;
    if (tid == 0 && r == 0) *redo = 0u;
}

// Block (x, y): the 32 rows of group x against kFuseTiles key tiles from y's (a group's neighbours read the same keys, from L2).
__global__ void __launch_bounds__(kScoreWarps * 32, 2) idx_fuse_scores_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                             const int32_t* __restrict__ pos, int rows,
                                                                             const uint8_t* __restrict__ idx, int64_t cs,
                                                                             const uint32_t* __restrict__ thr, const uint32_t* __restrict__ last,
                                                                             uint32_t* __restrict__ count, uint64_t* __restrict__ list) {
    bk::pdl_wait();
    __shared__ __align__(16) FuseTile sm;
    const int r0 = blockIdx.x * kScoreRows;
    const int64_t n = (int64_t) pos[min(r0 + kScoreRows, rows) - 1] + 1;   // the rows are a prompt's, one position after the other
    const int tiles = (int) ((n + kScoreKeys - 1) / kScoreKeys), t0 = blockIdx.y * kFuseTiles, t1 = min(t0 + kFuseTiles, tiles);
    if (t0 >= t1) return;
    const int mine = r0 + ((threadIdx.x >> 5) & 3) * 8 + ((threadIdx.x & 31) >> 2);
    const uint32_t th = mine < rows ? thr[mine] : 0xFFFFFFFFu, upto = mine < rows ? last[mine] : 0u;
    fuse_stage(sm, qf, qw, pos, rows, r0, false, idx, cs, t0, t1, n, [&](int r, const int (&key)[4], const float (&s)[4], int64_t n_row) {
        uint32_t hit = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t k = order_key(s[i]);
            hit |= (uint32_t) (key[i] < n_row && (k > th || (k == th && (uint32_t) key[i] <= upto))) << i;
        }
        if (!hit) return;
        uint32_t at = atomicAdd(&count[r], (uint32_t) __popc(hit));
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (hit >> i & 1u) {
                if (at < (uint32_t) kFuseList) list[(size_t) r * kFuseList + at] = (uint64_t) order_key(s[i]) << 32 | (uint32_t) key[i];
                ++at;
            }
    });
}

// The selection among a row's list. A row whose list does not do goes on the list `redo` (its length first).
__global__ void __launch_bounds__(kSampThreads, 2) idx_fuse_final_kernel(const int32_t* __restrict__ pos, int top_k, const uint32_t* __restrict__ count,
                                                                        const uint64_t* __restrict__ list, uint32_t* __restrict__ redo,
                                                                        int32_t* __restrict__ sel) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    bk::pdl_wait();
    SampShared& sm = *reinterpret_cast<SampShared*>(dyn_smem);
    const int r = blockIdx.x, tid = threadIdx.x;
    const uint32_t take = (uint32_t) top_k, found = count[r];
    if (found < take || found > (uint32_t) kFuseList) {
        if (tid == 0) redo[1u + atomicAdd(redo, 1u)] = (uint32_t) r;
        return;
    }
    const uint64_t* const l = list + (size_t) r * kFuseList;
    for (uint32_t i = tid; i < found; i += kSampThreads) {
        const uint64_t v = l[i];
        sm.cand_key[i] = (uint32_t) (v >> 32), sm.cand_idx[i] = (uint32_t) v;
    }
    __syncthreads();
    samp_resolve(sm, found, take, (int64_t) pos[r] + 1, sel + (size_t) r * top_k);
}

// The rows of `redo`, if any: their scores stored after all, where the lists were. Every block has a row of room of its own and takes
// each gridDim.x-th of them.
__global__ void __launch_bounds__(kSampThreads, 2) idx_fuse_redo_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                       const int32_t* __restrict__ pos, int rows, int top_k,
                                                                       const uint8_t* __restrict__ idx, int64_t cs,
                                                                       const uint32_t* __restrict__ redo, float* __restrict__ room, int64_t ld,
                                                                       int32_t* __restrict__ sel) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    bk::pdl_wait();
    static_assert(sizeof(FuseTile) <= kSampSmemBytes);
    const uint32_t n_redo = redo[0];
    float* const buf = room + (size_t) blockIdx.x * ld;
    const bool first = (threadIdx.x >> 5 & 3) == 0 && ((threadIdx.x & 31) >> 2) == 0;
    for (uint32_t i = blockIdx.x; i < n_redo; i += gridDim.x) {
        const int r = (int) redo[1u + i];
        const int64_t n = (int64_t) pos[r] + 1;
        fuse_stage(*reinterpret_cast<FuseTile*>(dyn_smem), qf, qw, pos, rows, r, true, idx, cs, 0, (int) ((n + kScoreKeys - 1) / kScoreKeys), n,
                   [&](int, const int (&key)[4], const float (&s)[4], int64_t n_row) {
                       if (!first) return;
#pragma unroll
                       for (int k = 0; k < 4; ++k)
                           if (key[k] < n_row) buf[key[k]] = s[k];
                   });
        samp_fallback_radix(*reinterpret_cast<SampShared*>(dyn_smem), buf, n, (uint32_t) top_k, sel + (size_t) r * top_k);
        __syncthreads();
    }
}

// A launch's scratch: the lists (before them, in the same bytes, the sample's keys and scores; after them the scores of the rows done
// again), the counts, thresholds and their positions, the sample's positions, the rows to do again.
struct FuseScratch {
    uint64_t* list;
    uint8_t* keys;
    float* sampled;
    uint32_t *count, *thr, *last, *redo;
    int32_t* spos;
    int spare;   // rows of scores that fit where the lists are
    size_t bytes;
};
inline FuseScratch fuse_scratch(void* p, int rows, int64_t max_keys) {
    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const int S = fuse_samples(max_keys);
    auto* const b = static_cast<uint8_t*>(p);
    const size_t keys = up((size_t) S * kFuseStride), row = (((size_t) max_keys + 3) & ~(size_t) 3) * 4;
    const size_t lists = std::max({(size_t) rows * kFuseList * 8, keys + (size_t) rows * S * 4, (size_t) kFuseSpare * row});
    size_t at = up(lists);
    const auto take = [&](size_t n) { const size_t o = at; at += up(n); return b + o; };
    FuseScratch z{};
    z.list = reinterpret_cast<uint64_t*>(b), z.keys = b, z.sampled = reinterpret_cast<float*>(b + keys);
    z.count = reinterpret_cast<uint32_t*>(take((size_t) rows * 4)), z.thr = reinterpret_cast<uint32_t*>(take((size_t) rows * 4));
    z.last = reinterpret_cast<uint32_t*>(take((size_t) rows * 4)), z.spos = reinterpret_cast<int32_t*>(take((size_t) rows * 4));
    z.redo = reinterpret_cast<uint32_t*>(take(((size_t) rows + 1) * 4)), z.spare = (int) std::min(lists / row, (size_t) rows);
    z.bytes = at;
    return z;
}
