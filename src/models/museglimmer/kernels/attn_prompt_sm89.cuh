// attn_prompt below sm_90, included by attn_prompt.cu: without tensor copies or transaction barriers, every warp
// loads a tile of keys and values into one swizzled stage, then the consumer warps run the sm_90 fragment math, so
// results match it row for row. Cells past the chunks end read as zeros, like the tensor maps out-of-bounds fill.
// An int8 cache's scores are int8 products (qk_int8.cuh) of its keys' codes, which are staged as stored, a tile's scales behind them.
constexpr int kAdaKeyRow = HD + 16;   // such a key row's bytes in a stage, padded: a fragment's rows in different banks

template <int KF, int kKeys>
struct CfgAda {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr int kThreads = (kConsumers + 1) * 32;
    static constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys then its values (fp16, swizzled)
    static constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr size_t smem() { return (size_t) kStage; }
};

template <int KF, int kKeys>
__global__ void __launch_bounds__(CfgAda<KF, kKeys>::kThreads, 1)
    attn_prompt_kernel_ada(const PromptArgs a, int rows, int64_t cells, int64_t scale_at) {
    using C = CfgAda<KF, kKeys>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;
    static constexpr bool kInt = KF == (int) KvType::I8;
    extern __shared__ __align__(1024) uint8_t sm[];
    __half* const tile_kv = reinterpret_cast<__half*>(sm);
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the block's positions [first, last], as the sm_90+ kernel splits them (shape())
    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * kConsumers / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;
    const int active = (P * G + 15) / 16;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    // tile `tile` into the stage: keys then values, every thread a share
    const auto load = [&](int tile) {
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        const int c0 = cell0(tile);
        for (int x = tid; x < n; x += C::kThreads) {
            const int row = x / per_row, c = x - row * per_row;
            const int part = row >= kKeys, rr = row - part * kKeys;
            const int64_t cell = (int64_t) c0 + rr;
            const uint8_t* base = static_cast<const uint8_t*>(part ? cache.v : cache.k);
            const int64_t cs = part ? cache.vcs : cache.cs;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (cell < cells) {
                const uint8_t* crow = base + cell * cs;
                if constexpr (C::kDirect) {
                    out = *reinterpret_cast<const uint4*>(crow + ((int64_t) h * HD + 8 * c) * 2);
                } else if constexpr (KF == (int) KvType::N4) {
                    const uint8_t* codes = crow + (int64_t) h * C::kRowB;
                    const uint8_t* scales = crow + scale_at;
                    out = kv4_decode8(*reinterpret_cast<const uint32_t*>(codes + 4 * c), scales[h * (HD / kKvGroup4) + c / 2]);
                } else if constexpr (KF == (int) KvType::F8) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(crow + (int64_t) h * HD + 8 * c);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                } else {   // int8: code times group scale, rounded to fp16 once like the sm_90 path
                    const uint2 w2 = *reinterpret_cast<const uint2*>(crow + (int64_t) h * HD + 8 * c);
                    if (!part) {   // a key: its codes, and its two scales once
                        *reinterpret_cast<uint2*>(sm + rr * kAdaKeyRow + 8 * c) = w2;
                        if (c == 0) reinterpret_cast<uint32_t*>(sm + kKeys * kAdaKeyRow)[rr] = reinterpret_cast<const uint32_t*>(crow + scale_at)[h];
                        continue;
                    }
                    const __half* scales = reinterpret_cast<const __half*>(crow + scale_at);
                    const __half sc = scales[h * (HD / kKvGroup) + (8 * c) / kKvGroup];
                    const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                    const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                    unsigned q[4];
                    q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                    q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                    q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                    q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                        q[k] = *reinterpret_cast<const unsigned*>(&v);
                    }
                    out = make_uint4(q[0], q[1], q[2], q[3]);
                }
            }
            if (kInt && !part) {   // past the cells: zeros
                *reinterpret_cast<uint2*>(sm + rr * kAdaKeyRow + 8 * c) = make_uint2(0u, 0u);
                if (c == 0) reinterpret_cast<uint32_t*>(sm + kKeys * kAdaKeyRow)[rr] = 0u;
                continue;
            }
            *reinterpret_cast<uint4*>(tile_kv + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
        }
    };
    const bool computes = wp < active;
    int rlo[2] = {0, 0}, rhi[2] = {0, 0}, rrow[2] = {0, 0}, rhead[2] = {0, 0};
    bool rok[2] = {false, false};
    unsigned qf[kInt ? 1 : KS][4] = {};
    qk8::Query q8;
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    if (computes) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = wp * 16 + g + 8 * e;
            rok[e] = rr < P * G;
            rrow[e] = rok[e] ? first + rr % P : last;
            rhead[e] = h * G + (rok[e] ? rr / P : 0);
            const int p = (int) a.pos0 + rrow[e];
            rhi[e] = p;
            rlo[e] = W > 0 ? p - W + 1 : 0;
        }
        if constexpr (kInt) q8.split([&](int e) { return a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD; }, t);
#pragma unroll
        for (int ks = 0; ks < (kInt ? 0 : KS); ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
                const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
                qf[ks][r] = h2(v.x, v.y);
            }
    }
    for (int tile = t0; tile <= t1; ++tile) {
        __syncthreads();   // every warp is done reading the previous tile
        load(tile);
        __syncthreads();
        if (!computes) continue;
        const __half* Kt = tile_kv;
        const __half* Vt = tile_kv + kKeys * HD;
        float s[NK][4] = {};
        if constexpr (kInt) {
            const __half* const sk = reinterpret_cast<const __half*>(sm + kKeys * kAdaKeyRow);
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb)
                q8.scores(sm + kb * 16 * kAdaKeyRow, kAdaKeyRow, lane, [&](int key, int gr) { return __half2float(sk[2 * (kb * 16 + key) + gr]); },
                          s[2 * kb], s[2 * kb + 1]);
        }
#pragma unroll
        for (int kb = 0; kb < (kInt ? 0 : kKeys / 16); ++kb)
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3,
                      Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(s[2 * kb], qf[ks], b0, b1);
                mma(s[2 * kb + 1], qf[ks], b2, b3);
            }
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
    }
    if (!computes) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

template <int KF, int kKeys>
void launch_ada(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = CfgAda<KF, kKeys>;
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);   // cs 0: the cells side by side
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    const int64_t cells = std::min<int64_t>(kv.cap, a.pos0 + rows);
    const int64_t scale_at = (int64_t) a.sh.n_kv * C::kRowB;   // a cell's scales after its codes (int8, NVFP4)
    const dim3 grid((unsigned) shape(a, rows, G, kConsumers));
    const auto kernel = attn_prompt_kernel_ada<KF, kKeys>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    kernel<<<grid, C::kThreads, C::smem(), st>>>(a, rows, cells, scale_at);
}

// ---- every warp computes, and the tiles stream in by cp.async while the ones before them are computed. A quantized cache is
// written out once as fp16 cells for the layer (stage_cells). A position gets the same bits whatever rows it runs with.
constexpr int kAdaWarps = 12, kAdaKeys = 32, kAdaStages = 4;
// An int8 cache's keys and their scales stream in as stored, only its values are written out.
template <bool kInt>
struct AdaStage {
    static constexpr int kV = kAdaKeys * HD * 2;   // the values' fp16 tile (swizzled), first
    static constexpr int kKeyBytes = kInt ? kAdaKeys * kAdaKeyRow : kV, kScaleAt = kV + kKeyBytes;
    static constexpr int kBytes = kInt ? (kScaleAt + kAdaKeys * (HD / kKvGroup) * 2 + 1023) / 1024 * 1024 : 2 * kV;   // 1024: the swizzle's pattern
};

// The quantized cells [c0, c0 + n) as fp16 cells side by side at their own index: out[cell][n_kv][HD], keys (`ko` null: none) and values.
template <int KF>
__global__ void __launch_bounds__(256) stage_cells_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, int64_t cs, int64_t vcs, int64_t c0,
                                                          int64_t n, int n_kv, int64_t scale_at, uint4* __restrict__ ko, uint4* __restrict__ vo) {
    const int per = n_kv * (HD / 8);   // 8 values a thread
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (ko ? 2 : 1) * n * per) return;
    const bool val = !ko || i >= n * per;
    const int64_t j = ko && val ? i - n * per : i, cell = c0 + j / per;
    const int c = (int) (j % per), h = c / (HD / 8), at = c % (HD / 8);
    const uint8_t* const row = (val ? vc + cell * vcs : kc + cell * cs);
    uint4 out;
    if constexpr (KF == (int) KvType::N4) {
        const uint8_t* const scales = row + scale_at;
        out = kv4_decode8(*reinterpret_cast<const uint32_t*>(row + (int64_t) h * (HD / 2) + 4 * at), scales[h * (HD / kKvGroup4) + at / 2]);
    } else {
        const uint2 w2 = *reinterpret_cast<const uint2*>(row + (int64_t) h * HD + 8 * at);
        unsigned q[4];
        if constexpr (KF == (int) KvType::F8) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __half2 v = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (((k < 2 ? w2.x : w2.y) >> (16 * (k & 1))) & 0xffffu), __NV_E4M3));
                q[k] = *reinterpret_cast<const unsigned*>(&v);
            }
        } else {   // int8: the code times its group's scale, rounded once
            const __half sc = reinterpret_cast<const __half*>(row + scale_at)[h * (HD / kKvGroup) + 8 * at / kKvGroup];
            const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
            const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
            q[0] = __byte_perm(u0, 0x64646464u, 0x5140), q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
            q[2] = __byte_perm(u1, 0x64646464u, 0x5140), q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                q[k] = *reinterpret_cast<const unsigned*>(&v);
            }
        }
        out = make_uint4(q[0], q[1], q[2], q[3]);
    }
    (val ? vo : ko)[cell * per + c] = out;
}

template <bool kInt>
__global__ void __launch_bounds__(kAdaWarps * 32, 1) attn_prompt_stream_kernel(const PromptArgs a, int rows, int64_t cells, const uint8_t* __restrict__ kb,
                                                                              const uint8_t* __restrict__ vb, int64_t cs, int64_t vcs) {
    using SG = AdaStage<kInt>;
    constexpr int KS = HD / 16, NT = HD / 8, NK = kAdaKeys / 8, TILE = SG::kBytes, NTH = kAdaWarps * 32;
    constexpr int kVAt = kInt ? 0 : SG::kV, kKAt = kInt ? SG::kV : 0;   // the tiles in a stage
    extern __shared__ __align__(1024) uint8_t sm[];
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, Wn = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * kAdaWarps / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per), P = last - first + 1;
    const bool computes = wp < (P * G + 15) / 16;
    const int kmax = (int) a.pos0 + last, kmin = Wn > 0 ? max(0, (int) a.pos0 + first - Wn + 1) : 0;
    const int t0 = kmin / kAdaKeys, t1 = kmax / kAdaKeys, cap = (int) a.kv.cap, kbase = kmin - kmin % cap;
    const auto load = [&](int tile) {
        if (tile <= t1) {
            int c0 = tile * kAdaKeys - kbase;
            c0 = c0 >= cap ? c0 - cap : c0;
            uint8_t* const st = sm + ((tile - t0) % kAdaStages) * TILE;
            if constexpr (kInt) {
#pragma unroll 1
                for (int x = tid; x < kAdaKeys * (HD / 8 + HD / 16); x += NTH) {   // the values' halves, then the keys' codes
                    const bool key = x >= kAdaKeys * (HD / 8);
                    const int y = key ? x - kAdaKeys * (HD / 8) : x, per_row = key ? HD / 16 : HD / 8, rr = y / per_row, c = y % per_row;
                    const int64_t cell = (int64_t) c0 + rr, at = min(cell, cells - 1);
                    const uint8_t* const src = key ? kb + at * cs + (int64_t) h * HD + 16 * c : vb + at * vcs + (int64_t) h * HD * 2 + 16 * c;
                    void* const to = key ? (void*) (st + kKAt + rr * kAdaKeyRow + 16 * c) : (void*) (reinterpret_cast<__half*>(st) + sw<kAdaKeys>(rr, 8 * c));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(su32(to)), "l"(src), "r"(cell < cells ? 16 : 0) : "memory");
                }
                if (tid < kAdaKeys) {   // a key's two group scales
                    const int64_t cell = (int64_t) c0 + tid;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(su32(st + SG::kScaleAt + 4 * tid)),
                                 "l"(kb + min(cell, cells - 1) * cs + (int64_t) sh.n_kv * HD + 4 * h), "r"(cell < cells ? 4 : 0) : "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                return;
            }
            __half* const dst = reinterpret_cast<__half*>(st);
#pragma unroll 1
            for (int x = tid; x < 2 * kAdaKeys * (HD / 8); x += NTH) {
                const int row = x / (HD / 8), c = x % (HD / 8), part = row >= kAdaKeys, rr = row - part * kAdaKeys;
                const int64_t cell = (int64_t) c0 + rr;
                const uint8_t* const src = (part ? vb + min(cell, cells - 1) * vcs : kb + min(cell, cells - 1) * cs) + (int64_t) h * HD * 2 + 16 * c;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(su32(dst + part * kAdaKeys * HD + sw<kAdaKeys>(rr, 8 * c))), "l"(src),
                             "r"(cell < cells ? 16 : 0) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int rlo[2] = {0, 0}, rhi[2] = {0, 0}, rrow[2] = {0, 0}, rhead[2] = {0, 0};
    bool rok[2] = {false, false};
    unsigned qf[kInt ? 1 : KS][4] = {};
    qk8::Query q8;
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < kAdaStages - 1; ++i) load(t0 + i);
    if (computes) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = wp * 16 + g + 8 * e;
            rok[e] = rr < P * G;
            rrow[e] = rok[e] ? first + rr % P : last;
            rhead[e] = h * G + (rok[e] ? rr / P : 0);
            rhi[e] = (int) a.pos0 + rrow[e];
            rlo[e] = Wn > 0 ? rhi[e] - Wn + 1 : 0;
        }
        if constexpr (kInt) {
            q8.split([&](int e) { return a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD; }, t);
        } else {
#pragma unroll
            for (int ks = 0; ks < KS; ++ks)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
                    const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
                    qf[ks][r] = h2(v.x, v.y);
                }
        }
    }
    for (int tile = t0; tile <= t1; ++tile) {
        asm volatile("cp.async.wait_group %0;" ::"n"(kAdaStages - 2) : "memory");
        __syncthreads();   // the tile is in, and every warp is done with the one whose place the next copy takes
        load(tile + kAdaStages - 1);
        if (!computes) continue;
        const uint8_t* const St = sm + ((tile - t0) % kAdaStages) * TILE;
        const __half* const Kt = reinterpret_cast<const __half*>(St + kKAt);
        const __half* const Vt = reinterpret_cast<const __half*>(St + kVAt);
        float p[2][NK][2];
        {
            float s[NK][4] = {};
            if constexpr (kInt) {
                const __half* const sk = reinterpret_cast<const __half*>(St + SG::kScaleAt);
#pragma unroll
                for (int kb2 = 0; kb2 < kAdaKeys / 16; ++kb2)
                    q8.scores(St + kKAt + kb2 * 16 * kAdaKeyRow, kAdaKeyRow, lane, [&](int key, int gr) { return __half2float(sk[2 * (kb2 * 16 + key) + gr]); },
                              s[2 * kb2], s[2 * kb2 + 1]);
            } else {
#pragma unroll
                for (int kb2 = 0; kb2 < kAdaKeys / 16; ++kb2)
#pragma unroll
                    for (int ks = 0; ks < KS; ++ks) {
                        unsigned b0, b1, b2, b3;
                        ldsm4(b0, b1, b2, b3, Kt + sw<kAdaKeys>(kb2 * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                        mma(s[2 * kb2], qf[ks], b0, b1);
                        mma(s[2 * kb2 + 1], qf[ks], b2, b3);
                    }
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v[NK][2], mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int key = tile * kAdaKeys + nt * 8 + 2 * t + c;
                        v[nt][c] = key >= rlo[e] && key <= rhi[e] ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                        mx = fmaxf(mx, v[nt][c]);
                    }
                mx = qmax(mx);
                const float mn = fmaxf(m[e], mx), corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
                float sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                        sum += p[e][nt][c];
                    }
                l[e] = l[e] * corr + sum;
                m[e] = mn;
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    o[dt][2 * e] *= corr;
                    o[dt][2 * e + 1] *= corr;
                }
            }
        }
        unsigned pa[kAdaKeys / 16][4];
#pragma unroll
        for (int kb2 = 0; kb2 < kAdaKeys / 16; ++kb2) {
            pa[kb2][0] = h2(p[0][2 * kb2][0], p[0][2 * kb2][1]), pa[kb2][1] = h2(p[1][2 * kb2][0], p[1][2 * kb2][1]);
            pa[kb2][2] = h2(p[0][2 * kb2 + 1][0], p[0][2 * kb2 + 1][1]), pa[kb2][3] = h2(p[1][2 * kb2 + 1][0], p[1][2 * kb2 + 1][1]);
        }
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
#pragma unroll
            for (int kb2 = 0; kb2 < kAdaKeys / 16; ++kb2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kAdaKeys>(kb2 * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa[kb2], b0, b1);
                mma(o[dt + 1], pa[kb2], b2, b3);
            }
        }
    }
    if (!computes) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* const out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* const gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                                                                   o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

// The streaming kernel, a quantized cache's cells written out into `ks`, `vs` (`bytes` each) first (of an int8 one the values alone). False when they do not fit there.
template <int KF>
bool launch_ada_stream(PromptArgs a, int rows, int G, void* ks, void* vs, size_t bytes, cudaStream_t st) {
    constexpr bool kInt = KF == (int) KvType::I8;
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD), wide = (int64_t) a.sh.n_kv * HD * 2;
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kAdaKeys != 0) return false;
    const int64_t cells = std::min<int64_t>(kv.cap, a.pos0 + rows);
    const uint8_t *kb = static_cast<const uint8_t*>(kv.k), *vb = static_cast<const uint8_t*>(kv.v);
    int64_t cs = kv.cs, vcs = kv.vcs;
    if constexpr (KF != (int) KvType::F16) {
        if (ks == nullptr || vs == nullptr || (size_t) (cells * wide) > bytes) return false;
        const int64_t scale_at = (int64_t) a.sh.n_kv * (KF == (int) KvType::N4 ? HD / 2 : HD), n = (kInt ? 1 : 2) * cells * a.sh.n_kv * (HD / 8);
        stage_cells_kernel<KF><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(kb, vb, cs, vcs, 0, cells, a.sh.n_kv, scale_at,
                                                                            kInt ? nullptr : static_cast<uint4*>(ks), static_cast<uint4*>(vs));
        vb = static_cast<const uint8_t*>(vs), vcs = wide;
        if (!kInt) kb = static_cast<const uint8_t*>(ks), cs = wide;
    }
    const dim3 grid((unsigned) shape(a, rows, G, kAdaWarps));
    constexpr int smem = kAdaStages * AdaStage<kInt>::kBytes;
    cudaFuncSetAttribute(attn_prompt_stream_kernel<kInt>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attn_prompt_stream_kernel<kInt><<<grid, kAdaWarps * 32, smem, st>>>(a, rows, cells, kb, vb, cs, vcs);
    return true;
}
