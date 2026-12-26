// Routed-only reads of the prompt path (prompt.hpp, kRoutedOnlyRows): a short read copies in only the experts off the card
// its rows route to, and the CPU pool computes those few pairs route to.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>
#include <chrono>
#include <future>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

// Whether a read of `rows` rows in all, whose buffers are open, is routed-only: one card, MXFP4 experts, one chunk a pass.
bool PromptPath::routed_read(int rows) const {
    return mxfp4_card_ && !no_routed_ && staging_ && rows <= kRoutedOnlyRows && pass_slots() == 1;
}

// The buffers of a routed-only read of `rows` rows, kept for the ones after it. False: no room for them, and such reads go on
// staging every expert.
bool PromptPath::routed_buffers(int rows) {
    if (rows <= ro_rows_) return true;
    const Geometry& g = m_.geo();
    size_t R = kRoutedOnlyRows / 6;
    while (R < (size_t) rows) R *= 2;
    R = std::min(R, (size_t) kRoutedOnlyRows);
    for (void* p : {(void*) ids_h_, (void*) lat_h_, (void*) cpu_out_, (void*) cpu_dst_})
        if (p) cudaFreeHost(p);
    if (ids_d_) cudaFree(ids_d_);
    platform::free_aligned(acts_);
    ids_h_ = ids_d_ = cpu_dst_ = nullptr, lat_h_ = cpu_out_ = nullptr, acts_ = nullptr, ro_rows_ = 0;
    if (cudaHostAlloc((void**) &ids_h_, R * g.n_used * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &lat_h_, R * g.n_latent * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &cpu_out_, (size_t) kCpuPairs * g.n_latent * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &cpu_dst_, (size_t) kCpuPairs * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &ids_d_, R * g.n_used * 4) != cudaSuccess ||
        !(acts_ = (uint8_t*) platform::alloc_aligned(std::min(R, (size_t) kCpuPairs) * bk::cpu::kNativeActBytes, 64))) {
        cudaGetLastError();
        no_routed_ = true;   // what did allocate goes with the prompt path
        basalt::log::warn("basalt mistral5", "no room for the buffers of short prompt reads: they copy in every expert off the card");
        return false;
    }
    job_of_.assign((size_t) g.n_expert, -1);
    act_of_.assign(R, -1);
    jobs_.reserve((size_t) g.n_expert);
    cnt_.assign((size_t) g.n_expert, 0);
    ahead_on_.assign((size_t) g.n_moe, 0);
    idle_.resize((size_t) g.n_moe, 0.0f);
    for (cudaEvent_t& e : idle_ev_)
        if (!e && cudaEventCreate(&e) != cudaSuccess) {
            (void) cudaGetLastError();
            no_routed_ = true;
            return false;
        }
    ro_rows_ = (int) R;
    return true;
}

PromptPath::ReadWorkers::ReadWorkers(PromptPath& p) {
    bk::cpu::ExpertPool* pool = p.routed_only_ ? p.m_.tier()->pool() : nullptr;
    if (!pool || pool->active_workers() <= kReadWorkers) return;
    p_ = &p, before_ = pool->active_workers();
    pool->set_active_workers(kReadWorkers);
}

PromptPath::ReadWorkers::~ReadWorkers() {
    if (!p_) return;
    p_->cpu_wait();   // a failed read may leave a batch
    p_->m_.tier()->pool()->set_active_workers(before_);
}

void PromptPath::routed_end() {
    if (!routed_only_) return;
    cpu_wait();
    routed_only_ = false;
    idle_from_ = -1;
    const double n = (double) std::max<uint64_t>(ro_layers_, 1);
    if (++ro_reads_ <= 5 || ro_reads_ % 100 == 0)
        basalt::log::info("basalt mistral5", "routed read %llu: %.1f experts a layer copied in, %.1f ahead of its choices, %.1f computed by the CPU (%.1f pairs, %.2f ms)",
                          (unsigned long long) ro_reads_, (double) ro_copies_ / n, (double) ro_ahead_ / n, (double) ro_cpu_experts_ / n, (double) ro_cpu_pairs_ / n,
                          ro_cpu_ms_ / n);
    ro_cpu_ms_ = 0;
    ro_ahead_ = 0;
    ro_copies_ = ro_layers_ = ro_cpu_experts_ = ro_cpu_pairs_ = 0;
}

void PromptPath::stage_ahead(int l, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    if (l >= g.n_moe || heat_.empty() || sliced_ || stage_rings_ < 2) return;
    const float* heat = heat_.data() + (size_t) l * g.n_expert;
    const std::vector<int32_t>& offk = off_k_[(size_t) l];
    std::vector<Staged>& ram = ram_[(size_t) l];
    by_cost_.clear();
    for (int e = 0; e < g.n_expert; ++e)
        if (const int k = offk[(size_t) e]; k >= 0 && heat[e] > 0 && !ram[(size_t) k].ready && ram[(size_t) k].batch) by_cost_.push_back(e);
    const double ms = kIdlePart * idle_[(size_t) l] * ((float) rows + kIdleRows);
    const size_t n = std::min(by_cost_.size(), (size_t) (ms / cost_.copy));
    if (n == 0) return;
    std::partial_sort(by_cost_.begin(), by_cost_.begin() + (ptrdiff_t) n, by_cost_.end(),
                      [&](int32_t a, int32_t b) { return heat[a] != heat[b] ? heat[a] > heat[b] : a < b; });
    const int ring = first_unit_[(size_t) l] % stage_rings_;   // free: the products that read it were done before this layer's choices came back
    for (size_t i = 0; i < n; ++i) {
        Staged& x = ram[(size_t) offk[(size_t) by_cost_[i]]];
        batch_dst_.push_back(staging_ + ((size_t) ring * stage_n_ + x.k) * m_.stage_slot());
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
        x.ready = true;
    }
    cudaEventRecord(done_[ring ^ 1], st);   // behind this layer's own copies
    cudaStreamWaitEvent(copy_, done_[ring ^ 1], 0);
    flush_copies(cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(copied_[ring], copy_);
    (void) cudaStreamQuery(copy_);
    ahead_on_[(size_t) l] = 1;
    ro_ahead_ += n;
}

// The layer's choices back to the host, then only the experts off the card they name copied into their slots on the session
// stream, ahead of the products that read them, a unit (a slice of a layer) at a time. The other slots keep what they had: no
// pair reads them.
void PromptPath::routed_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, n = rows * g.n_used;
    const uint64_t slot = m_.stage_slot();
    core::ExpertTier* tier = m_.tier();
    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
    cpu_wait();
    if (idle_from_ >= 0) cudaEventRecord(idle_ev_[1], st);
    if (cudaMemcpyAsync(ids_h_, ids, (size_t) n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(lat_h_, lat, (size_t) rows * LT * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("cannot read the prompt's expert choices back");
    if (idle_from_ >= 0 && idle_from_ == l - 1) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, idle_ev_[0], idle_ev_[1]) == cudaSuccess) {
            float& i = idle_[(size_t) l];
            const float now = ms / ((float) rows + kIdleRows);
            i = i > 0 ? 0.5f * (i + now) : now;
        } else {
            (void) cudaGetLastError();
        }
    }
    idle_from_ = -1;
    if (ahead_on_[(size_t) l]) {
        ahead_on_[(size_t) l] = 0;
        cudaStreamWaitEvent(st, copied_[first_unit_[(size_t) l] % stage_rings_], 0);
    }
    const std::vector<int32_t>& offk = off_k_[(size_t) l];
    std::vector<Staged>& ram = ram_[(size_t) l];
    std::fill(cnt_.begin(), cnt_.end(), 0);
    for (int i = 0; i < n; ++i)
        if (const int e = ids_h_[i]; e >= 0 && e < NE) ++cnt_[(size_t) e];
    if (heat_.empty()) heat_.assign((size_t) g.n_moe * NE, 0.0f);
    for (int e = 0; e < NE; ++e) {
        float& h = heat_[(size_t) l * NE + e];
        h = 0.5f * h + (float) cnt_[(size_t) e] / (float) rows;
    }
    // The CPU's experts: the ones that cost it least for what they cost the bus, until both would be done at the same time.
    by_cost_.clear();
    double bus = 0;
    const auto copy_ms = [&](int e) { return ram[(size_t) offk[(size_t) e]].batch ? cost_.copy : cost_.pageable; };
    const auto pool_ms = [&](int e) { return cost_.scale * (cost_.expert + cost_.pair * cnt_[(size_t) e]); };
    for (int e = 0; e < NE; ++e) {
        const int k = offk[(size_t) e];
        if (k < 0 || cnt_[(size_t) e] == 0 || ram[(size_t) k].ready || !ram[(size_t) k].host) continue;
        by_cost_.push_back(e);
        bus += copy_ms(e);
    }
    std::sort(by_cost_.begin(), by_cost_.end(), [&](int32_t x, int32_t y) {
        const double cx = pool_ms(x) * copy_ms(y), cy = pool_ms(y) * copy_ms(x);
        return cx != cy ? cx < cy : x < y;
    });
    std::fill(job_of_.begin(), job_of_.end(), -1);
    double pool_time = 0;
    int pairs = 0;
    bool share = false;
    for (int32_t e : by_cost_) {
        if (pool_time + pool_ms(e) > bus - copy_ms(e)) break;
        if (pairs + cnt_[(size_t) e] > kCpuPairs) continue;
        pool_time += pool_ms(e), bus -= copy_ms(e), pairs += cnt_[(size_t) e];
        job_of_[(size_t) e] = NE;   // its job comes with its first pair
        share = true;
    }
    cpu_n_ = 0;
    cpu_plan_ms_ = pool_time / cost_.scale;
    const int32_t* card_ids = ids;
    if (share) {
        jobs_.clear();
        for (int32_t r : act_rows_) act_of_[(size_t) r] = -1;
        act_rows_.clear();
        for (int i = 0; i < n; ++i) {
            const int e = ids_h_[i];
            if (e < 0 || e >= NE || job_of_[(size_t) e] < 0) continue;
            int& j = job_of_[(size_t) e];
            if (j == NE || jobs_[(size_t) j].nt == bk::cpu::MAXT) {   // its first pair, or its job is full
                j = (int) jobs_.size();
                jobs_.emplace_back();
                jobs_.back().blob = ram[(size_t) offk[(size_t) e]].host;
            }
            bk::cpu::ExpertJobMulti& job = jobs_[(size_t) j];
            const int r = i / g.n_used;
            int32_t& at = act_of_[(size_t) r];
            if (at < 0) {
                at = (int32_t) act_rows_.size();
                act_rows_.push_back(r);
            }
            job.nact[job.nt] = acts_ + (size_t) at * bk::cpu::kNativeActBytes;
            job.out[job.nt++] = cpu_out_ + (size_t) cpu_n_ * LT;
            cpu_dst_[(size_t) cpu_n_++] = i;
            ids_h_[i] = -1;   // the card leaves the pair out
        }
        for (int e = 0; e < NE; ++e)
            if (job_of_[(size_t) e] >= 0) cnt_[(size_t) e] = 0, ++ro_cpu_experts_;
        cudaMemcpyAsync(ids_d_, ids_h_, (size_t) n * 4, cudaMemcpyHostToDevice, st);
        card_ids = ids_d_;
        ro_cpu_pairs_ += (uint64_t) cpu_n_;
        const bk::cpu::NativeFmt* f = &tier->fmt(l);
        bk::cpu::ExpertPool* pool = tier->pool();
        cpu_fut_ = std::async(std::launch::async, [this, f, pool, LT] {
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < act_rows_.size(); ++i)
                bk::cpu::native_quant_act(*f, lat_h_ + (size_t) act_rows_[i] * LT, acts_ + i * bk::cpu::kNativeActBytes);
            pool->run_split_multi_native(*f, jobs_.data(), (int) jobs_.size());
            cpu_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        });
        cpu_pending_ = true;
    }
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    const auto* dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
    for (int u = first_unit_[(size_t) l]; u < first_unit_[(size_t) l + 1]; ++u) {
        const Unit& unit = units_[(size_t) u];
        for (int e = unit.e0; e < unit.e1; ++e) {
            const int k = offk[(size_t) e];
            if (k < 0 || cnt_[(size_t) e] == 0 || ram[(size_t) k].ready) continue;   // ready: put there before the read
            const Staged& x = ram[(size_t) k];
            uint8_t* to = staging_ + ((size_t) (u % stage_rings_) * stage_n_ + x.k) * slot;
            ++ro_copies_;
            if (x.batch) {
                batch_dst_.push_back(to);
                batch_src_.push_back(x.host);
                batch_len_.push_back(x.bytes);
            } else {
                cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, st);
            }
        }
        flush_copies(cudaMemcpyHostToDevice, st);
        if (u + 1 == first_unit_[(size_t) l + 1]) {
            if (cudaEventRecord(idle_ev_[0], st) == cudaSuccess) idle_from_ = l;
            stage_ahead(l + 1, rows, st);
        }
        expert_products(g, eb_, up, dn, route_act_, rows, card_ids, rows, (int64_t) rows * g.n_used, out, st, tier->sparse_down(),
                        tier->fmt(l).down_sectors, nullptr, unit.e0, unit.e1);
    }
    for (Staged& x : ram) x.ready = false;   // the ring's slots are reused by later layers
    ++ro_layers_;
}

void PromptPath::cpu_wait() {
    if (!cpu_pending_) return;
    cpu_pending_ = false;
    try {
        cpu_fut_.get();
    } catch (const std::exception& e) {   // the read this batch belonged to has failed already
        basalt::log::warn("basalt mistral5", "prompt path: the CPU's experts of a failed read: %s", e.what());
    }
}

void PromptPath::cpu_merge(float* out, cudaStream_t st) {
    if (!cpu_pending_) return;
    cpu_pending_ = false;
    cpu_fut_.get();   // what the pool threw fails the read
    ro_cpu_ms_ += cpu_ms_;
    if (cpu_plan_ms_ > 0.5) cost_.scale = std::clamp(0.8 * cost_.scale + 0.2 * cpu_ms_ / cpu_plan_ms_, 0.2, 8.0);
    scatter_rows(cpu_out_, cpu_dst_, cpu_n_, m_.geo().n_latent, out, st);   // (the buffers wait for it: the next layer synchronizes first)
    cpu_n_ = 0;
}

}  // namespace basalt::models::mistral5
