// src/models/qwen4exp/serve/tiers_free.cpp - the slots the adaptive tier's rounds of one window run over (tiers.cpp): each pool of
// slots keeps a few free, so an incoming expert's copy needs no slot whose expert is still in use.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "engine.hpp"

namespace basalt::models::qwen4exp::serve {

// The most swaps a round ranks.
size_t Engine::round_cap() const {
    const size_t base = (size_t) o.adapt_swaps;
    return xq_free_want_ > 0 ? std::max<size_t>(base, (size_t) xq_free_want_) : xq_saturated ? base * (size_t) kSatBoost : base;
}

// Whether rounds run over free slots, and how many slots of each pool they keep free.
void Engine::free_rounds_init() {
    xq_free_want_ = 0;
    const int want = (int) basalt::core::exp_flag("swap_free", 3 * o.adapt_swaps);   // --exp swap_free=0: rounds of three windows
    const int pools = xq_across ? 1 : xq_pools;
    if (want <= 0 || pools < 1 || pools > 127 || multi_gpu || peer.valid() || !xpeers.empty() || !stages.empty() || srcp != &src ||
        !src.complement_ready() || !src.complement_pinned() || xcache.slots() < 32 * want)
        return;
    xq_slot_pool_.assign((size_t) xcache.full_slots(), -1);
    xq_slot_backed_.assign((size_t) xcache.full_slots(), 1);
    std::vector<int64_t> held((size_t) pools, 0);
    for (size_t i = 0; i < host_res.size(); ++i)
        if (host_res[i] >= 0) {
            const int p = xq_pool((int64_t) i / g.n_expert);
            xq_slot_pool_[(size_t) host_res[i]] = (int8_t) p;
            xq_slot_backed_[(size_t) host_res[i]] = src.has_resident((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            ++held[(size_t) p];
        }
    if (cudaStreamCreateWithFlags(&xq_out_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&xq_out_ev_, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    int64_t all = 0;
    for (const int64_t h : held) all += h;
    if (all <= 0) return;
    xq_pool_quota_.assign((size_t) pools, 0);
    for (size_t p = 0; p < held.size(); ++p) xq_pool_quota_[p] = held[p] > 0 ? (int32_t) std::max<int64_t>(1, (held[p] * want + all / 2) / all) : 0;
    xq_free_want_ = want;
    basalt::log::info("basalt serve", "adaptive tier: rounds of one window over %d free slots", want);
}

// Finds the free slots, and takes more from the least used experts that have a RAM copy where a pool is short of them (the
// table only: their bytes stay in RAM).  False when this round cannot run over them: a prompt read holds a part of the cache.
bool Engine::free_slots() {
    if (xq_free_want_ <= 0) return false;
    for (const PfPart& p : pf_parts)
        if (p.lent_chunk > 0 || !p.lent.empty()) return false;
    const int64_t slots = std::min<int64_t>(xcache.slots(), (int64_t) xq_slot_pool_.size());
    std::vector<uint8_t> taken((size_t) slots, 0);
    for (const int32_t s : host_res)
        if (s >= 0 && s < slots) taken[(size_t) s] = 1;
    for (const auto& e : loan_return_.state.entries)   // slots a prompt gave back whose experts are still on their way
        if (e.second >= 0 && e.second < slots) taken[(size_t) e.second] = 1;
    xq_free_.resize(xq_pool_quota_.size());
    for (auto& f : xq_free_) f.clear();
    for (int64_t s = slots; s-- > 0;)
        if (!taken[(size_t) s] && xq_slot_pool_[(size_t) s] >= 0) xq_free_[(size_t) xq_slot_pool_[(size_t) s]].push_back((int32_t) s);
    bool more = false;
    for (size_t p = 0; p < xq_free_.size(); ++p) more |= (int64_t) xq_free_[p].size() < xq_pool_quota_[p];
    if (!more) return true;
    const auto& reserved = loan_return_.state.protected_experts;
    std::vector<std::vector<std::pair<float, int32_t>>> cold(xq_free_.size());
    for (int32_t i = 0; i < (int32_t) host_res.size(); ++i) {
        const int64_t l = i / g.n_expert;
        const size_t p = (size_t) xq_pool(l);
        if (host_res[(size_t) i] < 0 || (int64_t) xq_free_[p].size() >= xq_pool_quota_[p] || (!reserved.empty() && reserved[(size_t) i]) ||
            !src.has_resident(l, i % g.n_expert)) continue;
        cold[p].emplace_back(drive.d.usage[(size_t) i], i);
    }
    for (size_t p = 0; p < cold.size(); ++p) {
        const size_t n = std::min(cold[p].size(), (size_t) std::max<int64_t>(0, xq_pool_quota_[p] - (int64_t) xq_free_[p].size()));
        std::partial_sort(cold[p].begin(), cold[p].begin() + (ptrdiff_t) n, cold[p].end());
        for (size_t k = 0; k < n; ++k) {
            int32_t& home = host_res[(size_t) cold[p][k].second];
            xq_free_[p].push_back(home);
            home = basalt::core::kNotResident;
        }
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
