// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::mistral5 {

namespace {
constexpr int kStopEvery = 4;   // blocks between looks for a stop inside a pass
}

// Up to `rows` rows at pos0 through the prompt path (tokens; the positions of `pictures`, sorted, take the pictures' rows on the
// host instead, their tokens all [IMG]), as many as a pass of its buffers holds, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::prefill_step(const int32_t* tokens, std::span<const model::PrefillImageSpan> pictures, int& rows, int left, int64_t pos0,
                           bool& windows, std::string& err) {
    const int E = g_.n_embd;
    const bool tail = rows <= chunk_from();
    if (!windows && !tail && !prompt_->begin(stream_, rows, left, windows, err)) return false;
    if (windows || tail) {
        prompt_->windows_ran();
        rows = std::min(kRows, rows);
        const float* embeds = nullptr;   // a window is all text or all of one picture
        for (const model::PrefillImageSpan& p : pictures) {
            if (p.pos + p.n_rows <= pos0) continue;
            if (p.pos <= pos0) embeds = p.rows + (size_t) (pos0 - p.pos) * E;
            rows = (int) std::min<int64_t>(rows, (p.pos <= pos0 ? p.pos + p.n_rows : p.pos) - pos0);
            break;
        }
        rows = mark_.window(pos0, rows);
        if (embeds && cudaMemcpyAsync(w_.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        return forward(embeds ? nullptr : tokens, rows, pos0, 0, embeds ? w_.hn : nullptr, err);
    }
    if (prompt_->sliced()) rows = left;   // its passes are planned over the whole read, not the chunks handed over at a time
    // a pass of S chunks of R rows, run block by block so that each layer's staged experts serve every chunk of it; a
    // chunk's rows, states and caches go as they would one chunk after the other
    const int R = prompt_->chunk_rows();
    // (a window-sized tail uses the window kernels; after slices, any rest that a read leaves to them)
    const int S = pass_chunks(rows, R, prompt_->pass_cap(), prompt_->tail_stream_rows(), prompt_->sliced() ? chunk_from() : kRows);
    rows = std::min(rows, S * R);
    const PromptPath::ReadWorkers workers(*prompt_);
    Work& w = prompt_->work();
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };
    struct MarkScope {
        int& rows;
        ~MarkScope() { rows = 0; }
    } mark_scope{mark_.rows};
    try {
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            prompt_->stage(tokens + (size_t) s * R, n_of(s), at(s), stream_);
            embed_streams(m_.embedding(), w.io, n_of(s), E, w.streams, stream_);
            for (const model::PrefillImageSpan& p : pictures) {
                const int64_t from = std::max(p.pos, at(s)), to = std::min<int64_t>(p.pos + p.n_rows, at(s) + n_of(s));
                if (from >= to) continue;
                const size_t row = (size_t) (from - at(s)), n = (size_t) (to - from);
                if (cudaMemcpyAsync(w.hn + row * E, p.rows + (size_t) (from - p.pos) * E, n * E * 4, cudaMemcpyHostToDevice, stream_) !=
                    cudaSuccess) {
                    err = "cannot copy the pictures' rows";
                    return false;
                }
                replicate_streams(w.hn + row * E, (int) n, E, w.streams + row * kStreams * E, stream_);
            }
        }
        prompt_->start(stream_);
        mark_.chunk(at(0), n_of(0));
        if (S == 1) body(w, rows, 0, keys_of(pos0 + rows - 1), false);
        bool stopped = false;
        for (int bi = 0; S > 1 && bi < (int) m_.blocks().size(); ++bi) {
            // The host runs well ahead of the card, so a stop is looked for every few blocks after the card has caught up
            // (it is idle for the time the next launches take). A stopped pass leaves the session stale, as a stop between
            // passes does: nothing continues from it.
            if (stop_ && *stop_ && bi > 0 && bi % kStopEvery == 0) {
                cudaStreamSynchronize(stream_);
                if ((*stop_)()) {
                    stopped = true;
                    break;
                }
            }
            const auto run = [&](int half) {
                for (int s = 0; s < S; ++s) {
                    prompt_->use(s);
                    prompt_->hold(s + 1 < S);
                    mark_.chunk(at(s), n_of(s));
                    body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi, 0, half);
                }
            };
            const BlockWeights& b = m_.blocks()[(size_t) bi];
            if (prompt_->sliced() && b.b.kind != Kind::Mlp && b.moe.layer >= 0) {
                run(1);
                prompt_->experts_pass(b.moe.layer, rows, stream_);
                run(2);
            } else {
                run(0);
            }
        }
        prompt_->hold(false);
        if (stopped) {
            cudaStreamSynchronize(stream_);
            prompt_->use(0);
            rows = 0;
            return true;
        }
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            const int n = n_of(s);
            const int64_t p0 = at(s);
            if (S > 1) {
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
            }
            if (!m_.mtp()) continue;
            mark_.chunk(p0, n);
            if (mark_.rows > 0)
                keep_marked(tap_, w.hn + (size_t) (mark_.rows - 1) * E, (size_t) E * 4);
            std::vector<int32_t> next((size_t) n);
            std::copy_n(tokens + (size_t) s * R, n, next.begin());
            if (p0 > 0 && mtp_next_ == p0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = p0 + n - 1;
        }
        prompt_->use(0);
    } catch (const std::exception& e) {
        prompt_->hold(false);
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode.
bool Session::prompt_end(std::string& err) { return m_.tp2() ? tp_prompt_->end(err) : prompt_->end(stream_, err); }

// The rows from which a read runs as a chunk rather than windows: a chunk copies in experts the card lacks before their
// products (every one of them in a long read or beside a second card), so with experts off the card from kCopiedFrom.
int Session::chunk_from() const {
    static const int kCopiedFrom = (int) core::exp_flag("chunk_from", 128);
    return m_.experts_off() ? kCopiedFrom : 2 * kRows;
}

// The bytes the expert copies a lend closed need to open again, before a read that runs as chunks: the server's idle
// conversations leave VRAM for them first (pool_yield_read). Otherwise the conversations a burst of requests left
// beside the card keep its room, and every later prompt reads in windows. 0 while a read holds the copies.
uint64_t Session::prompt_room_wanted(int64_t tokens) {
    if (m_.tp2()) return 0;   // the tensor pair's prompt borrows from its expert store as it begins
    if (tokens <= chunk_from() || prompt_->began()) return 0;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return m_.tier()->closed_wanted(free_b);
}

// Before a prompt's read: the chat's own cells have grown (ensured), or other programs hold more of the card than when the tier was
// sized. Below half its floor the tier gives slots back up to the floor (a later reclaim takes them again once there is room), or Windows would move memory the windows use to
// the host, where a wide window's scratch makes it five times as slow.
bool Session::yield_card(std::string& err) {
    core::ExpertTier* const tier = m_.tier();
    size_t free_b = 0, total_b = 0;
    if (!tier || !tier->partial_lend() || tier->lent_bytes() || prompt_->began()) return true;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    if (free_b >= tier->free_floor() / 2) return true;
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    if (tier->lend(0))
        basalt::log::info("basalt mistral5", "%llu MiB of the card left (a longer chat, or other programs): the tier gave slots back",
                          (unsigned long long) (free_b >> 20));
    if (tier->tier_failed()) {
        err = "could not move the expert copies";
        return false;
    }
    tier->settle();
    if (m_.experts()->prompt_begin(stream_, err) && cudaStreamSynchronize(stream_) == cudaSuccess) return true;
    if (err.empty()) err = "the session stream failed";
    return false;
}

// A prompt piece: passes of chunks (PromptPath::begin sizes them to the piece and the card's room), a short tail in
// windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    if (m_.tp2()) {
        if (!prefill_tp2(r, err)) return {model::Status::Error, "mistral5: " + err};
        return {};
    }
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = r.stop ? &r.stop : nullptr;
    struct MarkScope {
        PromptMark& mark;
        ~MarkScope() { mark.close(); }
    } mark_scope{mark_};
    mark_.open(r.pos, r.n_tokens, r.checkpoint ? r.checkpoint_at : -1);
    const auto take = [&](bool marked) {   // the state at the mark: kept by the pass that ran over it, or the state now
        core::RunningState st;
        running_view(st, marked);
        return r.checkpoint(mark_.take(), st, err);
    };
    if (!settle(r.pos, err) || !yield_card(err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    const std::span<const model::PrefillImageSpan> pictures(r.images, r.images ? (size_t) r.n_images : 0);
    std::vector<int32_t> mixed;   // the tokens with the pictures' rows as [IMG], whatever the request fills them with
    if (!pictures.empty()) {
        mixed.assign(r.tokens, r.tokens + r.n_tokens);
        for (const model::PrefillImageSpan& p : pictures) {
            if (!p.rows || p.n_rows < 1 || p.pos < r.pos || p.pos + p.n_rows > r.pos + r.n_tokens)
                return {model::Status::Error, "mistral5: a picture outside the tokens it is read with"};
            std::fill_n(mixed.begin() + (std::ptrdiff_t) (p.pos - r.pos), p.n_rows, g_.img_token);
        }
    }
    const int32_t* const tokens = mixed.empty() ? r.tokens : mixed.data();
    m_.draft_ctx(tokens, r.n_tokens, -1, stream_);   // the prompt's tokens the draft vocabulary lacks
    int done = 0;
    bool windows = false;
    // a short last piece past the window tail rides in the read's last pass as one more chunk (PromptPath::ride)
    const int last = r.n_tokens % PromptPath::kMaxChunk;
    prompt_->ride(r.n_tokens > last && last > chunk_from() && last <= PromptPath::kTailRides ? last : 0);
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        // the chunks left, spread evenly over the passes they need (7 chunks, 3 a pass: 3, 2, 2), so the last pass is not a lone
        // short tail that waits for a whole sweep of the staging
        const int left = r.n_tokens - t0;
        // Keep a short final read on the same window kernels as a single-chunk pass.
        const int tail = left % PromptPath::kMaxChunk;
        const int bulk = left > tail && tail <= chunk_from() ? left - tail : left;
        // the short last piece rides in the last pass, so it is not spread as a chunk of its own
        const int rem = bulk % PromptPath::kMaxChunk;
        const int ride = bulk > rem && rem > 0 && rem <= prompt_->tail_ride() ? rem : 0;
        const int chunks = (bulk - ride + PromptPath::kMaxChunk - 1) / PromptPath::kMaxChunk;
        const int passes_left = (chunks + prompt_->pass_limit() - 1) / prompt_->pass_limit();
        int n = std::min(bulk, (chunks + passes_left - 1) / passes_left * PromptPath::kMaxChunk + (passes_left == 1 ? ride : 0));
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (mark_.here(at) && !take(false)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(tokens + t0, pictures, n, bulk, at, windows, err)) return {model::Status::Error, "mistral5: " + err};
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        if (mark_.passed(at, n) && !take(true)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), tokens + t0, tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 / (64 * kRows) > (t0 - n) / (64 * kRows) || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) stale_ = false;
    return {};
}

constexpr uint64_t kImageSpare = 128ull << 20;   // lent beside the image encoder's buffers
constexpr int kImageLends = 4;

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    // the encoder's buffers: what the card has free above the tier's floor, else slots the tier lends (copies) or
    // grown ext slots it shrinks (homes) for the encode and restores after it (idea from #3055 by fortun8te)
    std::string err;
    core::ExpertTier* tier = m_.tier();
    const uint64_t room = enc.region_bytes();
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    const bool borrow = tier && free_b < tier->free_floor() + room;
    if (borrow) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (tier->partial_lend()) {
            // Other programs' share of the card moves by tens of MiB from one reading to the next: some spare, and again when they
            // took it meanwhile.
            for (int round = 0; round < kImageLends; ++round) {
                if (!tier->lend(room + kImageSpare)) break;
                tier->settle();
                if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess || free_b >= tier->free_floor() + room) break;
            }
            if (tier->tier_failed()) return {model::Status::Error, "mistral5: could not move the expert copies for the image encoder"};
        } else if (tier->main_card_homes() > 0) {
            tier->shrink();
        } else {
            tier->lend_all();
        }
        tier->settle();
        const auto status = core::gpu_mem_info(&free_b, &total_b);
        // half the floor is enough beside the encoder's buffers: they are gone before the next prompt
        if (status != cudaSuccess || free_b < tier->free_floor() / 2 + room) {
            if (status != cudaSuccess) (void) cudaGetLastError();
            if (!prompt_->restore_tier(stream_, err)) return {model::Status::Error, "mistral5: " + err};
            if (status != cudaSuccess) return {model::Status::Error, "mistral5: cannot query free memory for the image encoder"};
            return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                              " MiB, " + std::to_string(free_b >> 20) + " MiB free)"};
        }
    }
    grid = {};
    const bool encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, grid.w, grid.h, err);
    if (borrow) {
        std::string rerr;
        if (!prompt_->restore_tier(stream_, rerr)) return {model::Status::Error, "mistral5: " + rerr};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    return {};
}

// A picture's rows alone, read as a prompt with nothing else in it.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                          const model::PrefillCallbacks& callbacks) {
    if (m_.tp2()) return {model::Status::NotImplemented, "mistral5: --gpu-mode tensor reads no picture rows"};
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    const std::vector<int32_t> tokens((size_t) n_rows, g_.img_token);
    const model::PrefillImageSpan picture{pos, rows, n_rows, grid};
    model::PrefillRequest r;
    static_cast<model::PrefillCallbacks&>(r) = callbacks;
    r.tokens = tokens.data();
    r.n_tokens = n_rows;
    r.pos = pos;
    r.images = &picture;
    r.n_images = 1;
    return prefill_chunk(r);
}

}  // namespace basalt::models::mistral5
