// src/ngram/row_cache.hpp - the n-gram reader's cache of fetched rows (ple_reader.cpp).
#pragma once

#include "basalt/ngram/ple_reader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace basalt::ngram {
namespace {

constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;

/// Eight-way LRU. Each set keeps the most recent tag first. Slots never move.
struct RowCache {
    struct Entry { uint32_t row = EMPTY, slot = 0; };
    static constexpr size_t block_rows = 4096;
    std::vector<Entry> index;
    std::vector<std::unique_ptr<uint8_t[]>> blocks;
    size_t width = 0;

    uint64_t sets = 0;
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t rb = ROW_BYTES) {
        sets = rows / WAYS;
        used = 0;
        const size_t capacity = sets * WAYS;
        width = rb;
        index = std::vector<Entry>(capacity);
        blocks = decltype(blocks)((capacity + block_rows - 1) / block_rows);
    }
    uint8_t* address(uint32_t slot) {
        return blocks[slot / block_rows].get() + (slot % block_rows) * width;
    }
    // Only the index is eager. Allocate packed blocks as new slots fill, not one block per hash bucket.
    // A miss already has the bytes in the caller's buffer, so a failed allocation can skip caching.
    // All lookups and insertions hold the reader mutex.
    uint8_t* touch(uint32_t row, const uint8_t* src) {
        if (!sets) return nullptr;
        const uint64_t x = row * 0x9E3779B97F4A7C15ull;
        const size_t set = (x ^ (x >> 29)) % sets;
        Entry* first = index.data() + set * WAYS;
        size_t i = 0;
        while (i < WAYS && first[i].row != row && first[i].row != EMPTY) ++i;
        const bool hit = i < WAYS && first[i].row == row;
        if (i == WAYS) --i;
        uint32_t slot = first[i].slot;
        if (!hit) {
            if (!src) return nullptr;
            if (first[i].row == EMPTY) {
                slot = uint32_t(used);
                const size_t b = slot / block_rows;
                if (!blocks[b]) {
                    const size_t count = std::min(block_rows, index.size() - b * block_rows);
                    blocks[b].reset(new(std::nothrow) uint8_t[count * width]);
                    if (!blocks[b]) return nullptr;
                }
                ++used;
            }
            std::memcpy(address(slot), src, width);
        }
        for (; i; --i) first[i] = first[i - 1];
        first[0] = {row, slot};
        return address(slot);
    }
    const uint8_t* find(uint32_t row) { return touch(row, nullptr); }
    /// True when the row was not in the cache and now is.
    bool insert(uint32_t row, const uint8_t* bytes) { return find(row) == nullptr && touch(row, bytes) != nullptr; }
};

}  // namespace
}  // namespace basalt::ngram
