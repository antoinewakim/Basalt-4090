#!/usr/bin/env python3
"""Which experts a card should keep, tried off the card: replays a recording of a mixture-of-experts model's choices through cache policies.

    python tools/route_sim.py route_dump.bin --slots 5600 [--experts 512] [--layers 28] [--k 10]

The recording is `basalt serve ... --exp route_dump=1`'s (Mistral 5): for each decode window int32 rows, int32 rows kept, then int16
[layer][rows][k]. Reported for each policy: the share of a window's distinct experts found on the card, the misses a window (each is computed by
the CPU while the card waits) and the copies onto the card a window (3.2 MB each over PCIe).

A window's choices reach the policy once it is over, and its copies are in place for the window after the next, as in the engine.
"""
from __future__ import annotations

import argparse
import struct
from collections import defaultdict

import numpy as np

LAYER_WEIGHTS = [1.412, 1.412, 1.412, 1.265, 1.353, 1.294, 1.0, 0.971, 1.088, 0.824, 0.882, 0.824, 0.912, 0.853, 1.0, 0.735, 0.971, 0.794, 1.059, 1.0,
                 0.941, 0.735, 0.794, 0.794, 0.824, 0.824, 0.971, 1.059]     # models/mistral5/pack.hpp
LEND_WEIGHTS = [1.823, 1.84, 1.785, 1.468, 1.666, 1.47, 1.009, 0.906, 1.106, 0.606, 0.793, 0.705, 0.903, 0.746, 1.013, 0.489, 0.971, 0.646, 1.116, 1.012,
                0.864, 0.512, 0.608, 0.608, 0.657, 0.686, 0.871, 1.122]      # the shares in a long chat, whose caches take slots


def windows(path: str, layers: int, k: int):
    data = open(path, "rb").read()
    at, out = 0, []
    while at + 8 <= len(data):
        rows, kept = struct.unpack_from("<ii", data, at)
        at += 8
        n = layers * rows * k
        if at + 2 * n > len(data):
            break
        ids = np.frombuffer(data, np.int16, n, at).reshape(layers, rows, k)
        at += 2 * n
        out.append((kept, [np.unique(ids[l][ids[l] >= 0]) for l in range(layers)]))
    return out


LEND = False


class Policy:
    """Use counts that halve every `half` tokens pick the victim (the oldest among the least used); an expert comes in at its
    `admit`-th miss when it is used `margin` more than the victim. `shared`: one budget for all layers instead of a share each."""

    def __init__(self, name, layers, experts, slots, shared=False, half=256, admit=2, margin=2, per_window=10**9):
        self.name, self.L, self.E, self.shared, self.half, self.admit, self.margin, self.cap = name, layers, experts, shared, half, admit, margin, per_window
        table = LEND_WEIGHTS if LEND else LAYER_WEIGHTS
        w = np.array(table[:layers] if layers <= len(table) else [1.0] * layers)
        share = np.minimum(experts, np.floor(slots * w / w.sum())).astype(int)
        self.on = np.zeros((layers, experts), bool)
        for l in range(layers):
            self.on[l, : share[l]] = True
        self.use = np.zeros((layers, experts), np.float64)
        self.last = np.zeros((layers, experts), np.int64)
        self.miss = np.zeros((layers, experts), np.int16)
        self.queue: list[list[tuple[int, int, int, int]]] = [[], []]
        self.t = self.tok = 0
        self.stats = defaultdict(float)

    def window(self, kept, ids, count=True):
        for lo, eo, ln, en in self.queue.pop(0):
            self.on[lo, eo], self.on[ln, en] = False, True
        self.queue.append([])
        self.t += 1
        before = self.tok // self.half
        self.tok += max(kept, 1)
        if self.tok // self.half != before:
            self.use *= 0.5
        pending = {(l, e) for q in self.queue for _, _, l, e in q}
        leaving = {(l, e) for q in self.queue for l, e, _, _ in q}
        moved = 0
        for l, u in enumerate(ids):
            hit = self.on[l, u]
            if count:
                self.stats["look"] += len(u)
                self.stats["hit"] += int(hit.sum())
            self.use[l, u] += 1
            self.last[l, u] = self.t
        for l, u in enumerate(ids):
            for e in u[~self.on[l, u]]:
                e = int(e)
                self.miss[l, e] += 1
                if (l, e) in pending or self.miss[l, e] < self.admit or moved >= self.cap:
                    continue
                here = self.on if self.shared else None
                if self.shared:
                    score = np.where(here & (self.last < self.t), self.use + self.last * 1e-9, np.inf)
                    flat = int(score.argmin())
                    vl, ve = divmod(flat, self.E)
                    while (vl, ve) in leaving:
                        score[vl, ve] = np.inf
                        vl, ve = divmod(int(score.argmin()), self.E)
                    best = score[vl, ve]
                else:
                    score = np.where(self.on[l] & (self.last[l] < self.t), self.use[l] + self.last[l] * 1e-9, np.inf)
                    for a, b in leaving:
                        if a == l:
                            score[b] = np.inf
                    vl, ve = l, int(score.argmin())
                    best = score[ve]
                if not np.isfinite(best) or self.use[l, e] < int(best) + self.margin:
                    continue
                self.miss[l, e] = 0
                self.queue[-1].append((vl, ve, l, e))
                leaving.add((vl, ve))
                pending.add((l, e))
                moved += 1
        if count:
            self.stats["windows"] += 1
            self.stats["copies"] += moved


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--slots", type=int, required=True, help="experts the card holds, all layers together")
    p.add_argument("--experts", type=int, default=512)
    p.add_argument("--layers", type=int, default=28)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--warm", type=float, default=0.2, help="share of the recording that only warms the policies up")
    p.add_argument("--lend", action="store_true", help="the shares of a long chat")
    a = p.parse_args()
    global LEND
    LEND = a.lend
    ws = windows(a.file, a.layers, a.k)
    mk = lambda name, **kw: Policy(name, a.layers, a.experts, a.slots, **kw)  # noqa: E731
    ps = [mk("today: a share each"), mk("one budget for all layers", shared=True), mk("shared, slower forgetting", shared=True, half=1024),
          mk("shared, in at once", shared=True, admit=1, margin=1), mk("a share each, slower forgetting", half=1024), mk("a share each, in at once", admit=1, margin=1)]
    print(f"{len(ws)} windows, {sum(k for k, _ in ws)} tokens kept, {a.slots} slots of {a.layers * a.experts}")
    for q in ps:
        for i, (kept, ids) in enumerate(ws):
            q.window(kept, ids, i >= a.warm * len(ws))
        s = q.stats
        n = max(s["windows"], 1)
        print(f"  {q.name:34} found {s['hit'] / max(s['look'], 1):6.1%}   misses a window {(s['look'] - s['hit']) / n:6.1f}   copies a window {s['copies'] / n:5.1f}")


if __name__ == "__main__":
    main()
