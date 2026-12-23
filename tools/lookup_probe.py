#!/usr/bin/env python3
"""Probe: compare local NgramDraft-like suffix lookup vs upstream-style Lookup policy.

Research/prototyping artifact (not a paired model gate, not a perf claim). It compares
proposal behavior on synthetic repetition traces to inform spec/ngram integration.

Usage:
  python3 tools/lookup_probe.py
"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, ".")
from kindi.lookup import Lookup


class NgramDraftMini:
    """Mirror of kindi.spec.NgramDraft propose/push/reset (logic only)."""

    def __init__(self, nmax=4, nmin=1):
        self.nmax, self.nmin = nmax, nmin
        self.idx = {}
        self.h = []

    def reset(self, hist):
        self.idx, self.h = {}, []
        for t in hist:
            self.push(t)

    def truncate(self, L):
        del self.h[L:]

    def push(self, t):
        h = self.h
        h.append(t)
        L = len(h)
        for n in range(self.nmin, self.nmax + 1):
            if L - 1 - n >= 0:
                self.idx[tuple(h[L - 1 - n:L - 1])] = L - 1

    def propose(self, k):
        h = self.h
        for n in range(self.nmax, self.nmin - 1, -1):
            if len(h) < n:
                continue
            pat = tuple(h[-n:])
            if -1 in pat:
                continue
            j = self.idx.get(pat)
            if j is not None and j < len(h) and j >= n and tuple(h[j - n:j]) == pat:
                if -1 in h[j:j + k]:
                    return []
                return [t for t in h[j:j + k] if t >= 0][:k]
        return []


def run_trace(seq, k=4, prefix_n=6):
    nd = NgramDraftMini(nmax=4, nmin=1)
    lk = Lookup(nmin=2, nmax=4)
    nd.reset(seq[:prefix_n])
    for t in seq[:prefix_n]:
        lk.add(t)
    nd_props, lk_props, lk_lens = [], [], []
    for t in seq[prefix_n:]:
        nd_props.append(tuple(nd.propose(k)))
        lk_lens.append(lk.length(k))
        lk_props.append(tuple(lk.draft(k)))
        nd.push(t)
        lk.add(t)
    return {
        "trace_len": len(seq),
        "steps": len(nd_props),
        "nd_nonempty": sum(1 for x in nd_props if x),
        "lk_nonempty": sum(1 for x in lk_props if x),
        "lk_len_hist": {str(i): lk_lens.count(i) for i in sorted(set(lk_lens))},
        "samples": [
            {"i": i, "nd": list(nd_props[i]), "lk": list(lk_props[i]), "lk_len": lk_lens[i]}
            for i in [0, 5, 10, 15, 20, 25]
            if i < len(nd_props)
        ],
    }


def main():
    seq = list(range(20)) + list(range(10, 18)) + list(range(20, 30)) + list(range(22, 28)) + list(range(30, 40))
    out = run_trace(seq, k=4)
    print(json.dumps(out, sort_keys=True))
    assert out["steps"] == len(seq) - 6
    print("lookup_probe: ok (policy probe, not a model gate)")


if __name__ == "__main__":
    main()
