"""Shared mixture-of-experts placement planner (adapted from upstream ahtx/kindi 0.6.0).

Upstream placed this API in `kindi.moe` as `MoESpec`/`Usage`/`Placement`/`plan()` to assign each expert to a memory
tier (`card`, `host`, `disk`) by measured routing use and byte budgets. In this fork, `kindi.moe` is the MoE
correctness/paging check (`moe-check`), so the planner lives here as `kindi.moeplan` to avoid breaking existing imports.

The planner is pure policy (no device I/O) and is testable on CPU. Tier mapping for this fork:
- `card`: fastest tier (GPU/accelerator when present; optional). On CPU-only runs this may be empty.
- `host`: CPU RAM / resident tier.
- `disk`: cold tier (NVMe/mmap/whole-slab reads) when budgets force spill and `disk` placement is enabled.

Semantics follow upstream 0.6: per-layer `expert_bytes`, pick-count `Usage`, usage-weighted cross-layer card allocation
by default (`KINDI_MOE_WEIGHTED!=0` when counts exist), min per-layer card residency, and least-used experts spilled to
host/disk under budgets. Deterministic for fixed inputs/env.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Union

TIERS = ("card", "host", "disk")


class MoESpec(object):
    """layers: MoE layer indexes; n_exp experts/layer, n_used active/token.
    expert_bytes: bytes per expert (all matrices in engine format), uniform int or per-layer {layer: bytes}/list.
    """

    def __init__(self, layers, n_exp, n_used, expert_bytes, shared=False):
        self.layers = [int(x) for x in layers]
        self.n_exp = int(n_exp)
        self.n_used = int(n_used)
        if isinstance(expert_bytes, dict):
            self._eb = {int(k): int(v) for k, v in expert_bytes.items()}
        elif isinstance(expert_bytes, (list, tuple)):
            self._eb = {int(il): int(expert_bytes[i]) for i, il in enumerate(self.layers)} if len(expert_bytes) == len(self.layers) else {int(il): int(expert_bytes[int(il)]) for il in self.layers}
        else:
            self._eb = {int(il): int(expert_bytes) for il in self.layers}
        missing = [il for il in self.layers if il not in self._eb or self._eb[il] <= 0]
        self.shared = bool(shared)
        if not self.layers or self.n_used < 1 or self.n_used > self.n_exp or missing:
            raise ValueError("bad MoE spec: %d layers, %d of %d experts, no expert size for layers %s"
                             % (len(self.layers), self.n_used, self.n_exp, missing))
        self.expert_bytes = max(self._eb.values())

    def eb(self, il):
        return self._eb[int(il)]


class Usage(object):
    """Per-layer expert pick counts or fallback order (most-used first)."""

    def __init__(self, spec: MoESpec, counts=None, order=None, meta=None):
        self.spec = spec
        self.counts = {int(k): [float(c) for c in v] for k, v in (counts or {}).items()}
        self._order = {int(k): [int(e) for e in v] for k, v in (order or {}).items()}
        self.meta = dict(meta or {})

    @classmethod
    def load(cls, spec: MoESpec, path: Optional[str]):
        if not path or not os.path.exists(path):
            return cls(spec)
        with open(path) as f:
            d = json.load(f)
        return cls(spec, d.get("counts"), d.get("order"),
                   {k: v for k, v in d.items() if k not in ("counts", "order")})

    def save(self, path: str):
        d = dict(self.meta)
        d["order"] = {str(il): self.order(il) for il in self.spec.layers}
        if self.counts:
            d["counts"] = {str(il): [int(c) for c in self.counts[il]] for il in self.spec.layers if il in self.counts}
        with open(path, "w") as f:
            json.dump(d, f, separators=(",", ":"))

    def add(self, il, ids: Iterable[int]):
        c = self.counts.setdefault(int(il), [0.0] * self.spec.n_exp)
        for e in ids:
            c[int(e)] += 1

    def order(self, il):
        il = int(il)
        if il in self.counts:
            c = self.counts[il]
            return sorted(range(self.spec.n_exp), key=lambda e: (-c[e], e))
        if il in self._order:
            o = self._order[il]
            return o + [e for e in range(self.spec.n_exp) if e not in set(o)]
        return list(range(self.spec.n_exp))

    def has_counts(self):
        return all(il in self.counts and sum(self.counts[il]) > 0 for il in self.spec.layers)

    def share(self, il, experts):
        il = int(il)
        if il not in self.counts:
            return None
        c = self.counts[il]
        t = sum(c)
        return sum(c[e] for e in experts) / t if t else None


class Placement(object):
    """tier[il][e] in {card,host,disk}. `on(il,tier)` lists experts of that tier, most-used first."""

    def __init__(self, spec: MoESpec, usage: Usage, tier: Dict[int, List[str]]):
        self.spec, self.usage, self.tier = spec, usage, tier

    def on(self, il, tier_name: str):
        il = int(il)
        return [e for e in self.usage.order(il) if self.tier[il][e] == tier_name]

    def count(self, il, tier_name: str):
        il = int(il)
        return sum(1 for t in self.tier[il] if t == tier_name)

    def counts(self, tier_name: str):
        return {il: self.count(il, tier_name) for il in self.spec.layers}

    def served(self, tier_name: str):
        if not self.usage.has_counts():
            return None
        num = den = 0.0
        for il in self.spec.layers:
            c = self.usage.counts[il]
            num += sum(c[e] for e in range(self.spec.n_exp) if self.tier[il][e] == tier_name)
            den += sum(c)
        return num / den if den else None

    def describe(self):
        cc = self.counts("card")
        lo, hi = min(cc.values()), max(cc.values())
        s = "%d to %d of %d experts per layer on the card" % (lo, hi, self.spec.n_exp) if lo != hi else \
            "%d of %d experts per layer on the card" % (lo, self.spec.n_exp)
        f = self.served("card")
        if f is not None and lo < self.spec.n_exp:
            s += " (%.1f%% of the measured picks)" % (100 * f)
        return s


def plan(spec: MoESpec, usage: Usage, card_bytes: int, host_bytes: Optional[int] = None,
         min_card: Optional[int] = None, weighted: Optional[bool] = None) -> Placement:
    """Place experts into card/host/disk tiers by measured use and byte budgets.

    - card_bytes / host_bytes: budgets per tier (host_bytes None => unlimited host; remainder may go to disk).
    - min_card: minimum experts per layer on card (default n_used).
    - weighted: allocate card slots by measured use over all layers when counts exist (default unless KINDI_MOE_WEIGHTED==0).
    """
    L, n = spec.layers, spec.n_exp
    eb = spec.eb
    min_card = spec.n_used if min_card is None else int(min_card)
    if weighted is None:
        weighted = usage.has_counts() and os.environ.get("KINDI_MOE_WEIGHTED", "1") != "0"
    card_bytes = int(card_bytes)
    need = sum(min_card * eb(il) for il in L)
    if card_bytes < need:
        raise MemoryError("the card has %.2f GB for experts; %d layers need %d experts each (%.2f GB)"
                          % (card_bytes / 1e9, len(L), min_card, need / 1e9))
    tier = {il: ["host"] * n for il in L}
    orders = {il: usage.order(il) for il in L}
    if card_bytes >= sum(n * eb(il) for il in L):
        for il in L:
            tier[il] = ["card"] * n
    elif not weighted:
        per = sum(eb(il) for il in L)
        k = min(n, card_bytes // per) if per > 0 else 0
        for il in L:
            for e in orders[il][:k]:
                tier[il][e] = "card"
    else:
        take = {il: min_card for il in L}
        left = card_bytes - need
        tot = {il: sum(usage.counts.get(il, [0.0] * n)) or 1.0 for il in L}
        while True:
            best, gain = None, -1.0
            for il in L:
                if take[il] < n and eb(il) <= left:
                    c = usage.counts.get(il)
                    g = (c[orders[il][take[il]]] / tot[il] / eb(il)) if c else 0.0
                    if g > gain:
                        best, gain = il, g
            if best is None:
                break
            take[best] += 1
            left -= eb(best)
        for il in L:
            for e in orders[il][:take[il]]:
                tier[il][e] = "card"
    if host_bytes is not None:
        room = int(host_bytes)
        rest = sorted((((usage.counts[il][e] / (sum(usage.counts[il]) or 1.0)) if usage.has_counts() else 0.0), -il, -e)
                      for il in L for e in range(n) if tier[il][e] == "host")
        for _share, nil, ne in reversed(rest):
            il, e = -nil, -ne
            if eb(il) <= room:
                room -= eb(il)
            else:
                tier[il][e] = "disk"
    return Placement(spec, usage, tier)


def _selftest():
    # uniform bytes, all on card
    spec = MoESpec([0, 1], 4, 1, 10)
    u = Usage(spec, counts={0: [5, 1, 1, 1], 1: [1, 1, 5, 1]})
    p = plan(spec, u, card_bytes=80)
    assert all(p.count(il, "card") == 4 for il in spec.layers)
    # spill to disk by least-used when host budget tight
    spec2 = MoESpec([0], 4, 1, 10)
    u2 = Usage(spec2, counts={0: [10, 5, 1, 0]})
    p2 = plan(spec2, u2, card_bytes=10, host_bytes=20)  # 1 card, 2 host, 1 disk
    assert p2.count(0, "card") == 1 and p2.count(0, "host") == 2 and p2.count(0, "disk") == 1
    assert p2.tier[0][u2.order(0)[-1]] == "disk"
    # per-layer bytes respected in accounting
    spec3 = MoESpec([0, 1], 4, 1, {0: 10, 1: 20})
    u3 = Usage(spec3, counts={0: [4, 3, 2, 1], 1: [4, 3, 2, 1]})
    p3 = plan(spec3, u3, card_bytes=30)  # min 1 per layer = 30
    assert p3.count(0, "card") >= 1 and p3.count(1, "card") >= 1
    # deterministic
    p4 = plan(spec2, u2, card_bytes=10, host_bytes=20)
    assert p4.tier == p2.tier
    print("moeplan selftest: ok")


if __name__ == "__main__":
    _selftest()
