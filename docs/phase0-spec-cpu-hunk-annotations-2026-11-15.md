# Phase 0 — `@@`-level annotations: `kindi/spec.py` (41) & `kindi/cpu.py` (9)

**Date:** 2026-11-15  
**Inputs:** `docs/upstream-hunks/kindi_spec.py.diff`, `docs/upstream-hunks/kindi_cpu.py.diff` (vs upstream/main context in this fork)  
**Related:** `docs/phase0-core-hunk-matrices-2026-11-15.md`, `docs/cache-hunk-signoff-2026-11-15.md`, `docs/speculative-drafter-ecosystem-research-2026-11-15.md`, fork rules in `AGENTS.md`

## Method / limits
- Hunk headers and changed-line signatures extracted programmatically from the diff files (41 + 9 `@@` blocks). This is a **triage/intent** annotation, not a proof of semantic safety.
- **No upstream hunks applied.** Any future ADAPT must be implemented as a narrow, audited patch on fork code with module selftests and `python -m tools.selftest` + relevant gates before commit.
- Fork invariants prioritized: `Runner.spec_*` / session/turn semantics, spec-log/gating behavior, token-identical speculative claims, `moe-check`/pack contracts, cupy/CUDA guards and CPU-only viability, `kindi/lookup.py` opt-in, and existing perf/paging/memory behavior on AVX2/DDR4.

## Decision summary

| File | Hunks | Default | Rationale |
|---|---:|---|---|
| `kindi/spec.py` | 41 | **REJECT/DEFER (keep fork)** | Upstream rewrites speculative/TC/MTP/DSpine/FD/layout/lane/head paths end-to-end (imports, kernels, tuning, plans, reserve/build/run/commit, auto-spec, MTP head wiring, Draft2B/stream/install). High coupling to fork-only APIs and token-identical/gating contracts; staged fork `mtp/dspine/lookup` semantics differ. Safe only as isolated ideas behind flags after compatibility design. |
| `kindi/cpu.py` | 9 | **REJECT/DEFER (keep fork)** | Upstream collapses/replaces large portions of the fork CPU engine (ctypes structures, memory/paging/prefetch, scratch/stream views, step/generate internals, sampling/logit paths). Conflicts with fork kcpu/AVX2/paging/memory work and engine ABI expectations. |

**ADAPT policy (both files):** permit only a *concrete, isolated* change that (a) preserves all fork contracts above, (b) is independently justified (bugfix/perf with measurement), (c) is CPU-safe / properly guarded, and (d) passes targeted + full gates. None identified as safe-to-apply from headers alone.

---

## `kindi/spec.py` — 41 hunks

| # | Hunk | Decision | Category / notes |
|---:|---|---|---|
| 1 | `@@ -1,4 +1,5 @@` | **REJECT/DEFER** | Module header/docstring/import surface; upstream reframes TC/Pascal/dp4a intent — keep fork semantics. |
| 2 | `@@ -30,15 +31,14 @@ import re` | **REJECT/DEFER** | Import reshuffle (cupy/mtp etc.); must not break fork CPU/optional-GPU guards or module boundaries. |
| 3 | `@@ -46,9 +46,34 @@ TMAX = ...` | **REJECT/DEFER** | Kernel/name/config constant expansion (TC/FD/graphs/layout knobs); changes tuning/search space and defaults. |
| 4 | `@@ -99,9 +124,33 @@ _TCF_HIP = (` | **REJECT/DEFER** | FD/TC/HIP-related helpers/config; GPU-path behavior, default-off but coupled. |
| 5 | `@@ -109,7 +158,33 @@ class SpecKernels(object):` | **REJECT/DEFER** | Kernel selection/init (FD split, drafting/TC conditions); core perf/correctness path. |
| 6 | `@@ -124,15 +199,20 @@ class SpecKernels(object):` | **REJECT/DEFER** | Kernel registration/variants (lane/warp/grouped ops); ABI/tuning sensitive. |
| 7 | `@@ -238,7 +318,7 @@ class Replay(object):` | **REJECT/DEFER** | HIP/graph guard change; touches replay/capture conditions. |
| 8 | `@@ -246,19 +326,37 @@ ...` | **REJECT/DEFER** | tc_lane/layout selection and state; affects plan/kernels/bit-exactness assumptions. |
| 9 | `@@ -266,14 +364,44 @@ def repack(s, log):` | **REJECT/DEFER** | Weight/layout repack paths (e.g. W5/lane formats); format compatibility risk. |
| 10 | `@@ -286,15 +414,22 @@ def tune(s, R, C, rowpar=None):` | **REJECT/DEFER** | Tuning heuristics/cache keys (SM-count/card-specific); perf-only but behavior-affecting. |
| 11 | `@@ -311,7 +446,7 @@ def tune(s, R, C, rowpar=None):` | **REJECT/DEFER** | Kernel launch/tune parameters; perf/correctness envelope. |
| 12 | `@@ -337,11 +472,14 @@ def tune3(s, Rs, C):` | **REJECT/DEFER** | mv3 tuning rules (card/model-size specific). |
| 13 | `@@ -353,7 +491,7 @@ def tune3(s, Rs, C):` | **REJECT/DEFER** | mv3 launch args/tuning. |
| 14 | `@@ -382,8 +520,20 @@ def mv3_args(ws, ys, Rs, NU, XQ, XS, XA, T):` | **REJECT/DEFER** | Buffer/layout arg packing for multi-token passes. |
| 15 | `@@ -399,10 +549,16 @@ def reserve(eng):` | **REJECT/DEFER** | Scratch/buffer reservation (TQ/HP/int8 rows, FEAT/DSpine hooks implied); memory layout contract. |
| 16 | `@@ -422,14 +578,15 @@ def reserve(eng):` | **REJECT/DEFER** | Plan/tune setup during reserve; coupled to lane/split choices. |
| 17 | `@@ -445,6 +602,15 @@ def build_plan(s, T, head, wb, aout=None, tokp=None):` | **REJECT/DEFER** | Plan build inputs/flags (HP/TQ/token counts). |
| 18 | `@@ -454,15 +620,36 @@ def build_plan(s, T, head, wb, aout=None, tokp=None):` | **REJECT/DEFER** | Plan construction branches (lane/fold/NG/NU). |
| 19 | `@@ -470,25 +657,61 @@ def build_plan(s, T, head, wb, aout=None, tokp=None):` | **REJECT/DEFER** | Large plan-generation expansion (fold/attn/product wiring). |
| 20 | `@@ -502,8 +725,14 @@ def build_plan(s, T, head, wb, aout=None, tokp=None):` | **REJECT/DEFER** | Attention/fold kernels and splits (fsplit/qa). |
| 21 | `@@ -559,15 +788,25 @@ def build_plan(s, T, head, wb, aout=None, tokp=None):` | **REJECT/DEFER** | Fold/output/product steps in plan. |
| 22 | `@@ -586,6 +825,12 @@ def build_plan(s, T, head, wb, aout=None, tokp=None):` | **REJECT/DEFER** | FEAT capture / DSpine-related layer outputs; couples to staged drafter. |
| 23 | `@@ -636,15 +881,16 @@ def build_commit(s):` | **REJECT/DEFER** | Commit/plan finalization across cards. |
| 24 | `@@ -661,9 +907,16 @@ def run(eng, toks, pos, head):` | **REJECT/DEFER** | Run path and per-card setup; core execution. |
| 25 | `@@ -678,6 +931,9 @@ def _hist_set(self, pos, toks):` | **REJECT/DEFER** | History/rewind interactions with drafter context (DSpine). |
| 26 | `@@ -830,18 +1086,29 @@ def tc_step(self, tok, pos):` | **REJECT/DEFER** | Spec/auto/MTP stepping policy; directly affects acceptance/gating/token flow. |
| 27 | `@@ -859,8 +1126,12 @@ def tc_step(self, tok, pos):` | **REJECT/DEFER** | Accepted-row/feature ingest to drafter. |
| 28 | `@@ -876,8 +1147,9 @@ def tc_step(self, tok, pos):` | **REJECT/DEFER** | Best-token/MTP state transitions. |
| 29 | `@@ -889,12 +1161,27 @@ def tc_step(self, tok, pos):` | **REJECT/DEFER** | MTP gap/step coordination. |
| 30 | `@@ -902,18 +1189,42 @@ def tc_feed_batch(self, toks, pos):` | **REJECT/DEFER** | `spec_begin`/mode/auto/gating entry; must preserve fork `Runner.spec_*` contract. |
| 31 | `@@ -937,15 +1248,27 @@ def tc_ylog(self):` | **REJECT/DEFER** | ylog/best/output plumbing. |
| 32 | `@@ -969,20 +1292,7 @@ def _dist(self, row, best):` | **REJECT/DEFER** | Distribution/sampling internals; token-identical/spec-accept semantics sensitive. |
| 33 | `@@ -1009,13 +1319,36 @@ def spec_accept(dists, d, rng):` | **REJECT/DEFER** | Argmax/accept/dist helpers; verification/acceptance behavior. |
| 34 | `@@ -1083,6 +1416,8 @@ def generate_spec(eng, ids, n, k=None, drafter=None, stats=None):` | **REJECT/DEFER** | Generate loop + drafter feature ingest. |
| 35 | `@@ -1137,6 +1472,9 @@ class Draft2B(object):` | **REJECT/DEFER** | Draft model/head fields (MTP/b2 modes). |
| 36 | `@@ -1195,15 +1533,35 @@ class Draft2B(object):` | **REJECT/DEFER** | Draft stepping strategy (head-extended/B2). |
| 37 | `@@ -1218,7 +1576,7 @@ def load_stream(self):` | **REJECT/DEFER** | Stream/cache keying and load; pack identity/compatibility. |
| 38 | `@@ -1281,9 +1639,10 @@ def install(log=print):` | **REJECT/DEFER** | Install-time capability detection and path selection (tied head, TC/stream). |
| 39 | `@@ -1304,9 +1663,9 @@ def install(log=print):` | **REJECT/DEFER** | Conditions enabling TC/stream/drafter install. |
| 40 | `@@ -1322,6 +1681,15 @@ def install(log=print):` | **REJECT/DEFER** | Draft-head/MTP wiring from env/config. |
| 41 | `@@ -1346,21 +1714,45 @@ def install(log=print):` | **REJECT/DEFER** | Mode selection (spec/mtp/auto) and head env handling; must align with fork lookup/mtp/staged modules. |

**Notes:** any upstream idea (e.g. narrower FD heuristics, safer env parsing, observability hooks) may be reconsidered later as a **fresh, minimal ADAPT** with explicit parity tests; do not port by hunk-merge.

---

## `kindi/cpu.py` — 9 hunks

| # | Hunk | Decision | Category / notes |
|---:|---|---|---|
| 1 | `@@ -2,15 +2,10 @@` | **REJECT/DEFER** | Header/threading/policy text changes; fork documents different threading/paging expectations. |
| 2 | `@@ -18,284 +13,33 @@ import time` | **REJECT/DEFER** | Large import/ctypes/build/ABI surface reduction; threatens kcpu/cbuild/packio/rope integration as used by fork. |
| 3 | `@@ -303,33 +47,21 @@ class Model(ctypes.Structure):` | **REJECT/DEFER** | Core `Model` ctypes layout/fields rewritten; ABI mismatch risk with fork native lib and paging/scratch. |
| 4 | `@@ -360,75 +92,13 @@ def _p(a, t=PF):` | **REJECT/DEFER** | Engine init/memory mapping/model construction simplified; removes fork behaviors. |
| 5 | `@@ -441,28 +111,21 @@ class Engine(object):` | **REJECT/DEFER** | Mat/tensor/view setup changes. |
| 6 | `@@ -473,84 +136,21 @@ class Engine(object):` | **REJECT/DEFER** | KV/cache/token-major view and layer wiring changes. |
| 7 | `@@ -562,202 +162,40 @@ class Engine(object):` | **REJECT/DEFER** | Major step/generation/compute path rewrite; fork perf/memory/prefetch logic at risk. |
| 8 | `@@ -768,199 +206,6 @@ class Engine(object):` | **REJECT/DEFER** | Embedding/logits/generation helpers removed or collapsed. |
| 9 | `@@ -971,188 +216,3 @@ class Engine(object):` | **REJECT/DEFER** | Tail APIs/helpers removed; downstream callers/fork features may depend on them. |

**Notes:** CPU path is central to Intel AVX2 goals; treat upstream as reference only. Any borrow must be re-expressed against fork’s kcpu/paging/scratch model and measured.

---

## Follow-on actions (Phase 0 continuation)
- [ ] If a specific upstream fix is suspected valuable, open a **single-issue ADAPT note** (hunk #, intent, fork conflict, test/gate) before touching code.
- [ ] Produce `@@`-level annotations for `kindi/convert.py` and `kindi/server.py` (next highest ADAPT candidates per core matrix).
- [ ] Inventory staged/unwired assets (`mtp/dspine/moe_cpu/spm` + CUDA extras) with dependency/flag/wiring/default-off checklist.
- [ ] Draft on-policy specbench/eval protocol and lyre docker-only harness template (record env/commit/model hash/token counts/CI).

*This document does not claim correctness, performance, or merge safety for any upstream hunk.*
