# Phase 0 — `@@`-level annotations: `kindi/convert.py` (10) & `kindi/server.py` (23)

**Date:** 2026-11-15  
**Inputs:** `docs/upstream-hunks/kindi_convert.py.diff`, `docs/upstream-hunks/kindi_server.py.diff`  
**Related:** `docs/phase0-core-hunk-matrices-2026-11-15.md`, `docs/phase0-spec-cpu-hunk-annotations-2026-11-15.md`, fork lossless/pack/runner contracts

## Method / limits
- Headers + changed-line signatures extracted from diff files. **Intent triage only** — not semantic proof of safety. No upstream hunks applied.
- Fork invariants: pack format/manifest/index compatibility, `convert`/quant/refit/gsq/rco behavior, lossless-on-likelihood + P2 gating posture (no “lossless” without P2), `Runner.spec_*`/session/priority/streaming semantics, CPU-safe defaults, and `moe-check`/MoE/catalog paths where applicable.

## Summary

| File | Hunks | Default | Rationale |
|---|---:|---|---|
| `kindi/convert.py` | 10 | **REJECT/DEFER (keep fork)** | Upstream removes/rewrites fork-relevant pack/layout/hadamard/paircodes/rope/profile/metadata and conversion internals. High risk to import/quant/pack compatibility and to any lossless/verified pipeline claims. |
| `kindi/server.py` | 23 | **REJECT/DEFER default; ADAPT-candidate review per-hunk** | Mix of keepalive/SSE, request validation/check_prompt, scheduling/priority/locking, spec/runner integration, and error/stream handling. Some ideas (client keepalive, clearer validation, observability) may be **guardable ADAPTs** but only after audit against fork `Runner`/session/spec/priority semantics and with tests. |

---

## `kindi/convert.py` — 10 hunks

| # | Hunk | Decision | Category / notes |
|---:|---|---|---|
| 1 | `@@ -7,26 +7,8 @@ ...` | **REJECT/DEFER** | Docstring/pack-file description and layout assumptions changed; fork docs/format notes must match actual writer. |
| 2 | `@@ -34,11 +16,10 @@ import time` | **REJECT/DEFER** | Import/version/type-constant changes; may affect tensor/type handling. |
| 3 | `@@ -46,13 +27,7 @@ PROFILES = {` | **REJECT/DEFER** | Profile/format constants and arch/profile assumptions rewritten; impacts supported models/packs. |
| 4 | `@@ -71,18 +46,6 @@ def trits_from_raw(raw):` | **REJECT/DEFER** | Trit/quant decode helpers altered/removed; correctness-critical for ternary/quant paths. |
| 5 | `@@ -96,56 +59,6 @@ def selftest():` | **REJECT/DEFER** | Selftest/validation logic removed/changed; weakens or shifts local guarantees. |
| 6 | `@@ -158,73 +71,7 @@ def sha256(path, bufsize=1 << 22):` | **REJECT/DEFER** | Utility/conversion helper restructuring; may drop fork-needed behavior (hashing/metadata flow). |
| 7 | `@@ -245,106 +92,30 @@ def convert(..., paircodes=False, rope_factor=None, ro ...` | **REJECT/DEFER** | **High-risk core**: signature/options and conversion flow changed (paircodes/rope/hadamard/catalog-related paths). Must preserve fork import flags, manifests, and verified outputs. |
| 8 | `@@ -355,77 +126,37 @@ def convert...` | **REJECT/DEFER** | Manifest/index/offset writing and hadamard/sign/metadata fields; pack compatibility contract. |
| 9 | `@@ -439,9 +170,8 @@ def convert...` | **REJECT/DEFER** | File handle/finalization flow. |
| 10 | `@@ -450,33 +180,21 @@ def convert...` | **REJECT/DEFER** | Final manifest fields (vocab/context/dimensions/metadata); consumer compatibility (engine/moe/check tools). |

**Guardable ADAPT candidates:** none identified without deeper semantic diff against fork `convert.py`/`recipes.py`/`packio.py`. If considered: isolate (e.g. logging, explicit validation error) and gate with convert selftests + reproducible pack/hash/likelihood checks on fixtures (when available).

---

## `kindi/server.py` — 23 hunks

| # | Hunk | Decision | Category / notes |
|---:|---|---|---|
| 1 | `@@ -1,4 +1,4 @@` | **ADAPT-candidate (low risk, doc-only)** | Header/doc tweak; adopt only if it matches fork endpoints/behavior. |
| 2 | `@@ -18,6 +18,22 @@ from .sampling import Sampler` | **ADAPT-candidate (guarded)** | SSE keepalive/comment behavior while long prompt/read/queue wait — can improve client liveness; must not break streaming protocol, cancellation, or fork event formats. |
| 3 | `@@ -68,7 +84,18 @@ class Kindi(object):` | **DEFER/AUDIT** | Backend/model init branches (e.g. nanbeige/alt backends); must not regress fork engine selection or CPU paths. |
| 4 | `@@ -92,7 +119,7 @@ class Kindi(object):` | **ADAPT-candidate (audit)** | Lock type/discipline (`RLock` vs `Lock`) interacts with reentrant/background-run behavior noted in fork; preserve current concurrency contract unless proven safe. |
| 5 | `@@ -106,13 +133,20 @@ class Kindi(object):` | **DEFER** | Head selection/active-head logic; tied to fork fast/head behavior. |
| 6 | `@@ -137,7 +171,6 @@ class Kindi(object):` | **DEFER** | Config/head-cluster application. |
| 7 | `@@ -149,7 +182,9 @@ class Kindi(object):` | **ADAPT-candidate (audit)** | Prompt-length/context checks / `_kindi_check` handling; good if it aligns with fork `ContextOverflow`/validation semantics. |
| 8 | `@@ -268,12 +303,78 @@ class Kindi(object):` | **ADAPT-candidate (high value, high audit)** | `check_prompt`/pre-validation path without GPU/lock contention — can reduce queue/latency; must preserve exact tokenization/render parity, session/cache semantics, and error types. |
| 9 | `@@ -286,15 +387,14 @@ class Kindi(object):` | **DEFER/AUDIT** | Sampling/penalty parameter plumbing. |
| 10 | `@@ -305,7 +405,13 @@ class Kindi(object):` | **ADAPT-candidate (audit)** | Early return on `_kindi_check` / overflow handling. |
| 11 | `@@ -314,7 +420,8 @@ class Kindi(object):` | **DEFER** | Session/runner prepare and cache/session keying; fork session/turn invariants. |
| 12 | `@@ -325,12 +432,12 @@ class Kindi(object):` | **DEFER** | Repeat penalty/spec-path interaction (speculative paths and penalties). |
| 13 | `@@ -358,7 +465,9 @@ class Kindi(object):` | **DEFER** | Penalty window/recent-token computation. |
| 14 | `@@ -385,7 +494,7 @@ class Kindi(object):` | **DEFER** | `spec_next` vs `step` selection; core spec correctness/token flow. |
| 15 | `@@ -399,15 +508,14 @@ class Kindi(object):` | **DEFER** | Sampling/spec end/stats. |
| 16 | `@@ -440,6 +548,114 @@ class Kindi(object):` | **ADAPT-candidate (audit)** | Priority classes/scheduling helpers (`kindi_priority`/headers) — may improve fairness for background work but must not break existing priority behavior or starvation guarantees. |
| 17 | `@@ -490,20 +706,69 @@ def create_app(cfg, log=print):` | **ADAPT-candidate (audit)** | `/health` shape/progress fields; additive/compatible extensions preferred. |
| 18 | `@@ -514,6 +779,25 @@ def create_app(cfg, log=print):` | **ADAPT-candidate (audit)** | Counting/early validation before queue wait (avoids queued 400s) — aligns with good UX if parity-preserving. |
| 19 | `@@ -523,14 +807,24 @@ def create_app(cfg, log=print):` | **ADAPT-candidate (audit)** | Priority extraction and queue state tracking. |
| 20 | `@@ -561,13 +855,16 @@ def create_app(cfg, log=print):` | **ADAPT-candidate (guarded)** | SSE error framing/keepalive during waits. |
| 21 | `@@ -581,15 +878,16 @@ def create_app(cfg, log=print):` | **ADAPT-candidate (audit)** | Queue/future/keepalive loop structure. |
| 22 | `@@ -601,13 +899,65 @@ def create_app(cfg, log=print):` | **DEFER/AUDIT** | Generation pump/dispatch (prio, spec/runner calls, streaming). |
| 23 | `@@ -615,34 +965,18 @@ def create_app(cfg, log=print):` | **ADAPT-candidate (audit)** | Error mapping/response shaping. |

**Recommended ADAPT order (if pursued, one slice at a time, each gated):**
1. **SSE keepalive comments** during pre-generation waits/long prompt reads (hunks ~2,20,21) — purely transport-liveness, guard behind existing behavior/compat checks.
2. **Additive `/health` fields** (hunk ~17) — non-breaking.
3. **Early prompt validation/counting path** (hunks ~7,8,10,18) — only after proving token-count/parity and no session side effects; add/extend server/prompt tests.
4. **Priority/locking/scheduling** (4,16,19,22) — **defer** until full concurrency + runner contract review.

**Gates for any server ADAPT:** server/module tests if present, streaming/SSE behavior check, cancellation, session/turn correctness, and no regression to `Runner.spec_*`/spec-log paths; run `python -m tools.selftest` before commit.

*No upstream hunks applied.*
