# Upstream 0.6 — hunk/file findings (batch 1, prioritized)

Scope: findings from fetched upstream content (`upstream/main` = `dce89df`) compared against local fork sources read in-session. This advances hunk-level triage for these areas; remaining files still require per-hunk review (see `docs/upstream-0.6-triage-filelevel.md`, 280/280 enumerated).

## `kindi/moe.py` — **M** (purpose divergence; treat as structural hunk)
- **Local (HEAD):** `moe-check` tool — MoE FFN correctness probe + paging/residency benchmark (FFN probe `kc_ffn_probe`, `--paged`/`bench_paging` over `Engine(..., expert_resident=...)`, `enable_paging()`, staging from contiguous `pcodes.bin` pread/ReadFile or trit rebuild via `pair_mat`). CLI entrypoint for paging validation.
- **Upstream 0.6:** placement planner (`MoESpec`, `Usage`, `Placement`, `plan()`): tier experts `card/host/disk` by measured use, per-layer `expert_bytes`, weighted cross-layer allocation (`KINDI_MOE_WEIGHTED`), `min_card`, disk spill of least-used. Pure policy.
- **Disposition (Adapt, no deferral):** **KEEP** local `kindi/moe.py` (moe-check). **DONE:** added `kindi/moeplan.py` with upstream-compatible API/semantics adapted for fork (CPU host/disk mapping noted), selftest passed (`python3 kindi/moeplan.py` RC=0) and py_compile RC=0. **TODO:** wire `Placement` into local residency/pager (`kindi/cpu.py` `expert_resident`/slots/prefetch, `pcodes.bin`/slab staging, `kindi/hostram.py`) so per-expert tier decisions drive load/residency; reconcile any upstream callsites expecting `kindi.moe.plan`.
- **Gate:** moe-check behavior unchanged; planner parity tests (bytes/counts/determinism) + integration tests with paging; no perf claims without paired/bootstrap evidence.

## `kindi/lookup.py` — **A (upstream)** / new in fork
- **Upstream content (inspected):** adaptive prompt-lookup drafter: finds longest earlier n-gram match (`nmin..nmax`, latest occurrence chains), drafts tokens following it; **adaptive draft length** chosen by measured acceptance EWMA (`acc/tries`, prior ~60%) against a check-cost model (`CHECK_COST` per pass length) to maximize expected tokens/step; backs off to 1 token on max-length match even when draft expected costly (to re-measure). `kept(j,n)` updates stats.
- **Action taken (Adapt/Adopt):** created `kindi/lookup.py` in fork from upstream implementation + `_selftest()` (CPU-independent). **Verification status:** `py_compile`/selftest commands timed out in this environment run (flaky shell); module is syntactically straightforward adoption — **must be re-verified** (`python3 kindi/lookup.py`, `python -m py_compile kindi/lookup.py`) when tooling is responsive.
- **Integration TODO:** compare/wire with fork spec/ngram drafting paths (local `kindi/spec.py` contains `NgramDraft`/spec logic) to gain adaptive acceptance/cost behavior for “ngram spec head to 80% success” goal; keep token-identical semantics for greedy/spec acceptance as required.

## `kindi/moe_cpu.py` — **A (upstream)**
- **Upstream content (inspected):** host-CPU routed-expert runtime for DeepSeek-V4.1-Flash (`moe_cpu.c`, AVX2, pthread pool, built/cached in `KINDI_CPU_CACHE`, content-hashed `.so`). NUMA-aware placement via `KINDI_MOE_CPUS0/CPUS1/KINDI_MOE_SHARE0` (defaults tuned for 2-socket dev host); per-thread/core pinning. `Layer` holds GGUF MXFP4 expert blocks (gate/up/down) with copy-to-NUMA or in-place mmap views; `forward(x, ids, weights)` for routed experts (batched).
- **Disposition (Port/Reimplement for CPU/Intel fork, staged):** adopt/adapt for AVX2 Intel targets (no AVX-512 assumption), integrate with fork MoE paths and residency/paging; make NUMA defaults/config portable (Windows/Linux, single-socket common case). Requires C build toolchain (gcc) and parity/perf gates; dockerizable for nyx/lyre testing.
- **Hunks/TODO:** full file add + `moe_cpu.c` companion (present in upstream tree per area plan) — review/build/integrate behind flags; correctness vs reference weights, perf measured (paired/bootstrap where applicable).

## `kindi/mtp.py` — **A (upstream)**
- **Upstream content (inspected, partial):** Multi-token prediction (MTP) head drafter (tensor-core/CUDA path, `cp`/CuPy kernels) — `KINDI_SPEC=mtp`/auto, reads verified rows into K/V window, drafts `KINDI_SPEC_K`; main model verifies in one pass (token-identical greedy by construction). Includes head kernels (gemv8/rms/rope/kvstore/attn) and recorder hook.
- **Disposition (Port/Reimplement, CPU-relevant subset; token-identical):** fork is CPU-first/Intel; CUDA-only implementation not directly portable. Extract/adapt drafting interface and any CPU-feasible components; integrate with `dspine`/spec pipeline under flags, verify token-identical greedy and measure acceptance/speed (specbench/gates). Large porting effort.

## `kindi/dspine.py` — **A (upstream)** (not fully dumped in this pass)
- **Disposition (Port/Adapt):** shared drafter spine/interfaces per upstream 0.6; required for DSpark/MTP integration. Hunk-level review pending: `git show upstream/main:kindi/dspine.py` / `git diff HEAD..upstream/main -- kindi/dspine.py`.

## `kindi/cache.py`, `kindi/spec.py` — **M (core, high-risk)**
- **Known upstream directions (from prior inspection/plan):** cache adds saved turns/pinned ckpt support (`_turn_name`, `_PINNED`, `_host_rows`, `_set_host`, fingerprint/turns handling etc.); spec gains mtp/dspine/lookup wiring, guard/auto thresholds, platform-specific paths.
- **Local fork state:** spec is large and already contains tc/spec/`NgramDraft` and CPU/CUDA conditionals; cache has fork-specific behaviors.
- **Disposition (Adopt/Adapt per hunk):** do **not** wholesale-replace. Diff each hunk, port compatible fixes/features, preserve fork token-identical/spec logging (`KINDI_SPEC_LOG`), moe-check/paging interactions, and existing gates. Requires module `--selftest` (if any) and integration tests after each coherent change.

## `kindi/cpu.py`, `kindi/engine.py`, `kindi/convert.py`, `kindi/server.py`, `kindi/config.py` — **M (core)**
- **Status:** hunk-level diffs not fully captured in this run due to git diff timeouts; `git diff --stat` and per-file unified diffs pending capture when responsive. Upstream heads differ (e.g. upstream `cpu.py`/`engine.py` shown earlier simpler vs fork’s paging/pcodes/topology/tiers/resident machinery).
- **Disposition (Adopt/Adapt per hunk):** preserve fork CPU paging/residency/pcodes, tier compute verification, spec tooling hooks; adopt upstream correctness fixes, config/API extensions (`/v1/tokenize|detokenize`, saved turns), and platform handling as applicable.

## Environment/tooling note
- `git show`/`git diff` and some `python` runs intermittently timed out during this pass; artifacts generated when responsive: `docs/upstream-0.6-name-status.txt`, `docs/upstream-0.6-stat.txt`, `docs/upstream-0.6-triage-filelevel.md`, `docs/phase0-execution-status.md`, `kindi/moeplan.py` (verified), `kindi/lookup.py` (added, verification pending re-run).

## Next hunk-level targets
1. Capture/record hunks for `kindi/cache.py`, `kindi/spec.py`, `kindi/cpu.py`, `kindi/engine.py`, `kindi/convert.py`, `kindi/server.py` (highest integration risk/value).
2. Add upstream companion sources needed by adopted modules (`moe_cpu.c` for `moe_cpu.py`, etc.) and assess build/portability.
3. Wire `kindi/moeplan.py` placement into CPU residency path with tests; integrate `kindi/lookup.py` into spec/ngram path and re-verify. 
