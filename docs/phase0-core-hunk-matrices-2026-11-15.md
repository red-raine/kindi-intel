# Phase 0 core upstream-hunk matrices (2026-11-15, initial)

**Scope:** per-file accept/adapt/reject guidance for remaining core diffs vs fork contracts. Based on `docs/upstream-hunks/*.diff` hunk counts, prior triage (`docs/phase0-triage-and-experiment-plan-2026-11-15.md`, `docs/upstream-0.6-core-reconcile-plan.md`), and branch rules (`AGENTS.md`, `masterplan.md`). **No code applied in this step.**

**Global gates (apply to every adopted/adapted slice):**
- Preserve fork capability contracts (esp. `Runner.spec_*`/spec-log/gating/session/turn semantics in `cache.py`/`server.py`, `moe-check` behavior, CPU/pack correctness paths).
- Keep new upstream subsystems optional/flagged/default-off until wired and verified (mtp/dspine/spm/moe_cpu/CUDA assets, schedulers, layout changes).
- CPU/import safety: no unconditional `cupy`/CUDA init in CPU paths.
- After each slice: targeted `py_compile`/module selftests; before commit touching shared behavior run `python -m tools.selftest` and record result.
- Correctness claims: token-identical for spec/decoding-path claims; paired 95% block-bootstrap CI (same tokens/order, per-token Δ, token count/corpus stated) for perf/quality deltas; P2 before “lossless”.

## `kindi/cache.py` (17 hunks) — **provisional signed off**
- **Status:** intents largely adopted/adapted; **fork spec APIs retained** (upstream removal rejected). See `docs/cache-hunk-signoff-2026-11-15.md`.
- **Remaining:** runtime verification (token-identical reuse/spec, turn resume boundary, parking/refcount/session eviction, pinned-copy behavior on Windows/WDDM and CPU engine, `KINDI_SPEC_LOG`/gating).

## `kindi/spec.py` (41 hunks) — **high risk, no wholesale merge**
- **Observed themes (from diff):** API/contract reshaping, TC/pascal/layout/mtp/dspine/auto-spec integration, kernel/build/tuning path changes, and areas coupled to unconditional `cupy`/device assumptions in upstream form.
- **Decision:** **DEFER wholesale; KEEP FORK baseline.** Triage hunk-by-hunk into:
  - **REJECT:** hunks that remove/alter fork `SpecKernels`/Runner spec contract, drop cupy guards, force upstream auto-spec/layout/mtp coupling, or break token-identical verification hooks.
  - **ADAPT (candidate, isolated):** pure bugfix/clarity or measurement hooks that do not change decode semantics and preserve fork APIs/guards.
  - **DEFER:** TC/Pascal/mtp/dspine/plan-rewrite chunks until dependency modules are wired behind flags with parity gates.
- **Gates before any slice:** `python3 kindi/spec.py`/related selftests if present, `tools/specbench` logic unaffected, import-safe on CPU-only env, token-identical spec check on available pack.

## `kindi/cpu.py` (9 hunks) — **moderate/high risk**
- **Observed themes:** upstream simplifications/contract changes vs fork’s `kcpu.c` paging/engine behavior and perf-sensitive paths.
- **Decision:** **KEEP FORK by default; ADAPT selectively.** Accept only hunks with clear correctness/compat benefit and no regression to paging/memory/throughput invariants; reject structural rewrites that assume upstream C ABI/layout.
- **Gates:** module selftests, CPU import/run smoke, paired tok/s+correctness microbench on fixed prompt/pack when available (record env/threads/AVX2).

## `kindi/engine.py` (11 hunks) — **high risk**
- **Observed themes:** GPU scheduling/chunk/TC/cache integration shifts coupled to upstream kernels/state.
- **Decision:** **KEEP FORK; ADAPT minimal compatibility shims only.** Defer TC/chunk/scheduler rewrites until kernels and flags are validated on CUDA hardware.
- **Gates:** `py_compile`, existing engine tests/selftests, CUDA-only functional checks when hardware available.

## `kindi/convert.py` (10 hunks) — **high value, selective**
- **Observed themes:** import/catalog/layout/moeconv-related adjustments; fork already carries guarded `lightning_cli`/`nanbeige_cli` and research pipeline.
- **Decision:** **ADAPT additively.** Accept hunks that improve format detection/import compatibility without regressing fork quant/refit/pack invariants or removing fork-only paths; keep guarded CLI extras.
- **Gates:** conversion selftests, byte/manifest/paired likelihood checks on known fixtures (where assets exist), `python -m tools.selftest`.

## `kindi/server.py` (23 hunks) — **medium risk, integration-sensitive**
- **Observed themes:** request/session/scheduling/lock/turn-cache plumbing in upstream.
- **Decision:** **ADAPT incrementally.** Keep fork `session`+`turn_end` integration and spec/log behavior; defer scheduler/RLock/large concurrency refactors until correctness baselines and load characteristics are measured.
- **Gates:** server import/start smoke, API behavior checks, no regression to spec/log/session semantics.

## `kindi/moe.py` (1 hunk) — **fork contract critical**
- **Decision:** **KEEP FORK `moe-check`.** Upstream planner/`moeplan` stays additive (`kindi/moeplan.py`) and opt-in; do not replace semantics.
- **Gates:** `kindi/moeplan.py`/`kindi/moe.py` selftests, planner/check parity only where explicitly intended.

## Staged/unwired assets (separate track)
- `kindi/mtp.py`, `kindi/dspine.py`, `kindi/moe_cpu.py`, `kindi/spm.py`, CUDA files (`tcp.cu`,`tcl.cu`,`f16p.cu`,`nbq_mtp.cu`,`dspine.cu`), `mtp_heads.json`, `lightning_*`, `nanbeige_*`: **inventory symbols/imports/flags, keep default-off and CPU-import-safe, wire only behind verified gates**. No claim of functionality until executed.

## Suggested execution order (next)
1. Finish cache runtime-verification checklist items as assets allow (no code churn now; `selftest` already green).
2. Produce hunk-by-hunk annotation tables for `spec.py` and `cpu.py` (highest risk/value) with explicit REJECT/ADAPT/DEFER per `@@` block.
3. Land only **low-risk, guardable ADAPT** slices in `convert.py`/`server.py` with tests; avoid `spec/engine/cpu` structural edits without measurement.
4. Prepare reproducible experiment harnesses (dataset manifests, lyre Docker template, specbench/token-identical protocol) so future slices can be gated.
