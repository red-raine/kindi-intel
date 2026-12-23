# Upstream 0.6 core reconcile plan (capability-preserving)

- Upstream: `dce89df` (Kindi 0.6.0), fork baseline: `c434627` (+ local merge work). Inventory: `docs/upstream-0.6-hunk-inventory.md` (280 files / 467 hunks), diffs in `docs/upstream-hunks/`.
- Policy: preserve fork research/gate/pipeline capabilities (MoE prune/merge/gates, paging/pcodes, spec-log/speccheck/specbench, moeconv/packio/rope/archs/refit/gsq tooling, lossless-import work) while integrating upstream fixes/features **selectively**. No wholesale replacement of files whose upstream form drops fork behavior. Per-hunk decisions evidence-based; **P2 functional screen required before any “lossless” claim** (perplexity is not acceptance).

## Status snapshot (verified, compile/selftest/import-level)
- `python -m tools.selftest`: **125 ok, 1 skipped, 0 failed** after cache/server/config/convert-compat/hostram/docs fixes (re-run pending after staging container/spm/moe_cpu and container portability patch).
- Merged/adapted: `kindi/cache.py` (upstream turn-save/Turns/session/boundary/enforce integrated; fork `Runner.spec_*`/spec-log API preserved), `kindi/server.py` (minimal `session` + `turn_end` wiring), `kindi/config.py` (additive defaults/keys/types), `kindi/convert.py` (guarded optional `lightning_cli`/`nanbeige_cli` routing only), `kindi/hostram.py` (upstream cross-platform `total/available`).
- Staged upstream modules (new files, integration pending): `kindi/moe_cpu.py`, `kindi/moe_cpu.c`, `kindi/spm.py`, `kindi/container.py` (patched for Windows portability: optional `fcntl`/`msvcrt` locking).
- Not run/claimed: CUDA/model execution, token-identical spec/paging proofs, specbench/on-policy acceptance-latency, paired 95% block-bootstrap CI, P2 functional screen, nyx/lyre N100 docker runs.

## Core file decisions (priority queue)

### 1) `kindi/cache.py` (17 hunks) — ADAPT, audit-close
- **Upstream intent:** `Turns` disk persistence, pinned ckpt helpers, `_set_host/_host_rows/_dir_bytes`, fingerprint/enforce/victim/drop/park/session/prepare resume, `turn_end`; upstream drops fork spec methods.
- **Decision:** keep merged upstream behavior **and** fork `spec_begin/spec_next/spec_stop/_spec_log_write/_check_gate`. Audit vs `docs/upstream-hunks/kindi_cache.py.diff`: session timing, boundary/save conditions, turn capture/wait, fingerprint parity, spec-log compatibility (`kindi/server.py`, `kindi/speccheck.py`, `tools/specbench/*`). Token-identical/contract checks required for speculative flows.

### 2) `kindi/spec.py` (34 hunks) — SELECTIVE ADAPT, module-gated
- **Upstream intent:** major rewrite (MTP/dspine/Pascal/HP/auto thresholds, kernels/layouts/graphs; unconditional `cupy`; depends on `mtp.py`, `dspine.py`, changed `tc/chunk` APIs).
- **Decision:** do **not** wholesale-apply. Preserve fork base + `KINDI_SPEC_NGRAM=lookup` opt-in and CPU-safe imports. Adopt only compatible, independent hunks (import safety, additive config/thresholds, proven bugfixes). Port `mtp`/`dspine` deps before enabling those paths. Gate by token-identical then paired acceptance/latency (CI, token counts/corpus).

### 3) `kindi/cpu.py` (4 hunks) — KEEP FORK
- **Upstream intent:** large simplification removing topology threading, pack/layout/byte validation, `packio/rope/cbuild`, MoE paging/pcodes staging, KV quant tiers/probe, `feed_emb/step_emb/embed_row`, `step2/rollback/snap`, `Ngram/generate_spec`, extensive selftest.
- **Decision:** reject destructive hunks; preserve fork APIs/behavior critical for Intel AVX2/DDR4, paging/pcodes, spec, and gates. Cherry-pick only isolated, proven-safe fixes with targeted verification.

### 4) `kindi/engine.py` (9 hunks) — SELECTIVE ADAPT
- **Upstream intent:** pack_format/loader/upload/rope/kernel/plan-engine changes; removes `packio/rope` manifest-scaling integration.
- **Decision:** preserve pack_format2, manifest rope scaling (`kindi.rope`), and loader semantics for existing packs/pipeline. Adopt only compatible isolated improvements; verify against fork pack behavior.

### 5) `kindi/convert.py` (6 hunks) — KEEP FORK pipeline
- **Upstream intent:** simplified pack_format1 + qwen35/gemma4/lightning/nanbeige; drops fork pack_format2/dscale, pcodes, rope overrides, Q1/qwen3 profiles, catalog/moeconv, paircodes/scheme.
- **Decision:** preserve fork conversion pipeline (lossless/pcodes/rope/multi-arch). Additive guarded backend routing only (done partially). Any future backend integration must keep outputs/gates measurable and paired.

### 6) `kindi/server.py` (remaining 17 hunks) — INCREMENTAL ADAPT
- **Upstream intent:** ContextOverflow/400, dry-run, tokenize/detokenize, keepalive/progress, scheduler/priority/background, nanbeige/lightning, API changes.
- **Decision:** continue low-coupling additive merges; defer high-coupling scheduler/RLock/background refactors until cache/spec contracts audited. Preserve fork spec/tooling behavior.

### 7) `kindi/moe.py` (1 hunk) — KEEP FORK
- **Upstream intent:** replaces `moe-check` with policy/planner module.
- **Decision:** no replacement; use `kindi/moeplan.py` for upstream planner needs.

## Module port inventory (guidance)
- **Upstream-only, staged:** `moe_cpu.py/c`, `spm.py`, `container.py` (portable patch applied).
- **Upstream-only, pending (selected):** `mtp.py`, `dspine.py/.cu`, `lightning*`, `nanbeige*`, `nbq*`, `dsv41*`, `moe_cpu` wiring deps, `tcp.cu/tcl.cu/f16p.cu`, reference/experts jsons.
- **Fork-only, preserve:** `archs`, `moeconv`, `packio`, `quant`, `refit`, `gsq`, `rco`, `recipes`, `rope`, `speccheck`, `synthpack`, `tiers`, `moeplan`, research/gate tools.
- **Strategy:** port independent modules first; wire behind flags/backends with shims; keep existing CPU/MoE/spec paths intact.

## Measurement/gating plan (pending assets/access)
- Token-identical first for speculative/cache/lookup/paging changes; then paired runs (same tokens/order/corpus, per-token Δ, 95% block bootstrap, token counts stated). No cross-corpus Δ comparison.
- P2 functional screen before “lossless”. Spec acceptance/latency via specbench/on-policy (`B:\datasets`); Intel CPU perf on AVX2/no-AVX512; nyx/lyre N100 in docker when available.
- Open goals to gate empirically: 80% n-gram spec success, OpenVINO GenAI on i9 Ultra (not model runner), TokenSkipping independent evaluation, fix identified running experiments.

## Next execution
1. Re-run `python -m tools.selftest` to confirm staged modules/patches keep baseline green.
2. Close `kindi/cache.py` hunk audit + spec-contract validation.
3. Selective `spec.py` compatible merges; plan/port `mtp`/`dspine` deps.
4. Portable-only audits for `cpu.py`/`engine.py`; incremental `server.py` additions.
5. Continue module ports/wiring and, when assets exist, gated paired experiments.
