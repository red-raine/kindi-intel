# Merge-and-refactor strategy (kindi fork, 2026-11-15)

This document aligns branch execution with the goal of **making future merges with upstream `ahtx/kindi` easier** while preserving fork capabilities (Intel CPU/AVX2 no-AVX-512, Windows/Linux, lossless/measurable import, MoE/prune/merge research, spec/paging experiments, gates/artifacts).

## 1. What makes upstream merges easier (and what does not)

**Helps merges**
- **Preserve upstream-compatible package/module names and public surfaces** (`kindi/`, CLI flags, pack formats, manifest keys) so upstream diffs apply to recognizable locations. Renaming `kindi` → something else, or mass-renaming files/folders/symbols, *increases* conflict surface and breaks every downstream script, import, and upstream hunk mapping.
- **Per-hunk, capability-preserving reconcile** (Phase 0): classify each upstream hunk as KEEP FORK / ADAPT / ADOPT / DEFER against fork dependencies (`Runner.spec_*`, spec-log/gating, fork pack/convert/CPU paths, research tools). Land small, verified slices.
- **Isolate fork/upstream-new behavior behind flags, optional imports, or additive modules** (examples already in-tree: `kindi/lookup.py` opt-in `KINDI_SPEC_NGRAM=lookup`, `kindi/moeplan.py` kept separate from fork `moe.py`, guarded `lightning_cli`/`nanbeige_cli` routes, cupy guards for CPU hosts). Prefer adapters/shims over in-place rewrites of hot shared files.
- **Keep provenance:** `docs/upstream-hunks/*`, inventory/triage/status docs, commit messages stating findings (not file lists), and `B:/models/scratch` for large artifacts.
- **Mechanical compatibility checks:** `python -m tools.selftest`, module `--selftest`, token-identical checks where required, paired 95% block-bootstrap CIs (same tokens/order, per-token Δ, token count & corpus stated).

**Hurts merges / prohibited by branch rules**
- Wholesale replacement of fork-critical modules (`spec.py`, `cpu.py`, `engine.py`, `convert.py`, `server.py`, `moe.py`) with upstream versions.
- Mass renames/erasure of "kindi" identifiers, packages, docs, or paths. (This fork *is* kindi; upstream is kindi; shared naming is the merge interface.)
- Full rewrites (e.g. "eliminate all Python" / rewrite the engine and toolchain in Rust/C) without incremental, behavior-preserving, measurable steps — this would destroy research/gates/pipelines, break upstream parity, and cannot be verified in one pass.
- Unmeasured performance/correctness claims; cross-corpus Δ comparisons; calling results "lossless" before P2 functional screen.

## 2. Recommended structure for merge-friendliness

| Area | Practice |
|---|---|
| `kindi/` core | Keep upstream module names; adapt internals per-hunk. Add fork-specific helpers as separate modules or clearly delimited functions; gate new runtime paths. |
| `tools/` | Keep fork gates/research tools intact (`expert_merge`, `specbench`, `moe_requant`, `funcscreen`/`astvalid`, `rotq`, `prepost`, etc.). Add new probes/tools alongside, not as replacements. |
| `docs/` | Maintain triage/inventory/status/experiment docs; record unrun checks and limitations. Upstream doc diffs: adopt additive/compatible updates, keep fork-specific docs. |
| Upstream intake | Stage upstream files first (as done for `mtp/dspine/moe_cpu/spm/lightning*/nanbeige*/cu` assets), map deps/symbols/flags, then wire selectively. |
| Config/flags | Prefer env/config flags for experimental paths (`KINDI_*`) so default behavior stays stable and comparable. |

## 3. Refactor policy (safe, incremental)

- **Python remains the orchestration/research/gate layer** for the foreseeable future: conversion, pack IO, experiments, selftests, CI/gates, and many engine entrypoints depend on it. Eliminating "unneeded" Python requires per-component proof of redundancy and a validated replacement — not a blanket rewrite.
- **C/CUDA**: appropriate for measured hot kernels, portable CPU kernels, and upstream-compatible CUDA/Tensor-Core paths (e.g. `kcpu.c`, `*.cu`), when built/guarded per platform and verified for bit-identical or explicitly-quantified behavior.
- **Rust**: consider only for narrowly-scoped, FFI-friendly components with clear ownership boundaries (e.g. standalone parsers, pack/index utilities, sandboxed tooling) *after* an interface/ABI plan and correctness/perf gates exist. Do not fork "the entire codebase" into Rust/C as a big-bang.
- **File-by-file optimization triage** (documentation-first): classify each module by role (hot decode kernel, IO/build, conversion, server/API, research/gate, data/asset) and propose C/Rust/Python-keep with rationale and measurement prerequisites — see `docs/wiki/codebase-inventory.md`. Implementation follows only with gates.

## 4. Merge execution checklist (Phase 0 → upstream parity where safe)

1. Maintain/refresh `docs/upstream-0.6-hunk-inventory.md` and per-file diffs.
2. For each core file: produce accept/adapt/reject matrix → apply minimal compatible slices → `py_compile`/targeted checks → `python -m tools.selftest`.
3. Preserve fork contracts: `Runner.spec_*` & spec-log/gating, fork pack/rope/convert semantics, CPU/Windows portability, `moe-check` vs `moeplan`.
4. Wire staged modules only when deps/hooks/flags are satisfied; default-off until token-identical/functional gates pass.
5. Record measurements with commit SHA, env, model/pack hashes, dataset/corpus, token counts, and paired 95% block-bootstrap CIs.
6. Commit by finding; push only when explicitly requested.

## 5. Current status snapshot (2026-11-15)
- Selftest baseline: **133 ok, 1 skipped, 0 failed** (last recorded run). Docs added: `docs/phase0-triage-and-experiment-plan-2026-11-15.md`, `docs/env-and-dataset-findings-2026-11-15.md`.
- Lyre (`zcoder@lyre`, N100 AVX2, Docker 29.6.2) reachable; `B:\datasets` inventoried for on-policy/spec candidates.
- Pending: cache hunk signoff, per-hunk matrices/patches for spec/cpu/engine/convert/server, staged-module wiring inventory, asset-backed token-identical/specbench/P2/OpenVINO/TokenSkipping experiments. No "lossless" claim before P2.
