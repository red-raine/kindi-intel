# Staged / unwired assets inventory (spec/MTP/MoE/CPU)

**Date:** 2026-11-15  
**Scope:** fork-present modules/hooks relevant to speculative decoding, MTP/DSpine drafting, MoE CPU paths, and SPM — planning & verification checklist. **No runtime validation performed.**

## Summary

| Asset | Status (fork) | Default | Primary flags / entry points | Key deps / coupling | Verification needed before enabling/claiming |
|---|---|---|---|---|---|
| `kindi/lookup.py` | Present, opt-in | Off unless selected | `KINDI_SPEC_NGRAM=lookup` (see `kindi/spec.py`); `NgramDraft`-compatible API | `kindi/spec.py` integration, prompt/history/tokenizer parity, cache/session resets | Token-identical vs plain path; acceptance/tok-s on on-policy corpora with paired 95% block-bootstrap CI; no cross-corpus Δ |
| `kindi/mtp.py` (`MTPHead`, `MTPDraft`) | Present, staged | Off (env-gated) | `KINDI_MTP_HEAD`, `KINDI_SPEC_DRAFT_HEAD` wiring in `kindi/spec.py` install paths | Target head/pack format, feature tensors (`FEAT`), TC/GPU paths, target model compatibility | Load/shape parity, token-identical verification (greedy), acceptance by domain, perf vs baseline; confirm CPU/AVX2 viability or explicitly GPU-only |
| `kindi/dspine.py` (`DSpine`) | Present, staged | Off (env-gated) | `KINDI_DSPINE` (pack/model path) per `kindi/spec.py` | Target hidden features/layout, draft pack format, memory/ctx, ingest on accepted rows | Correctness/token-identical when used as proposer+verifier flow, memory/latency overhead, compatibility with fork engine/plans |
| `kindi/moe_cpu.py` | Present (module) | Off/unwired by default (verify call sites) | To be confirmed via code search/wiring | CPU kernels (`kcpu`/`cpu.py`), MoE routing/pack layout, memory bandwidth | Functional parity vs existing MoE path on fixtures, `moe-check`/gates, paired likelihood/perf on supported packs |
| `kindi/spm.py` | Present (module) | Off/unwired by default (verify) | To be confirmed | Tokenizer/pack/runtime integration points | Unit/self behavior, integration safety, no effect when disabled |
| `kindi/spec.py` ngram/draft paths | Present (core) | Mode/env-dependent | `KINDI_SPEC` (`0|ngram|draft2b|mtp|auto`), `KINDI_SPEC_PACK`, `KINDI_SPEC_NGRAM`, thresholds | `Runner.spec_*`, sampling, KV/session/cache, TC/CPU execution | **Token-identical** spec claims; spec-log/acceptance metrics; per-domain paired eval |

## Evidence (local grep, 2026-11-15)
- `kindi/spec.py` contains: `lookup` opt-in (`KINDI_SPEC_NGRAM=lookup`), `mtp`/`dspine` imports/ingest/install hooks, `KINDI_SPEC` modes including `ngram|draft2b|mtp|auto`, env hooks `KINDI_MTP_HEAD`, `KINDI_SPEC_DRAFT_HEAD`, `KINDI_DSPINE`.
- `kindi/config.py` exposes related knobs (e.g. `lookup`, `mtp_head`) — defaults/semantics must be treated as fork-specific until validated.
- Modules exist on disk: `kindi/mtp.py`, `kindi/dspine.py`, `kindi/moe_cpu.py`, `kindi/spm.py`.

## Wiring / dependency checklist (to complete before experiments)

1. **Call-site audit:** for each module, confirm all importers and runtime guards (env/config), and ensure **disabled == no behavior change**.
2. **Pack/format compatibility:** identify required head/drafter/feature formats; reject/flag external artifacts not matching fork ABI (see Bonsai DSpark/MTP format coupling).
3. **CPU-first path:** determine which assets require CUDA/TC vs run on CPU/AVX2; default experiments on this branch should prefer CPU-safe paths.
4. **Session/cache/rewind correctness:** verify draft state reset on truncate/rewind/cancel and interaction with fork session/turn APIs.
5. **Observability:** ensure spec-log/acceptance/reject reasons/draft length can be recorded for protocol-compliant evals.

## Gated activation plan (scientific)
- **Stage A (no new deps):** ngram/prompt-lookup (`KINDI_SPEC_NGRAM=lookup`) with fixed config — establish token-identical + paired throughput/acceptance baseline per domain.
- **Stage B (adaptive, same path):** sweep `n`/`max`/`min`/gates using rolling acceptance; select by paired CI on target corpus, not global means.
- **Stage C (staged learned heads):** `mtp`/`dspine` only with compatible, verified head/pack + feature parity; compare to best Stage B on identical workloads.
- **Stage D (external drafters):** e.g. Qwen/QwQ per-target drafter only after format/runtime/tokenizer parity audit and on-policy harness.

## Risks
- Token non-identity or subtle sampling divergence under spec/verification bugs.
- Overhead dominating on CPU (draft/verification cost > saved target steps).
- Hidden CUDA/cupy assumptions in staged paths.
- External artifacts (license/provenance/target mismatch) contaminating conclusions.

*Inventory reflects repository state and grep signals; wiring completeness not asserted.*
