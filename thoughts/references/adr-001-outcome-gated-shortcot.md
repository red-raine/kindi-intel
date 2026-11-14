# ADR-001: Outcome-gated shorter CoT and on-policy draft mining

## Status
Accepted (working, 2026-11-14)

## Context
Spec acceptance is below break-even on some windows (0.26–0.53 observed) and CoT traces vary in length/quality. PPL/length are not acceptance tests for answers or for spec speed.

## Decision
- Treat **shorter CoT** as valid only when a fixed, paired **outcome/functional verifier** shows final answer quality ≥ baseline (exec pass, status match, or `astvalid`/P2 once wired). Never accept by length or perplexity.
- Treat **draft improvement** as higher token-identical acceptance measured on-policy against `step2` greedy ref (`KINDI_SPEC_LOG`), at zero answer drift. Mine per-domain; select/train drafters on exact accept/reject.

## Consequences
- (+) Prevents “shorter but wrong” and “faster but divergent” regressions.
- (+) Makes `execution_traces` (6032 ok exec outcomes) an immediate seed.
- (-) Requires verifiers/reconstruction for Fable/Opus; decontam needed.
- (-) n-gram ceiling (~1.24× at 1.52× pass) bounds gains without `kc_step4`.
