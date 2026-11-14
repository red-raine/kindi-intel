# Area: Speculative decoding (n-gram) — bonsai-2b-v2 CPU

## Status (2026-11-14)
- Token-identical speculative loop: `cache.Runner.spec_next` verifies via `engine.step2` greedy ref; n-gram drafter fed by accepted/generated tokens. `spec-check` green historically; logging hook added (env-gated).
- **Performance:** pass 1.52× a step on nyx (20.3 vs 13.1 ms). Break-even p>0.52, ceiling 1.24×@p=0.88. E2E ~1.09× on favorable pycode; acceptance/workload-dependent.
- **Acceptance gate:** trips after `KINDI_SPEC_GATE_N` drafts when accepted/drafted < `KINDI_SPEC_GATE` (default 0.55/32), falls back to plain `step` for rest of request. Timed win not yet established.
- **Drafter headroom:** static spine/longest-suffix gave ~+1% on measured windows; 4-gram context-local drafter already near its ceiling on some slices. Learned/on-policy drafter (trained on `KINDI_SPEC_LOG` records, Draft-OPD-style exact reward) is the plausible lever — must be measured per-domain and cannot beat 1.24× without `kc_step4`.

## Key numbers (paired/on-policy where noted)
- nyx probe: step 12.91–13.42 ms, step2 20.22–20.47, gemv share dominant.
- Acceptance varies 0.26–1.00 by window/corpus; narrative prose can sit ~0.34–0.53 per window.

## Open
- Disciplined gate timing (per-prompt medians, sub-0.52 + pycode no-regress).
- True edit/re-emit acceptance.
- `kc_step4` for N>2 to raise ceiling.
