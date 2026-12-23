# Reference: Spec decoding findings (2026-11-14)

## Measurements (nyx, Ultra 9 285H 6 P-cores, bonsai-2b-v2, KINDI_DEVICE=cpu)
- **Pass:** step 12.91–13.42 ms, step2 20.22–20.47 ms (1.52–1.57×). Snapshot 0.14–1.02 ms (serial 1.64). Rollback 1.56–1.65 ms. Gemv 12.91→18.60 ms (+5.69). §11 “13 ms orchestration / 2.19× / 3.13×” withdrawn (not reproduced).
- **Economics:** break-even p>0.52. Ceiling (1+p)/1.52 = 1.24× at p=0.88. E2E nyx pycode ~1.09× (median of 4 runs) at acc 0.74–0.79.
- **Acceptance (on-policy, `KINDI_SPEC_LOG`/mine, 6×48+96 offset 0):** pycode 169/273=0.619 (0.26–0.94), docs 233/297=0.785, goqa 244/301=0.811, prose 233/298=0.782. Prose offsets 2k–8k 0.79–0.92. Prose narrative accept.py spine-frac 0.5 (8×48+64): dynamic 210/397=0.529, prompts 3/5 at 0.348/0.341. Edit-reemit 194/285=0.681 (0.455–0.774).
- **Gate:** `KINDI_SPEC_GATE=0.55`, `KINDI_SPEC_GATE_N=32`, fallback to plain `step` (token-identical). Timed win not established.
- **Not run:** disciplined gate timing medians, true edit/re-emit trace, `kc_step4`, P2/astvalid screen, lyre/N100.

## Decisions
- Correctness = token-identical to plain greedy (step2 ref). Shorter CoT acceptable only with outcome/verifier ≥ baseline (paired), not PPL/length.
- Drafter reward = on-policy acceptance (exact). Big artifacts/logs outside repo.

## Gate timing probe (nyx, 2026-11-14, shared host)
Targeted sub-0.52 window: `scale-gate/prose.txt` offset 11176 (accept.py spine-frac 0.5 rest prompt 3), 1 prompt × 48+64, gate 0.55/32 tripped at 12/32 accepted (0.375). 4 runs, per-prompt ratios vs plain:
- gated: 1.023×, 0.802×, 1.255×, 0.994× (tok/s 28.36, 22.25, 30.36, 28.08)
- ungated: 1.176×, 1.047×, 1.184×, 0.901× (32.62, 29.03, 28.66, 25.44)
- plain: 27.73, 27.73, 24.19, 28.24 tok/s

**Conclusion:** timing inconclusive/noisy on this host at 64 generated tokens (high variance, arms cross); cannot prove or kill a speed win from these runs. Need longer runs, more prompts, or isolated host and median+CIs.

## Gate timing/behavior follow-up (nyx, 2026-11-14, 128 tok, shared host)
- **pycode off0 (high acceptance):** 60/63 drafted accepted (0.952), gate did not trip. 2 runs: gated 1.182×/1.133×, ungated 1.149×/1.089× vs plain (83.2/79.0 vs 70.4/69.7 tok/s). Small sample but consistent gain on a favorable window.
- **prose off11176 (consistently low early):** 12/32 accepted, gate tripped. 2 runs @128 tok: gated 0.898×/0.604×, ungated 0.768×/0.928× vs plain — noisy, no demonstrated win (shared-host variance).
- **prose off11560 (early-low, recovers):** mined 37/66 = **0.561** overall but gate tripped at **11/32** (0.344) — **early-trip false positive**: the first-N-drafts proxy can disable a request that is net-positive over the full continuation. 2 runs @128 tok: gated 0.900×/0.887×, ungated 0.872×/0.855× (worse than plain in these noisy runs).

**Design implication:** gate threshold/window (`KINDI_SPEC_GATE`, `KINDI_SPEC_GATE_N`) trades false positives (trip a recovering request) vs false negatives (ride a losing request). A single early checkpoint can misclassify non-stationary acceptance; consider a later re-enable check or sliding-window rate, but only if measured to help (token-identical, paired).
