# Active: Spec decoding + on-policy local domain set (2026-11-14)

## Goal
Make n-gram speculative decode faster (token-identical) and build an on-policy, outcome-gated local domain set (SteerDistill-informed) for shorter CoT and higher draft acceptance. “Better than sliced bread” = measured, paired wins: higher tok/s at zero answer drift and/or shorter traces with verified outcomes ≥ baseline.

## Current state (committed, pushed gitea HEAD `b5f1eef`)
- **Pass accounting:** step 12.9–13.4 ms, step2 20.2–20.5 ms (**1.52×**), break-even **p>0.52**, ceiling **(1+p)/1.52 = 1.24×@p=0.88**. Marginal token in fused pass 5.69 ms. (§11 “13 ms orchestration/2.19×” withdrawn.)
- **Acceptance (on-policy, step2-verified):** strongly window-dependent. Nyx mine (6×48+96, offset 0): pycode 169/273=0.619 (0.26–0.94), docs 233/297=0.785, goqa 244/301=0.811, prose@0 233/298=0.782. Prose narrative (spine-frac 0.5, accept.py 8×48+64) dynamic 210/397=0.529 with prompts 3/5 at 0.348/0.341. Prose offsets 2k–8k all 0.79–0.92. Edit/re-emit synthetic 194/285=0.681 (0.455–0.774).
- **Gate:** `KINDI_SPEC_GATE`/`KINDI_SPEC_GATE_N` in `cache.Runner` falls back to plain `step` when acceptance below floor (token-identical). Mechanism correct; **timed speed win not proven** (needs disciplined per-prompt-median A/B on a consistently sub-0.52 slice + pycode no-regress).
- **Logging/mining:** opt-in `KINDI_SPEC_LOG` JSONL per draft `{pos,tok,proposed,ref,accepted,...}`; `tools/specbench/mine.py`. Logs on nyx `~/specmine_*.jsonl` (outside repo).
- **Datasets:** manifest `docs/ONPOLICY-DATASETS-2026-11-14.md`. Exec-verified seed extracted to `B:/models/scratch/exec_traces_ok_6032.jsonl` (6032/8752 ok, exec fields). Fable 4665 (needs outcome label), Opus raw events (needs reconstruction+label), Qwen3.8 code 14k scored. No decontam/license audit.

## In progress / next experiments
- [~] Gate timing/behavior: pycode off0 (60/63=0.952) showed consistent gain 2 runs @128 tok (gated 1.13–1.18×, ungated 1.09–1.15×). Prose off11176 (12/32 trip) noisy/no win (gated 0.60–0.90×). Prose off11560 mined 37/66=0.561 overall but tripped at 11/32 — **early-trip false positive** (non-stationary acceptance). Speed win still not proven overall; gate policy (checkpoint/window/re-enable) is a measured design question.
- [ ] True edit/re-emit session trace (shared prefix, small diff, in-request reuse) and mine acceptance.
- [ ] Outcome-gated shorter-CoT pilot on `exec_traces_ok_6032`: fixed items + re-exec/status verifier, paired compare full vs shortened where outcome ≥ baseline.
- [ ] Expand draft-log mining by domain (narrative prose, Fable/Qwen3.8-sampled domains) to size learned-drafter headroom.

## Blockers / constraints
- nyx shared desktop (timing noise), no egress/NPU runtime; `~/kindi-intel` not a git repo (scp sync). lyre un-staged. No `kc_step4` (N>2). `kindi spec-check` not re-run post-logging-hook. `astvalid`/P2 screen not wired.
