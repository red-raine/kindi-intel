# Codebase wiki (kindi fork)

This wiki is documentation for **merge-friendly maintenance and targeted optimization planning** on the `kindi` fork. It does **not** authorize mass renames or whole-repo rewrites.

## Pages
- [`codebase-inventory.md`](codebase-inventory.md) — file-by-file/grouped inventory of `kindi/`, `tools/`, and `docs/` with component notes and C/Rust/Python triage guidance.
- [`../MERGE-AND-REFACTOR-STRATEGY.md`](../MERGE-AND-REFACTOR-STRATEGY.md) — how to make upstream merges easier (per-hunk, capability-preserving), refactor policy, and explicit non-goals.
- [`../phase0-triage-and-experiment-plan-2026-11-15.md`](../phase0-triage-and-experiment-plan-2026-11-15.md) — upstream 0.6 hunk triage matrices, staged-module wiring plan, and hypothesis→method→gate experiment plans.
- [`../env-and-dataset-findings-2026-11-15.md`](../env-and-dataset-findings-2026-11-15.md) — lyre (N100/Docker) and `B:\datasets` findings for on-policy/spec and CPU experiments.
- [`../phase0-execution-status-2026-11-15.md`](../phase0-execution-status-2026-11-15.md) — latest recorded execution/verification status and blockers.

## Principles
- Keep `kindi` package/module names and fork contracts stable (merge interface with upstream).
- Prefer flags/adapters/additive modules over wholesale replacement.
- Python for orchestration/gates/tooling; C/CUDA for measured kernel hot paths; Rust only for narrow, gated components with clear FFI boundaries — never a big-bang rewrite.
- Every performance/correctness claim requires measurement and stated gates (paired 95% block-bootstrap CI where applicable; token-identical for spec claims; P2 before "lossless").