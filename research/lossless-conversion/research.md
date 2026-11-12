# Goal
Find minimal-compression configurations for kindi packs that are lossless-or-near-lossless
on paired NLL (held-out), funcscreen, and prepost outcomes vs source/baseline.

# Metric
Primary: paired_delta_nll (minimize; want CI overlapping 0 or <= tolerance).
Secondary: funcscreen_pass_rate (maximize), prepost_pass_rate/delta (maximize).
Evaluator: `python -m tools.autoresearch_eval --baseline <PACK|REF> --candidate <PACK> --corpus <FILE|DIR> [--tokens N] [--funcscreen-corpus ...] [--prepost-dataset data/prepost/prepost_1k.jsonl] [--json B:/models/scratch/<run>.json]`
Returns JSON: `{"pass": bool, "score": float, "delta_nll": float, "ci_lo": float, "ci_hi": float, "tokens": int, "items": int, "funcscreen": {...}|null, "prepost": {...}|null, "verdict": "gated|open|killed|not_run", "not_run": [...]}`

# Constraints
- Paired walk: same tokens/order/arms, per-token delta, 95% block-bootstrap CI (`tools.nll._bootstrap`/`bootstrap_ci`, `tools.expert_merge.prune.gate` semantics).
- Match quantization when comparing edited packs to sources.
- Don't compare deltas across corpora; always report token/item counts.
- "Lossless on likelihood over N tokens" only until functional screen (P2/funcscreen/prepost) supports stronger claim; never claim lossless from a mean.
- If CI covers zero, verdict stays open (not established). Report checks not run as limitations, never passes.
- Super-experts protected where applicable (`--protect-json`); respect branch rules in `AGENTS.md`/`masterplan.md`.
- Artifacts in `B:/models/scratch/`, not committed. Commit findings, not file lists.

# Search Space
- MoE: routed-calibration refit/distill (H1), mixed-precision sensitive budget at matched bytes (H2), progressive prune+per-stage recalibration with guards/saliency/entropy (H3).
- Dense: learned per-group scales/thresholds (H4), short gateable distillation recovery (H5).
- Start: `B:/models/packs/bonsai-2b-v2` (dense baseline; existing artifacts) then qwen3moe after non-floor control.

# Baselines / References
- bonsai-2b-v2: NLL 2.4871229/512 tokens (prior artifact `B:/models/packs/nll-bonsai-2b-v2.json`), funcscreen 21/40 (prior), prepost smoke 2/10 @10 items (format-sensitive; needs stable prompt/stop/template baseline).
- qwen3moe moeconv control: re-quant floor +7.3798 nats [6.6584,8.5821] @40, funcscreen 0/40 (not a faithful arm).

# History
- [init] Research project created. Next: wire `tools.autoresearch_eval`, establish stable paired bonsai pre/post baseline, then run smallest falsifiers for H4/H3 on dense.
