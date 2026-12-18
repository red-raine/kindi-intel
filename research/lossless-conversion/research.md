# Goal
Find minimal-compression configurations for kindi packs that are lossless-or-near-lossless
on paired NLL (held-out), funcscreen, and prepost outcomes vs source/baseline, and ultimately produce a final model that is **measurably better than the original** (paired gains in quality/speed/bytes). All gates follow AGENTS.md/masterplan rules.

# Metrics
Primary: paired_delta_nll (minimize; want CI overlapping 0 or <= tolerance). Require 95% block-bootstrap CI (same tokens/order/arms).
Secondary: funcscreen_pass_rate (maximize), prepost_pass_rate/delta (maximize), tokens/s (measured), bytes/token/pack size (reported).
Evaluator: `python -m tools.autoresearch_eval --baseline <PACK|REF> --candidate <PACK> --corpus <FILE|DIR> [--tokens N] [--funcscreen-baseline/--funcscreen-candidate] [--prepost-baseline/--prepost-candidate] [--json B:/models/scratch/<run>.json]`
Verdicts: `gated|open|killed|not_run`. If CI covers zero → open. Secondary regressions → downgrade. Not-run recorded.

# Lab / Autoresearch
- Stack: mini-minion-0 (orchestrator), NanoResearch (hypotheses), jitral-scientest (gates), Mecha-Sharness (parallel/worktrees), model-zoo (distill/eval), autoresearch-skill (external loop). Gitea: http://192.168.8.217:3005/{antigravity-crystal-eyes/mini-minion-0, opencode/NanoResearch, opencode/Mecha-Sharness, opencode/model-zoo, opencode/jitral-scientest}
- Cluster: `sol` (Arc Pro B50, XPU/OpenVINO/NPU) for GPU-heavy, `nyx` CPU-only.
- Loop: hypothesize → implement (isolated worktree) → evaluate (mechanical gate) → keep/revert → log (research_log.md + autoresearch-results.tsv).
- RE track: use `leanrea`/learnrea to triage llama.cpp/airllm/colibri/strata, extract useful ideas, gate by evidence. See `research/AUTORESEARCH-LAB-2026.md`, `docs/REVERSE-ENGINEERING-RUNNERS.md`.

# Constraints
- Paired walk: same tokens/order/arms, per-token delta, 95% block-bootstrap CI.
- Match quantization when comparing edited packs to sources. Don't compare deltas across corpora; report tokens/items.
- "Lossless on likelihood over N tokens" until functional screen supports stronger claim.
- If CI covers zero → open/not established. Report checks not run as limitations.
- Super-experts protected where applicable. Artifacts in `B:/models/scratch/`, not committed. Commit findings.

# Hypotheses
- H1 (MoE faithfulness): routed-calibration refit/distill on qwen3moe to raise floor above naive ternary re-quant (+7.38 nats); enables meaningful P1/P3/P11/P12/P13. Needs route logs + domain-matched calibration (CoT traces preferred).
- H2 (Mixed precision / RCO/GSQ v2): sensitivity- and usage-budgeted mixed precision via `kindi.rco`/`kindi.gsq`; analyze existing RCO/GSQ plans/artifacts when available and synthesize improved plans (see `docs/ADVANCED-EXPERIMENTS-2026.md`).
- H3 (Progressive prune): staged prune (128→112→96→80→64) with P0 guards, saliency vs mass, per-layer budgets; gate each stage (`tools.progressive_prune.py`).
- H4 (Dense ternary recovery): calibration-aware scales (lsq/gsq), per-group search; avoid CAT-Q style mean-shift without pack support.
- H5 (Ternary-aware fine-tune/distill): short gateable distillation/recovery on GPU cluster (BitDistill/QAD-inspired) only if PTQ cannot reach target; CPU infeasible at scale. Explore DeepSpeed-MoE-NLG/Unsloth recipes on Colab/Paperspace/sol with provenance and decontam.
- H6 (Layerwise & residency policy): choose resident vs layerwise vs paged-expert by measured throughput/latency/faults on target hardware/storage; no correctness regressions.
- H7 (Importance-aware quant/residency): keep hot/important layers and MoE experts at higher precision or resident under budget (RCO + routing mass/saliency/super-expert + runtime stats), gated at equal/lower cost.
- H8 (Draft/ngram assists): model2vec-rs/tokenlearn/ngram2vec/TMAC-style n-gram priors for exact speculative drafts or routing hints (P7-adjacent). Token-identity required for decode-path use; kill if acceptance/cost negative.
- H9 (Dataset quality): SemHash dedup/near-duplicate filtering for calibration/distill/eval sets; accept only with leakage checks and downstream paired-gate improvement.

# Search Space
- MoE: assignment (keep/prune/absorb/residual per REAM/RAVE), router refit (P4), absorb+residual (P11/P13), hot-expert precision/residency
- Dense: group scales, rotations only if early-attention NLL shows interval (P10 parked), layerwise sensitivity budgets
- Inference: n-gram speculative (P7), verifier-gated selection (P9), paging/contiguous layouts (P6), bytes/packing (P5 measured/deferred), layerwise vs resident scheduling, KV-cache quantization for context/capacity (TurboQuant/QVAC-inspired, gated)
- Conversion: RCO/GSQ analyze-existing-then-improve pipeline, calibration-domain matching, provenance manifests
- Distill/data: tokenlearn/model2vec/ngram assists (exact-gated), SemHash curation, DeepSpeed-MoE/Unsloth on cloud GPUs
- RE: expert cache/paging/I/O/speculative/KV-cache tricks from llama.cpp/colibri/strata/airllm/QVAC; upstream kindi sync + selected Strata patches
- Infra: nyx (CPU/NPU/iGPU/K6000) backend routing, sol XPU/OV, Colab CLI+OAuth preferred, Modal/Kaggle existing, Paperspace optional (see `docs/ADVANCED-EXPERIMENTS-2026.md`)

# Baselines / References
- bonsai-2b-v2: NLL 2.4871229/512 (prior), funcscreen 21/40, prepost smoke 2/10 (format-sensitive)
- qwen3moe moeconv control: +7.3798 nats [6.6584,8.5821] @40, funcscreen 0/40 (floor, not faithful)
- Prune/merge measured: see masterplan §1

# History
- [init] Created
- [2026-11-11] moe_requant probe, 1k prepost harness, progressive_prune orchestrator, improved scoring/importer, autoresearch_eval, autoresearch-skill installed, lab repos identified
- [2026-11-12] Added lab/autoresearch/RE plan, better-than-original goal, hypotheses expanded
- [2026-11-12 cont.] Added `docs/ADVANCED-EXPERIMENTS-2026.md` (model2vec/tokenlearn/ngram2vec/TMAC/semhash, DeepSpeed-MoE+Unsloth+Colab/Paperspace, layerwise/H6-H9, RCO/GSQ analyze-then-improve pipeline, upstream kindi sync/Strata patch phase). Bonsai prepost baseline20: 4/20 (0.20), 128 tok, 126s, format/think leakage dominant (`B:/models/scratch/prepost-bonsai2b-v2-baseline20.json`). Prepost/moe_requant selftests ok.
