# Autoresearch Lab Plan (2026-11-12)

Goal: use the local lab stack to perfect import+inference end-to-end, and produce a final model that is **measurably better than the original** (paired gains in quality/speed/bytes), not just runnable locally. All work is gated by paired measurements (block bootstrap CI, tokens counted, functional screens) per AGENTS.md.

## Lab stack (use as-is / extend)
| Component | Role | Location / Access |
|---|---|---|
| mini-minion-0 | Orchestrator / task graph, budget control, git/commit discipline | `http://192.168.8.217:3005/antigravity-crystal-eyes/mini-minion-0` (Gitea) |
| NanoResearch | Hypothesis generation, experiment design, ablations, research synthesis | `http://192.168.8.217:3005/opencode/NanoResearch` |
| jitral-scientest | Verifier/gates: NLL bootstrap, funcscreen, prepost, lint/selftest, kill criteria | `http://192.168.8.217:3005/opencode/jitral-scientest` |
| Mecha-Sharness | Parallelism/worktrees, sharding, background runs, crash recovery | `http://192.168.8.217:3005/opencode/Mecha-Sharness` |
| model-zoo | Distillation/eval harnesses, datasets, decontam/provenance, model registry | `http://192.168.8.217:3005/opencode/model-zoo` |
| autoresearch-skill | Installed skill (external) for automated loop; repo has `research/lossless-conversion/*`, `tools/autoresearch_eval.py` | `C:\Users\myste\.claude\skills\autoresearch-skill` |

Cluster: `sol` (Arc Pro B50, 125GB, OpenVINO/NPU/Level Zero/XPU) and `nyx` (Arrow Lake-P, 58GB). Use for native ternary/FT/distill experiments where CPU is prohibitive; keep gates local where possible.

## Autoresearch loop (mechanical)
1. **Hypothesize** (NanoResearch) from `research/masterplan.md`, `research/appendix.md`, cutting-edge 2026 papers (see below), and lab history.
2. **Implement** in isolated worktree (Mecha-Sharness). Minimal change, match conventions.
3. **Evaluate** (jitral-scientest) with `tools.autoresearch_eval` where possible: paired NLL (Δ, 95% CI, tokens), optional `tools.funcscreen`, optional `tools.prepost` 1k; verdict `gated|open|killed|not_run`. If CI covers zero → open; secondary regressions → downgrade.
4. **Keep/Revert** based on verdict; log to `research/lossless-conversion/research_log.md` and `autoresearch-results.tsv`. Commit findings (not file lists) if kept.
5. **Iterate** until convergence or kill.

`tools/autoresearch_eval.py` is the mechanical gate; extend it as needed. No loop script in-repo yet (skill external) — codify steps in `research.md`.

## Cutting-edge research to track (2026)
Prioritize papers/methods with evidence and transferability to PTQ/ternary/MoE on CPU:
- **Ternary PTQ**: CAT-Q (ICML 2026 oral, arXiv 2606.26650), QTEA (EMNLP 2026), TWLA (W1.58A4), TernaInfer, BitNet v2 (activations/sparsity). Focus on calibration-domain sensitivity (web vs CoT traces) — P2/funcscreen/prepost are the gates.
- **MoE compression**: REAP (ICLR 2026), REAM (arXiv 2604.04356), RAVE (ulam.ai 2026), MoNE (ICLR 2026), BitsMoE (cost-aware spectral allocation). Maps to P1/P11/P12/P13.
- **Router/assignment**: PRIME/router reconstruction (ridge/KL) — P4.
- **Ternary-aware training/distill**: BitDistill/QAD (training-heavy, defer to GPU cluster), TerMeZO (edge fine-tune), on-policy distillation for quant recovery.
- **Inference**: speculative decoding (ngram/DFlash/LiliCorr/MTP), KV cache quant/management, expert caching/offload (llama.cpp `--moe-cache-mib`), paging/streaming (Colibri/Strata/AirLLM patterns) for disk-backed models.
- **Mixed precision**: budgeted by sensitivity (RCO already exists) — measure, don't guess.

## Reverse engineering track (learnrea/rea)
Use `learnrea` skill to RE llama.cpp, airllm, colibri, strata. Goal: steal useful ideas, discard rest. For each candidate:
- **Triage** (learnrea): map binaries/repos, identify hot paths (MoE routing/dispatch, paging/read-ahead, expert cache, speculative, KV layout).
- **Extract** design ideas: memory hierarchy, contiguous layouts, overlapped I/O, thread placement, cache policies.
- **Gate** in kindi: implement minimal version, measure tokens/s and correctness (token-identity) and NLL if weights change.
- **Document** findings in `docs/REVERSE-ENGINEERING-RUNNERS.md` with evidence/kill.

Targets:
- `llama.cpp`: GGUF layout, KV cache, MoE offload/expert cache, speculative (ngram/MTP/DFlash), backend abstraction.
- `AirLLM`: layer-wise loading, disk I/O patterns.
- `Colibri`: expert streaming from disk, memory hierarchy, minimal C.
- `Strata`: expert caching/distribution, speculative, CPU/GPU split.

## "Better than original" definition
A candidate is better if, on paired gates, it is **>= original in all acceptance dimensions** and **> original in at least one measured dimension** with intervals excluding zero where possible:
- **Lossless/near-lossless**: NLL Δ within tolerance with CI, or improved; P2 funcscreen >= original (no regressions); prepost 1k >= original.
- **Speed**: tokens/s improved on target hardware (measured, not claimed).
- **Size/bytes**: bytes/token or pack size reduced with no quality loss, or quality/size Pareto improvement.
- **Correctness**: token-identity where required, no new failures.

All claims must include tokens/counts, intervals, and limitations.

## Execution order (tiny → perfected → scale)
1. **Stabilize gates**: ensure P2/funcscreen runs, prepost 1k baseline on bonsai-2b-v2; fix template/stop issues.
2. **Unblock faithful MoE**: routed calibration/refit/distill for qwen3moe control before merge/prune arms (addresses +7.38 nats collapse).
3. **Pruning excellence**: P0 done; P1 keep mass but explore saliency with protection; run progressive_prune with gated stages.
4. **Mixed precision + ternary-aware**: budget by sensitivity (RCO), measure with paired gates; ternary-aware FT only if justified and feasible on cluster.
5. **RE spikes**: learnrea triage of targets, extract actionable ideas, gate each.
6. **Scale**: apply perfected pipeline to larger models (Qwen3-Coder-30B-A3B) with same gates.

## Immediate next actions
- [ ] Update `research/masterplan.md` status board with lab/autoresearch/RE items
- [ ] Update `research/lossless-conversion/research.md` with hypotheses H1-H5 and loop
- [ ] Create/update `docs/REVERSE-ENGINEERING-RUNNERS.md`
- [ ] Run prepost baseline on bonsai-2b-v2 (fuller) and record
- [ ] Start RE triage (learnrea) on llama.cpp structure (read-only)
