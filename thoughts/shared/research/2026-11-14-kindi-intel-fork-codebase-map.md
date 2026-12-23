---
date: 2026-11-14T00:00:00Z
researcher: Buffy (Codebuff/Freebuff)
git_commit: unknown (git commands timed out in this environment)
branch: freebuff/i-am-making-a-branch-of-this-to-support-intel-cpu--5b5aa0d9-f359-4bae-960d-4e41966d24c5
repository: kindi-intel (fork of ahtx/kindi)
topic: "Map the codebase (this is a fork)"
tags: [research, codebase, kindi, fork, intel-cpu, moe, speculative-decoding, conversion, tools]
status: complete
last_updated: 2026-11-14
last_updated_by: Buffy
last_updated_note: "Initial codebase map from directory inventory, docs listings, provided project instructions/masterplan context, conversation summary, and upstream comparison; file-body reads and git metadata collection were blocked by tool timeouts in this session."
---

# Research: Map the codebase (this is a fork)

**Date**: 2026-11-14 (session date/context)  
**Researcher**: Buffy (Codebuff/Freebuff)  
**Git Commit**: unknown (not retrievable: `git`/shell read attempts timed out)  
**Branch**: `freebuff/i-am-making-a-branch-of-this-to-support-intel-cpu--5b5aa0d9-f359-4bae-960d-4e41966d24c5` (from repository stats provided at session start)  
**Repository**: `kindi-intel` — fork of upstream `ahtx/kindi` (per AGENTS.md, masterplan, and conversation context)

## Research Question
Map the codebase (stated as: "this is a fork").

## Summary
This repository is **kindi-intel**, a fork/branch of the `kindi` inference engine being adapted for **Intel CPU-focused inference** (AVX2, no AVX-512, DDR4, 8–64 GB, Windows/Linux targets noted in instructions), with additional work on **lossless import/conversion pipelines**, **MoE handling** (conversion, pruning/merging experiments, routing/saliency analysis), and **speculative decoding research/tooling** (token-identical n-gram/on-policy acceptance, gating/timing investigations). The tree contains: a core Python/C/CUDA engine package (`kindi/`), an extensive `tools/` area for gates, experiments, benchmarks, and selftests, project/documentation files in `docs/` and root, and working notes in `thoughts/` (active/areas/references/archive). Upstream `ahtx/kindi` (observed at 0.6.0 via web) has diverged with GPU-centric DeepSeek/Nemotron/MoE-tier/drafter features; this fork’s stated direction emphasizes CPU/Intel paths, ternary/MoE pack workflows, and measured experimental gates (paired/bootstrap, token counts, functional screens) rather than wholesale upstream GPU service features.

**Evidence basis and limitations:** This map is synthesized from (a) `list_directory` inventories of `.`, `kindi/`, `tools/`, `docs/`, `thoughts/*`, (b) system-provided project instructions (`AGENTS.md` content embedded in session), (c) `masterplan.md` tail read earlier in session (status/roadmap text) and root presence of `masterplan.md`/`appendix.md`, (d) conversation summary documenting recent spec/compression work and artifacts, and (e) upstream public files fetched for comparison (`CHANGELOG.md`, `docs/DEEPSEEK.md`, `kindi/moe.py`, `README.md`). **Direct file-body reads via `read_files` failed in this environment and most shell reads timed out**, so line-level citations inside most local files could not be verified here; paths below reflect observed inventory/names and documented roles where available.

## Detailed Findings

### Top-level layout (repository root)
- **Core package:** `kindi/` (engine, kernels, conversion, serving, model-specific modules).
- **Tooling/experiments/gates:** `tools/` (selftest, metrics/gates, expert_merge, bitnet_gemm, specbench, moe_requant, funcscreen/astvalid, rotq, prepost, autoresearch helpers, etc.).
- **Documentation:** `docs/` (architecture/how-it-works, install/cards/benchmarks/config, CPU/MoE/ternary/import/recipes/testing, expert prune/merge, spec and on-policy dataset research notes, planning/experiments docs).
- **Research/working memory:** `thoughts/` with `active/`, `areas/`, `references/`, `archive/` (observed files include `thoughts/active/spec-decoding-onpolicy.md`, `thoughts/references/spec-findings-2026-11-14.md`, `thoughts/references/adr-001-outcome-gated-shortcot.md`, `thoughts/areas/spec-decoding.md`, `thoughts/areas/onpolicy-datasets.md`).
- **Project/meta files:** `AGENTS.md` (branch handoff/rules, provided in session), `masterplan.md`, `appendix.md`, `README.md`, `CHANGELOG.md`, `WHY.md`, `TODO.md`, `DOING.md`, `HANDOFF.md`, `install.sh`, `kindi.conf.example`, license/contributing/notice files (`LICENSE`, `CLA.md`, `COMMERCIAL-LICENSE.md`, `CONTRIBUTING.md`, `NOTICE`).
- **Other roots observed:** `assets/`, `docker/`, `examples/`, `proposals/`, `scripts/`, `.freebuff/`, `data/`, `research/`; numerous scratch/output/json/txt artifacts at root (e.g. `prepost-qwen3moe-*`, `paired-qwen3moe-*`, `_demo_out.txt`, etc.) consistent with experiment outputs (some may be local artifacts; git status not verified).

### `kindi/` — engine and runtime package (inventory-based)
Observed modules/files (names): `__init__.py`, `__main__.py`, `engine.py`, `cpu.py`, `kcpu.c`, `cache.py`, `spec.py`, `spec.cu`, `speccheck.py`, `moe.py`, `moeconv.py`, `convert.py`, `refit.py`, `gsq.py`, `rco.py`, `quant.py`, `packio.py`, `gguf.py`, `ptload.py`, `recipes.py`, `archs.py`, `catalog.py`, `config.py`, `tokenizer.py`, `chat.py`, `server.py`, `sampling.py`, `verify.py`, `bench.py`, `benchspec.py`, `autotune.py`, `cluster.py`, `hostram.py`, `layout.py`, `rope.py`, `sched.py`, `tiers.py`, `synthpack.py`, `drift.py`, `cbuild.py`, `gpudrv.py`, `tp.py`, tensor-core/GPU kernels (`tc.py`, `tc.cu`, `tc_hip.cu`, `tca.cu`, `tcf.cu`, `chunk.py/.cu`, `chunk1.py/.cu`, `kindi.cu`), Gemma4-specific modules (`gemma4*.py/.cu`), reference jsons (`reference-*.json`), `COMMIT`.

**Interpreted roles (from names + documented fork intent):**
- **CPU inference path:** `cpu.py`, `kcpu.c` (native kernels/helpers) — central to Intel/AVX2 decode work per AGENTS/masterplan.
- **Core execution/orchestration:** `engine.py`, `cache.py`, `sched.py`, `sampling.py`, `tokenizer.py`, `chat.py`, `server.py`, `config.py`.
- **Quantization/conversion/packing:** `convert.py`, `refit.py`, `gsq.py`, `rco.py`, `quant.py`, `packio.py`, `gguf.py`, `ptload.py`, `recipes.py`, `archs.py`, `catalog.py`, `moeconv.py` (MoE GGUF→pack/ternary re-quant path noted in AGENTS), `synthpack.py`, `tiers.py`, `layout.py`.
- **Speculative decoding:** `spec.py`, `spec.cu`, `speccheck.py`, `benchspec.py` (token-identical/acceptance work reflected in thoughts/docs).
- **MoE runtime/support:** `moe.py` (placement/policy concepts; upstream 0.6 shows tiered card/host/disk planning), `moeconv.py`, `cluster.py`, `hostram.py`.
- **GPU/tensor-core and model-specific backends:** extensive `.cu`/TC/TP/Gemma4 modules present in tree (inventory), indicating CUDA/HIP/GPU code exists alongside CPU focus; applicability to Intel-CPU fork goals varies by component (not line-verified).

### `tools/` — gates, experiments, benchmarks, utilities (inventory-based)
Top-level: `__init__.py`, `bench.py`, `kl.py`, `nll.py`, `selftest.py`, `qwen_layer0_pack.py`, `paged_cost.py`, `progressive_prune.py`, `autoresearch_eval.py`, `DONE.md`.  
Subdirectories observed:
- **`expert_merge/`** — MoE expert analysis/editing/merge/prune tooling (AGENTS references `routes.py`, `prune.py`, `superex.py`, `merge.py`, `mergepack.py`, `real.py`, `prunegate.py`; directory present).
- **`specbench/`** — speculative decoding benchmarks/probes (conversation references `gate.py`, `mine.py`, `accept.py`).
- **`bitnet_gemm/`** — kernel/memory microbenchmarks (AGENTS: `stream_probe.py`, `prefetch_budget.py`, `cluster_budget.py`, `tmac.py`).
- **`moe_requant/`** — re-quant probes (AGENTS: `probe.py`).
- **`funcscreen/`** and **`astvalid/`** — functional/AST-based screening (P2-related; AGENTS notes `astvalid`/`funcscreen`).
- **`rotq/`** — rotation-vs-ternary quantization probes (AGENTS: `probe.py`).
- **`prepost/`** — pre/post experiment runs/helpers (artifacts/logs referenced in repo root and summary; `helpers.py`, `run_impl.py` seen in recently-read paths).
- **Others:** `autoresearch_status/`, `bitnet_qat/`, `awp_ridge/`, `datahub/`, `exodus/`, `fingerprint/`, `kvq/`, `moe_loop/`, `vlut/`, `minion_lab`.
- **Repo gate:** `python -m tools.selftest` runs suites (per AGENTS); module-level `--selftest` expected first for localized changes.

### `docs/` — documentation and research records (inventory-based)
Observed files include: `HOW-IT-WORKS.md`, `INSTALL.md`, `CONFIGURATION.md`, `DOCKER.md`, `TESTING.md`, `TROUBLESHOOTING.md`, `RECIPES.md`, `IMPORT-CATALOG.md`, `CARDS.md`, `BENCHMARKS.md`, `AMD.md`, `AGENTS.md` (docs-local), `CPU-PERF-2026.md`, `TERNARY-LUT-AND-PAGING-2026.md`, `TERNARY-OPTIMIZATION-MATRIX.md`, `EXPERT-MERGE.md`, `EXPERT-PRUNE.md`, `PACK-ZOO.md`, `QAT-CONVERSION.md`, `ROUTING-FINGERPRINT.md`, `INT4-MARLIN.md`, `PROMPT-CACHE.md`, `ACCELERATORS-2026.md`, `ADVANCED-EXPERIMENTS-2026.md`, `PLAN-CONTINUATION-2026-11-12.md`, `AUTORESEARCH-LAB-2026.md`, `REVERSE-ENGINEERING-RUNNERS.md`, `SPEC-RESEARCH-2026-11-13.md`, `SPEC-COMPRESSION-CE-2026-11-14.md`, `ONPOLICY-DATASETS-2026-11-14.md`, `DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md`; subdirs `cla/`, `research/`. These indicate coverage of engine operation, hardware/perf, conversion/import, MoE prune/merge experiments, ternary/quantization studies, and speculative-decoding/on-policy dataset research threads.

### `thoughts/` — working knowledge base (observed)
- `thoughts/active/spec-decoding-onpolicy.md` — active spec-decoding/on-policy plan/state (per summary: updated with gate timing/behavior notes).
- `thoughts/areas/spec-decoding.md`, `thoughts/areas/onpolicy-datasets.md` — area notes.
- `thoughts/references/spec-findings-2026-11-14.md` — consolidated measurements/findings (per summary).
- `thoughts/references/adr-001-outcome-gated-shortcot.md` — decision record (name suggests outcome-gated short-CoT rationale).
- `thoughts/archive/` — present (contents not inventoried in this pass).

### Fork intent and established constraints (documented)
From provided `AGENTS.md` and masterplan context:
- **Goals:** Intel CPU inference (AVX2, no AVX-512, DDR4; Windows/Linux), lossless/provable import pipeline, and MoE size reduction (prune/merge) with explicit gates.
- **Methodological rules:** gates are paired walks with 95% block-bootstrap CIs and per-token deltas; do not compare deltas across corpora; perplexity is not an acceptance test (functional screen required for “lossless” claims); report what was not run; verify after repairs.
- **Established findings noted in handoff:** ternary refit cost vs QAT original (+0.021 nats), prune-112 near-lossless vs prune-96/64 and prune-vs-merge results, super-expert identification/protection, `qwen3moe` GGUF→runnable pack via `kindi/moeconv.py` as lossy re-quant (not lossless import), rotq probe parked, etc. (details attributed to `docs/EXPERT-*`, `docs/TERNARY-OPTIMIZATION-MATRIX.md`, `tools/*` in handoff; not re-verified here).
- **Roadmap highlights (masterplan tail read):** Intel hardware profiles (CPU/iGPU/dGPU/NPU/OpenVINO GenAI comparison arm) as measured work; cluster roles; conversion scope for Qwen-family profiles/`qat-pack`/MoE writer gaps; advanced experiments and spec-draft continuation items. Status board referenced at `masterplan.md` §6.

### Relationship to upstream `ahtx/kindi` (external, as-is comparison)
Upstream (fetched, 0.6.0): emphasizes low-cost GPU/CPU support with DeepSeek-V4.1-Flash (`docs/DEEPSEEK.md`, `kindi.dsv41` tooling), Nemotron 3.5 Lightning ternary MoE backend, DSpark/DSpine drafters, shared `kindi/moe.py` tier placement (card/host/disk, usage-weighted), Windows installer, container images, etc. This fork retains core `kindi` engine structure but adds/centers **Intel-CPU optimization work, MoE conversion/prune/merge research tooling (`tools/expert_merge`, `moeconv`, `moe_requant`), spec acceptance/gating research (`tools/specbench`, `thoughts/*`, spec docs), and experimental gates/microbench suites**; overlap exists in naming/concepts (e.g. `moe.py`, spec modules) but parity and merge state were **not verified** in this session.

## Code References
- `kindi/` — core engine/runtime/conversion package (files inventoried above; bodies not read in this session due to tool failures).
- `tools/` — gates, benchmarks, MoE/spec/quantization experiment tooling and `tools/selftest.py` (inventory above).
- `docs/` — project and research documentation (inventory above).
- `thoughts/active/spec-decoding-onpolicy.md`, `thoughts/references/spec-findings-2026-11-14.md`, `thoughts/references/adr-001-outcome-gated-shortcot.md`, `thoughts/areas/spec-decoding.md`, `thoughts/areas/onpolicy-datasets.md` — observed working notes.
- `AGENTS.md`, `masterplan.md`, `appendix.md` — fork handoff/plan/research (AGENTS content provided in session; `masterplan.md` tail read earlier in session).
- Upstream comparison sources (external, fetched this session): `https://github.com/ahtx/kindi/blob/main/CHANGELOG.md`, `https://github.com/ahtx/kindi/blob/main/docs/DEEPSEEK.md`, `https://raw.githubusercontent.com/ahtx/kindi/main/kindi/moe.py`, `https://raw.githubusercontent.com/ahtx/kindi/main/README.md`.

## Architecture Documentation
- **Engine layering (inferred from inventory/docs):** model/config/tokenization + weight/pack IO (`gguf.py`, `packio.py`, `convert.py`, `quant.py`, `recipes.py`, `archs.py`) feed execution paths (`engine.py`, `cpu.py`/`kcpu.c`, GPU/TC kernels) with caching/scheduling/sampling/speculation (`cache.py`, `sched.py`, `sampling.py`, `spec.py`) and optional serving interfaces (`server.py`, `chat.py`).
- **Fork-specific experimental loop (documented):** MoE routing logs/analysis → prune/merge/super-expert protection and packing → paired NLL/KL/functional gates and microbenchmarks (`tools/expert_merge`, `tools/nll.py`, `tools/kl.py`, `tools/moe_requant`, `tools/bitnet_gemm`, `tools/funcscreen`/`astvalid`), with results recorded in `docs/EXPERT-*` and plan status.
- **Spec-decoding research loop (documented in thoughts/summary):** on-policy acceptance/logging (`KINDI_SPEC_LOG`), mining/benchmarking (`tools/specbench/*`), gate policy analysis, and compression/CE framing (`docs/SPEC-COMPRESSION-CE-2026-11-14.md`).

## Historical Context (from thoughts/)
- `thoughts/active/spec-decoding-onpolicy.md` — current active workstream for spec decoding/on-policy direction (content not body-read in this session; presence and recent-update context known from summary).
- `thoughts/references/spec-findings-2026-11-14.md` — consolidated spec measurements/findings (referenced in summary; includes gate timing/behavior follow-up per summary).
- `thoughts/references/adr-001-outcome-gated-shortcot.md` — recorded decision (outcome-gated shorter-CoT framing implied by name/summary context).
- `thoughts/areas/spec-decoding.md`, `thoughts/areas/onpolicy-datasets.md` — topical area notes.

## Related Research
- `docs/SPEC-RESEARCH-2026-11-13.md`, `docs/SPEC-COMPRESSION-CE-2026-11-14.md`, `docs/ONPOLICY-DATASETS-2026-11-14.md`, `docs/DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md` (inventory).
- `docs/EXPERT-PRUNE.md`, `docs/EXPERT-MERGE.md`, `docs/CPU-PERF-2026.md`, `docs/TERNARY-OPTIMIZATION-MATRIX.md`, `docs/IMPORT-CATALOG.md` (inventory; cited by AGENTS).
- `thoughts/shared/research/` — this is the first research document created in this session; no other prior entries were found (directory was absent before this write attempt).

## Open Questions
- **Current git state:** exact HEAD commit, dirty/clean working tree, configured remotes (including upstream), and whether recent spec/thoughts/docs edits are committed/pushed (commands timed out; summary noted prior uncertainty).
- **Local vs upstream parity:** degree of divergence in `kindi/moe.py`, `kindi/spec.py`/`cache.py`/`cpu.py`, conversion paths, and presence/absence of upstream 0.6 modules (e.g. `kindi/dsv41`, Lightning-specific backends, DSpark/DSpine implementations) — not verifiable without file reads/diff.
- **Implemented vs planned in this fork:** which masterplan items (P0–P13, disk streaming/residency, drafters, OpenVINO comparison arm) are landed in code vs documented only — requires source inspection and test/gate runs.
- **Build/test health:** `python -m tools.selftest` and module `--selftest` status on this checkout (not run).
- **Artifact provenance:** which root-level json/txt/log outputs are canonical results vs scratch (not classified).
- **Full contents of unread docs:** `README.md`, `CHANGELOG.md`, `docs/HOW-IT-WORKS.md`, `docs/RECIPES.md`, etc. were not body-readable in this session; mapping relies on titles/inventory and known project conventions.
