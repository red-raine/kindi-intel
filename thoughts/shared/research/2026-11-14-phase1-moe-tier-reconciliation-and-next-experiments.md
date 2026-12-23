---
date: 2026-11-14T00:00:00Z
researcher: Buffy (Codebuff/Freebuff)
git_commit: unknown (unverified this session)
branch: freebuff/i-am-making-a-branch-of-this-to-support-intel-cpu--5b5aa0d9-f359-4bae-960d-4e41966d24c5
repository: kindi-intel (fork of ahtx/kindi)
topic: "Phase 1 execution prep: MoE tier planner reconciliation (upstream 0.6), hypotheses, and next experiments/tests"
tags: [research, planning, execution-prep, moe, placement, disk-streaming, spec-decoding, experiments, testing]
status: in-progress (design/test-plan drafted; local source diff, code changes, and measurements not executed due to environment tool timeouts)
last_updated: 2026-11-14
last_updated_by: Buffy
last_updated_note: "Drafted from upstream 0.6 kindi/moe.py behavior observed earlier in session, fork goals (AGENTS/masterplan), and inventory. Local kindi/moe.py contents not readable/verified here."
---

# Phase 1 Prep: MoE Tier Planner Reconciliation & Next Experiments

## 0. Execution constraints (current environment)
- **Blocked/unverified:** `git status/fetch/diff`, reading local source bodies (`kindi/*.py`), running Python/selftests/benchmarks, remote nyx/lyre/docker. Prior attempts timed out.
- **Consequence:** no code integrated, no gates run. This document defines **immediately executable** work (diff points, implementation targets, test vectors, commands, acceptance criteria) to run once tooling/shell access is available. All claims here are hypotheses/plans, not measured results.

## 1. Upstream 0.6 `kindi/moe.py` — observed contract (baseline to reconcile against)
Observed earlier from `https://raw.githubusercontent.com/ahtx/kindi/main/kindi/moe.py` (API/behavior-level; re-verify against fetched upstream HEAD during Phase 0):

- **`MoESpec(layers, experts, top_k, expert_bytes: int | tuple[int, ...])`**: per-layer `expert_bytes` supported (tuple length == layers) or uniform int.
- **`Usage(picks, source)`**: `picks` indexed `[layer][expert]` (pick counts / measured routing use). `source` descriptive (e.g. measured/profile name).
- **`Placement(plan: dict[int, list[str]], card_experts, host_experts, disk_experts)`**: per-expert tier assignment per layer; tier strings include `card`, `host`, `disk` (confirm exact values in upstream source). Counts/summary fields for accounting.
- **`plan(spec, usage, host_bytes, card_bytes=0, disk=False, *, min_per_layer=..., weighted=env/KINDI_MOE_WEIGHTED default on) -> Placement`**:
  - Computes expert demand from `usage.picks` (weighted across layers by default, or averaged) to rank experts by “hotness”.
  - Respects memory budgets: `card_bytes` (GPU/card tier), `host_bytes` (CPU RAM/host tier), spill to `disk` when `disk=True` and budgets exhausted.
  - Enforces **minimum per-layer residency/coverage** constraints (`min_per_layer`) so each layer retains required experts in fast tiers as configured.
  - Uses `expert_bytes` (per-layer or uniform) for byte accounting; places **least-used** experts into slower/cheaper tiers when spilling.
  - Deterministic given same inputs/env-relevant flags.

**Integration intent for kindi-intel (CPU-first):** preserve planner semantics (usage-driven, byte-accurate, per-layer-aware, deterministic) but map tiers to **CPU-resident (pinned/RAM) ↔ host-managed ↔ NVMe/mmap/slab-read (disk/cold)**; treat “card” as optional accelerator tier (future/optional), not required for correctness.

## 2. Local `kindi/moe.py` — reconciliation checklist (execute when readable)
- [ ] Capture local API: dataclasses/types, function signatures, env vars, return shape, tier names.
- [ ] Diff vs upstream 0.6: missing fields (per-layer `expert_bytes` tuple?), `Usage` shape, `Placement` accounting fields, `disk`/spill behavior, `weighted`/`KINDI_MOE_WEIGHTED`, `min_per_layer` semantics.
- [ ] Identify fork-specific extensions (must keep): hooks used by `moeconv.py`, `tools/expert_merge/*` (routes/prune/mergepack/superex), engine load paths, any CPU/ternary assumptions.
- [ ] Decide per delta: **Adopt** (align to upstream), **Adapt** (same intent, CPU-tier mapping), or **Port/Reimplement** (preserve fork behavior but add upstream capability). **No deferral.**
- [ ] Document breaking changes (if any) and migration in code/docs.

## 3. Target design (Phase 1 implementation)

### 3.1 Tier model (CPU-first)
- **`fast`/resident (host RAM):** experts kept hot in memory, prefetched/pinned where possible (P6-aligned: physical cores, slab reads). Primary decode tier.
- **`warm` (host pageable / managed):** optional intermediate if useful; otherwise fold into fast with budget.
- **`disk`/cold (NVMe):** least-used experts by measured picks; loaded via **whole-expert-slab sequential read or mmap + readahead** (not page-fault-per-weight). Correctness must match resident weights.
- **`card` (optional):** retain compatibility with upstream field/name if present; on CPU-only runs may be empty/unused.

### 3.2 Behavioral requirements
- Byte accounting uses **actual per-expert bytes** (uniform or per-layer) consistent with pack/quant format in use.
- Placement driven by **measured pick counts** (profiles like Lightning `lightning-experts.json`-style inputs), supporting per-layer counts and weighted aggregation.
- Deterministic output for fixed inputs/config/env.
- Enforce min-per-layer guarantees to avoid pathological layer starvation.
- Expose knobs/env vars with clear precedence; log/manifest effective plan for reproducibility.

### 3.3 Hypotheses (to test)
- **H1 (residency):** usage-weighted placement + whole-slab disk reads reduces effective bytes/token and stabilizes latency vs naive eviction on memory-bandwidth-bound Intel decode. *Falsifier:* no improvement or higher p99 at equal quality under paired runs.
- **H2 (granularity):** per-layer `expert_bytes` materially improves packing accuracy for heterogeneous MoE packs. *Falsifier:* identical placements/bytes vs uniform within tolerance on real packs.
- **H3 (hot cache):** a small per-step hot-expert slot cache (Nemotron-style idea) on top of placement yields measurable hit-rate/throughput gains on skewed routing. *Falsifier:* hit rate low or overhead dominates in paired timing.

## 4. Test vectors (add as unit/module tests when implementing)

| Case | Inputs | Expected properties |
|---|---|---|
| Uniform bytes, no disk | small `MoESpec`, uniform picks, `host_bytes` fits all | all experts in fastest available tier; counts sum to layers*experts |
| Disk spill by least-used | skewed `Usage.picks`, tight `host_bytes`, `disk=True` | lowest-ranked (by weighted/avg picks) placed to disk; hot experts resident |
| Per-layer `expert_bytes` tuple | varying sizes per layer | byte accounting per layer correct; no budget overrun |
| Min-per-layer | adversarial global ranking | each layer meets `min_per_layer` in allowed tiers |
| Weighted vs averaged | multi-layer skew (`KINDI_MOE_WEIGHTED` on/off) | deterministic difference matching spec; default documented |
| Determinism | identical inputs/env | identical `Placement` |
| Empty/edge | 1 layer, small experts, zero-card | valid plan, no crash |

**Commands (when available):**
- Targeted: `python -m <module_selftest_or_pytest_target_for_moe>` (identify exact target in-tree; e.g. `python -m kindi.moe` if `__main__`/selftest exists, or tests under `tools/`/project tests).
- Full gate before shared-code commit: `python -m tools.selftest`.

## 5. Phase 1 execution sequence (concrete)
1. **Fetch/diff:** complete Phase 0; save `git diff HEAD..upstream/main -- kindi/moe.py` and local-vs-upstream API notes into `docs/upstream-0.6-triage.md` (row #1).
2. **Characterize local behavior:** run existing MoE-related selftests/uses (search for `moe.plan`, `MoESpec`, `Placement` consumers) to lock current expectations.
3. **Implement reconciliation:** minimal patch adding upstream-equivalent fields/semantics + CPU tier mapping; keep backward compatibility where fork depends on it.
4. **Add/extend tests:** table above + any fork-specific regressions.
5. **Integrate disk slab IO path:** prototype whole-slab read/mmap+readahead behind tier `disk`; microbench IO, then end-to-end correctness (same weights => same outputs).
6. **Measure (paired):** fixed prompts/corpus, fixed token count, record tok/s, p50/p99, bytes read/token, RSS/peak, 95% bootstrap CI; compare resident-only vs tiered vs disk-cold mixes. **No cross-corpus deltas.**
7. **Document:** update `docs/CONFIGURATION.md`/relevant docs and masterplan status with findings (not assumptions).

## 6. Adjacent next experiments (queued, to execute/gate)

### 6.1 Spec decoding / n-gram acceptance toward 80% (Phase 2)
- **Baseline rerun (required):** fixed model/build/corpus/seeds on nyx (and lyre docker) capturing acceptance, step/step2, break-even, gate trips, with `KINDI_SPEC_LOG` manifests and token counts.
- **Levers (A/B, one change at a time):** on-policy/domain table refresh from `B:\datasets`, context/prefix depth, table size/tiering, `KINDI_SPEC_GATE`/`KINDI_SPEC_GATE_N` calibration, early-trip handling. **Hypothesis:** in-distribution on-policy tables + calibrated gating raise effective acceptance; 80% treated as workload-scoped target validated per corpus.
- **Gate:** token-identical to plain greedy; paired acceptance and wall-time with 95% CI.

### 6.2 TokenSkipping (KV key-norm pre-storage pruning, Phase 5 track but spec-ready now)
- **Experiment:** behind flag in KV/cache path; compare off vs on for long-context prompts. **Metrics:** peak KV memory, tokens/s, task/likelihood/functional deltas (paired, CIs, token counts). **Hypothesis:** memory/bandwidth win possible with bounded quality loss; must not be claimed as spec acceptance improvement.
- **Dependency:** confirm exact algorithm from paper (PDF/details) before implementation.

### 6.3 Disk streaming microbench (supports H1)
- **Experiment:** synthetic expert-slab reads: random page-faulted vs sequential slab vs mmap+readahead on target NVMe (nyx/lyre). **Metrics:** MB/s, latency distribution, CPU overhead. Feeds Phase 1.5 design.

### 6.4 Hotspot profiling before C/Rust rewrites (Phase 5)
- **Experiment:** profile decode/prefill on Intel (perf/VTune/equivalent, existing `tools/bitnet_gemm` probes where relevant) to rank hotspots (MoE dispatch/dequant, KV, slab IO, spec verify). **Rule:** no rewrite without measured hotspot + parity plan.

## 7. Immediate actions (runnable now on an unblocked host)
1. Complete Phase 0 and materialize `docs/upstream-0.6-triage.md` row #1 with `git diff ... -- kindi/moe.py`.
2. Run/locate MoE-related selftests and consumers: `rg -n "MoESpec|Usage\\(|Placement\\(|\\.plan\\(" kindi tools`.
3. Implement reconciliation + tests (Section 4/5), then module selftests → `python -m tools.selftest`.
4. Run disk-slab microbench and one paired residency A/B; record in evidence log with full metadata.
5. Rerun spec baseline with manifests (Section 6.1) before tuning.

## 8. Evidence log
| Date | Item | Status | Notes |
|---|---|---|---|
| 2026-11-14 | Phase 1 prep doc | drafted | No local reads/diff/tests/measurements executed; upstream 0.6 contract captured from earlier session observation (re-verify). |
