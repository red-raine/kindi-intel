# Upstream ahtx/kindi 0.6.0 Integration Plan (kindi-intel)

**Status:** planning/inventory complete (2026-11-14); **integration and verification not yet executed** in this environment (git/shell/file-read/fetch attempts timed out).  
**Primary inventory:** `thoughts/shared/research/2026-11-14-upstream-0.6-diff-inventory-and-integration-plan.md`  
**Policy:** **no deferrals** — every upstream 0.6 change is adopted/adapted/ported/reimplemented and validated. Gates follow `AGENTS.md` (paired/bootstrap, token counts, no cross-corpus deltas, P2 for “lossless”, token-identical spec claims).

## Phase 0 — Baseline & full triage (BLOCKING)
- [ ] `git status -sb && git log --oneline -10 && git remote -v` (record dirty/unpushed state)
- [ ] `git remote add upstream https://github.com/ahtx/kindi.git` (if missing) + `git fetch upstream --tags`
- [ ] Full diff/triage: `upstream/main...HEAD` over `kindi/ tools/ docs/ docker/ scripts/` → save `docs/upstream-0.6-triage.md` with **100% files/hunks mapped** to inventory rows (or `#20 misc`)
- [ ] Baseline: module `--selftest`s for touched areas, then `python -m tools.selftest` (record blockers if any)

## Phase 1 — MoE placement & CPU residency (host↔disk)
- [ ] **#1** Diff/reconcile local `kindi/moe.py` vs upstream tier planner (`MoESpec/Usage/Placement/plan`, card/host/disk, weighted use, per-layer bytes); adapt for CPU RAM + NVMe tiers; add unit/parity tests
- [ ] **#3** Disk streaming: whole-expert-slab reads / mmap+readahead; integrate with scheduler; IO microbench
- [ ] **#2 (generalized)** Host-memory experts + hot slot/decode cache abstractions driven by pick counts/profiles
- [ ] **Gate:** correctness on existing MoE paths + paired perf on Intel (fixed corpus, token counts, 95% CI)

## Phase 2 — Spec/drafter parity & acceptance
- [ ] **#7** Audit/adopt upstream speculative decoding correctness/perf fixes (preserve fork hooks/logging)
- [ ] **#5/#6** Integrate/adapt DSpark/DSpine-style drafter interfaces where available (token-identical verify)
- [ ] **#8** n-gram/on-policy optimization toward 80% acceptance (domain tables incl. `B:\datasets`, gate tuning, paired A/B, `KINDI_SPEC_LOG` manifests)

## Phase 3 — Model bring-up (DeepSeek, Nemotron) end-to-end
- [ ] **#4/#13/#15** `kindi/dsv41` CPU/host-disk path, install/verify scripts (checksums), format/flag alignment (`--flags 160` etc.), verify harness (20×64 semantics or documented equivalent)
- [ ] **#2/#15** Nemotron import/runtime, pick counts (`lightning-experts.json` equivalent), slot cache, host/disk residency
- [ ] **#14** NUMA/affinity/row-split (Linux, best-effort Windows), physical-core threading
- [ ] **Gate:** functional/token-identity checks + paired throughput/memory on capable hosts

## Phase 4 — Serving, packaging, full-delta closure
- [ ] **#9/#10** `/v1/tokenize|detokenize`, session/progress/save-after-turn (as applicable) + API/integration tests
- [ ] **#11** Dockerized CPU/AVX2 harness (nyx/lyre N100), Windows/WSL2 docs/flows
- [ ] **#12/#20** Port all remaining upstream fixes/refactors/docs/metadata (shared logic mirrored to CPU); triage checklist to zero

## Phase 5 — Native hotspots & hardware/KV experiments
- [ ] **#17** Profile → selective C/Rust (AVX2/FMA) rewrites for top hotspots (MoE dispatch/dequant, KV/cache, disk-slab IO, spec verify) with parity tests + micro/end-to-end benches
- [ ] **#18** Intel i9 Ultra CPU vs OpenVINO GenAI (and NPU/iGPU where available) comparison harness; tune presets (prefill/decode measured separately)
- [ ] **#16** TokenSkipping (key-norm KV pre-storage pruning) prototype behind flag + paired long-context quality/latency/memory gates

## Phase 6 — Final verification & handoff
- [ ] Module `--selftest`s → `python -m tools.selftest` → targeted functional/P2 and paired perf gates (all: command, commit, hw, corpus, token count, metric, 95% CI, not-run items)
- [ ] Update `docs/`, `masterplan.md` status board, `thoughts/*` with findings; commits titled by findings
- [ ] Push to gitea **only when explicitly requested**

## Immediate commands to run now (unblocked environment)
```bash
git status -sb && git log --oneline -10 && git remote -v
git remote add upstream https://github.com/ahtx/kindi.git 2>/dev/null || true
git fetch upstream --tags
git diff --name-status HEAD..upstream/main -- kindi tools docs docker scripts install.sh README.md CHANGELOG.md > docs/upstream-0.6-name-status.txt
# then expand to hunk-level triage in docs/upstream-0.6-triage.md
python -m tools.selftest  # or targeted module selftests first per AGENTS
```

## Artifacts produced this pass
- `thoughts/shared/research/2026-11-14-kindi-intel-fork-codebase-map.md`
- `thoughts/shared/research/2026-11-14-upstream-0.6-diff-inventory-and-integration-plan.md`
- `docs/UPSTREAM-0.6-INTEGRATION-PLAN.md`
- **Not produced:** code merges, fetched upstream tree, test/benchmark results, nyx/lyre runs (environment/tooling blocked). 
