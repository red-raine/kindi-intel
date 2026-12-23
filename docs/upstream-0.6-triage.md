# Upstream ahtx/kindi 0.6.0 Triage (100% coverage target)

**Baseline:** local `HEAD` = _TBD (`git log -1 --oneline`)_ | upstream = _TBD (`git rev-parse upstream/main`)_  
**Generated:** 2026-11-14 (scaffold; fill with actual diff evidence when Phase 0 commands run)  
**Rule:** every file/hunk in `diff HEAD..upstream/main` over `kindi/ tools/ docs/ docker/ scripts/ install* README* CHANGELOG*` must be mapped. **No deferrals** — disposition is Adopt/Adapt/Port/Reimplement with a scheduled action and gate.

## How to complete this triage
```bash
git fetch upstream --tags
git log --oneline -1 upstream/main
git diff --name-status HEAD..upstream/main -- kindi tools docs docker scripts install.sh README.md CHANGELOG.md > docs/upstream-0.6-name-status.txt
git diff --stat HEAD..upstream/main -- kindi tools docs docker scripts install.sh README.md CHANGELOG.md > docs/upstream-0.6-stat.txt
# For each changed file: git diff --unified=5 HEAD..upstream/main -- <path>  (record hunk summary + disposition below)
```

## Coverage checklist (must reach 100%)
- [ ] All changed files enumerated (from name-status)
- [ ] All hunks classified (Adopt/Adapt/Port/Reimplement, all planned)
- [ ] Tests/gates identified per item
- [ ] Integration PR/commit/patch plan linked

| File (upstream vs HEAD) | Hunks/summary | Local state (known/unknown) | Disposition | Action (no deferral) | Validation/gate | Status |
|---|---|---|---|---|---|---|
| _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | pending |

## Known upstream 0.6.0 areas to map (pre-filled; expand with actual diff)

### 1. `kindi/moe.py` — shared tiered MoE placement (card/host/disk)
- **Upstream (observed):** `MoESpec(layers,experts,top_k,expert_bytes:int|tuple[int,...])`, `Usage(picks,source)`, `Placement(plan,card_experts,host_experts,disk_experts)`, `plan()` with weighted/averaged pick counts, min-per-layer, disk spill of least-used, `KINDI_MOE_WEIGHTED`. Per-layer `expert_bytes` supported.
- **Local:** `kindi/moe.py` present (inventory) — **diff evidence TBD**.
- **Disposition:** Adapt+reconcile for CPU RAM/NVMe tiers (keep semantics useful to fork).
- **Action:** line-level diff; port tier logic/generalize residency targets; add synthetic parity tests + placement byte accounting tests; wire to engine/slab IO.
- **Gate:** unit/selftest parity on synthetic cases; paired decode/perf on Intel with fixed corpus, token counts, 95% CI.

### 2. Nemotron 3.5 Lightning 30B-A3B (ternary MoE backend)
- **Upstream:** host-memory experts, `KINDI_LT_DCACHE` per-step hot slot cache, `kindi/lightning-experts.json` pick counts, CPU-side stack/streaming, tool-calling/thinking/server; disk spillover via shared placement.
- **Local:** no `lightning*` module observed — **TBD**.
- **Disposition:** Port/reimplement CPU-native (staged).
- **Action:** identify import format/reference; implement host-resident experts + slot cache + pick-count-driven residency; add model plumbing behind flags; optimize AVX2/bandwidth.
- **Gate:** conversion/import selftests; deterministic functional checks vs reference; paired tok/s+memory with CIs.

### 3. Disk/NVMe streaming & residency
- **Upstream:** nvme profile, disk tier for least-used experts, speed depends on drive+RAM-held fraction.
- **Local:** `hostram.py`, tiers/packing infra present — **TBD**.
- **Disposition:** Adapt (CPU whole-slab/mmap+readahead, P6-aligned).
- **Action:** slab-aligned sequential IO path, scheduler prefetch/batching, knobs; integrate with #1/#2.
- **Gate:** IO microbench (slab vs faulted), end-to-end correctness identical for same weights, paired latency/throughput CIs.

### 4. DeepSeek-V4.1-Flash (`kindi/dsv41`, docs, install/verify)
- **Upstream:** 552B MoE (UD-Q4_K_XL ~494GB), CPU experts + optional 2nd expert GPU, DSpark drafter, ram/nvme, `numa --rowsplit`, `python -m kindi.dsv41 verify` (20×64, 98.5% top-1, miss near-tie ≤0.75), `--flags 160`, `tools/install_dsv41.sh`, `docs/DEEPSEEK.md`.
- **Local:** `dsv41*` not observed in inventory — **TBD**.
- **Disposition:** Port/reimplement CPU/Intel-compatible subset then full (optional accel hooks).
- **Action:** module/config/load plumbing, CPU-expert + host/disk residency, affinity/rowsplit concepts, reproducible checksummed install/verify, docker runs.
- **Gate:** verify harness recorded with env; token-identity where specified; paired perf/memory on capable hosts.

### 5. DSpark drafter (DeepSeek MTP, token-identical)
- **Disposition:** Adapt/integrate behind spec API with identity verification and `KINDI_SPEC_LOG`.
- **Gate:** token-identical vs greedy + paired acceptance/step-time (break-even, CIs).

### 6. DSpine drafter (27B block, token-identical)
- **Disposition:** Port/integrate with strict verify.
- **Gate:** token-identical + paired acceptance/latency.

### 7. Speculative decoding correctness/perf fixes (upstream changelog)
- **Local:** `spec.py`, `spec.cu`, `speccheck.py`, `tools/specbench/` present — **diff TBD**.
- **Disposition:** Adopt/adapt (correctness first), preserve fork research hooks.
- **Gate:** spec selftests/bench gates, token-identical, paired acceptance/timing.

### 8. n-gram/on-policy acceptance toward 80% (fork goal)
- **Local:** `thoughts/active/spec-decoding-onpolicy.md`, `docs/SPEC-*`, `tools/specbench/`, datasets context (`B:\datasets`) — **baseline rerun TBD**.
- **Disposition:** Execute iterative research→implement→gate (no deferral).
- **Gate:** paired acceptance/wall-time, 95% CI, token counts, manifests; workload-scoped claims.

### 9. `/v1/tokenize`, `/v1/detokenize`
- **Local:** `server.py` present — **TBD**.
- **Disposition:** Adopt/adapt + API tests.

### 10. Session/priority/progress/save-after-turn & server UX
- **Disposition:** Adapt + integration/soak tests.

### 11. Windows installer (WSL2) & container images / docker
- **Local:** `docker/`, `install.sh` present — **diff TBD**.
- **Disposition:** Adapt for reproducible CPU/AVX2 runs (nyx/lyre N100), keep native Windows workable.

### 12. CUDA kernels, sampling, tool-calling, Qwen3/shared fixes
- **Local:** CUDA/TC/Gemma4 modules present — **audit each hunk TBD**.
- **Disposition:** Adopt shared fixes, mirror invariants to CPU, retain/adapt CUDA where relevant.

### 13. `tools/install_dsv41.sh` & checksummed install/verify
- **Disposition:** Port/adapt with integrity checks, docker-runnable.

### 14. NUMA / `--rowsplit` / affinity / physical-core tuning
- **Disposition:** Port/implement (Linux + best-effort Windows), aligns with P6.

### 15. Quant/format/flag alignment (`--flags 160`, UD-Q4_K_XL, ternary formats)
- **Disposition:** Adapt/port + conversion/likelihood/functional parity checks.

### 16. TokenSkipping (ACM 10.1145/3787330.3787361) — KV key-norm pre-storage pruning (requested eval)
- **Disposition:** Research+implement behind flag+gate (orthogonal to spec acceptance); paired long-context memory/latency/quality.
- **Note:** full paper details TBD (PDF access limited earlier).

### 17. Hotspot rewrites in C/Rust (AVX2/FMA), profile-driven
- **Local:** `kcpu.c` present — **profiling TBD**.
- **Disposition:** Selective parity-gated rewrites (MoE dispatch/dequant, KV/cache, slab IO, spec verify); no wholesale rewrite.

### 18. Intel i9 Ultra / NPU / iGPU / OpenVINO GenAI comparison & tuning
- **Disposition:** Execute measured comparison harness (OpenVINO GenAI/toolkit), prefill/decode separate; feed presets.

### 19. nyx & lyre (N100, docker) end-to-end validation
- **Disposition:** Execute with recorded commands/env/metrics/CIs/limitations.

### 20. All other upstream 0.6 deltas (docs, minor APIs, refactors, metadata)
- **Disposition:** Audit every remaining hunk/file to closure (**no untriaged files**).

## Evidence log (append as work proceeds)
| Date | Commit/HEAD | Item | Evidence (command, corpus, tokens, metric, 95% CI) | Not run / limits |
|---|---|---|---|---|
| 2026-11-14 | TBD | Triage scaffold created | docs created in-session; no diff/tests executed (tool timeouts) | git fetch/diff, reads, selftests, remote runs |

## File-level triage (generated)
- Generated: `docs/upstream-0.6-triage-filelevel.md` (280/280 files from `docs/upstream-0.6-name-status.txt` enumerated and classified with dispositions/actions; **hunk-level review pending per file**).
- Evidence snapshot: upstream `dce89df` (0.6.0), local `HEAD c434627`, `docs/upstream-0.6-stat.txt` = `280 files changed, 41333 insertions(+), 41275 deletions(-)`.
- Key finding: local `kindi/moe.py` is moe-check/paging benchmark, not upstream placement planner; upstream planner integrated as `kindi/moeplan.py` (selftest ok).
