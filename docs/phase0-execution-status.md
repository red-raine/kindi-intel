# Phase 0 Execution Status (updated 2026-11-14)

## Executed / verified in-session
- **Git state captured (verified):** `HEAD=c434627e98724153bb0d497678cd83cd41d13b60`, branch `freebuff/i-am-making-a-branch-of-this-to-support-intel-cpu--5b5aa0d9-f359-4bae-960d-4e41966d24c5` (ahead 19 of origin). Remotes: `gitea`, `origin` (https://github.com/red-raine/kindi-intel.git), `upstream` (https://github.com/ahtx/kindi.git). Working tree dirty with modified `thoughts/active/spec-decoding-onpolicy.md`, `thoughts/references/spec-findings-2026-11-14.md`, `research/lossless-conversion/*` and many untracked artifacts/docs (including `docs/UPSTREAM-0.6-INTEGRATION-PLAN.md`, `docs/upstream-0.6-triage.md`, `docs/phase0-upstream-diff.txt`, `thoughts/shared/`, spec/prepost outputs).
- **Upstream fetched (verified):** `git fetch upstream --tags` completed (RC=0). `upstream/main` = `dce89df` ("Kindi 0.6.0: container images on GitHub's container registry (docs)").
- **Diff artifacts generated (verified):**
  - `docs/upstream-0.6-name-status.txt` — 280 lines (files changed `HEAD..upstream/main` over kindi/tools/docs/docker/scripts/install/README/CHANGELOG/WHY/masterplan/AGENTS/.github).
  - `docs/upstream-0.6-stat.txt` — `280 files changed, 41333 insertions(+), 41275 deletions(-)`.
- **Key structural finding (verified, `kindi/moe.py`):** local `kindi/moe.py` is `moe-check` (MoE FFN correctness probe + paging/residency benchmark; uses `Engine(..., expert_resident=...)`, `enable_paging`, `pcodes.bin`/trit staging). Upstream 0.6 `kindi/moe.py` is a **different module/purpose**: shared placement planner (`MoESpec`, `Usage`, `Placement`, `plan()` for card/host/disk by measured use, per-layer bytes, weighted allocation). Therefore upstream #1 is **not a same-file merge**; it requires introducing/wiring planner capability while preserving local moe-check.
- **Integration step executed (verified):** added `kindi/moeplan.py` implementing upstream-0.6-style placement planner API/semantics adapted for this fork (CPU host/disk mapping noted; deterministic, per-layer bytes, weighted/`KINDI_MOE_WEIGHTED`, min-card, disk spill). `python3 kindi/moeplan.py` selftest: **ok (RC=0)**; `python -m py_compile kindi/moeplan.py`: **ok**.

## Not completed
- **100% hunk-level triage:** `docs/upstream-0.6-triage.md` remains a scaffold/pre-filled by known areas; every hunk in the 280-file diff is **not yet classified**. Name-status/stat exist to drive this to closure.
- **Upstream code integration beyond `kindi/moeplan.py`:** no upstream modules/fixes merged into runtime paths; no dsv41/lightning/dspine/mtp/nbq/moe_cpu additions; no local-vs-upstream reconciliation of `cache.py/spec.py/cpu.py/engine.py/convert.py/server.py` etc.
- **Builds/tests/gates:** only `kindi/moeplan.py` selftest + py_compile run. Module selftests for touched shared areas, `python -m tools.selftest`, MoE/spec functional/perf gates, and nyx/lyre docker runs **not executed**.
- **Baseline cleanliness:** working tree has unrelated/uncommitted changes and artifacts (per git state above); committing/pushing not performed.

## Artifacts produced/updated this pass
- `docs/phase0-execution-status.md` (this file)
- `docs/upstream-0.6-name-status.txt` (280 entries)
- `docs/upstream-0.6-stat.txt` (280 files, +41333/-41275)
- `docs/upstream-0.6-triage.md` (scaffold; needs hunk-level completion)
- `docs/UPSTREAM-0.6-INTEGRATION-PLAN.md`
- `kindi/moeplan.py` (upstream-style planner, selftested)
- `thoughts/shared/research/2026-11-14-upstream-0.6-diff-inventory-and-integration-plan.md`
- `thoughts/shared/research/2026-11-14-phase1-moe-tier-reconciliation-and-next-experiments.md`
- `thoughts/shared/research/2026-11-14-kindi-intel-fork-codebase-map.md`

## Immediate next actions
1. Drive `docs/upstream-0.6-triage.md` to 100% hunk-level coverage using `docs/upstream-0.6-name-status.txt` (classify by area; preserve fork-only expert_merge/specbench/ternary/gate tooling where needed, integrate upstream capabilities/fixes per plan).
2. Compare upstream `upstream/main:kindi/moe.py` planner usage patterns with local residency (`kindi/cpu.py` `expert_resident`/pager, `pcodes.bin`/slab staging) and wire `kindi/moeplan.py` outputs into engine load/residency decisions (CPU host/disk) with parity tests.
3. Diff and reconcile key shared modules (`kindi/cache.py`, `kindi/spec.py`, `kindi/cpu.py`, `kindi/engine.py`, `kindi/convert.py`, `kindi/server.py`, `kindi/config.py`) adopting upstream fixes/features compatible with fork, then run module selftests.
4. Stage upstream model/runtime modules for fork targets (dsv41/moe_cpu/disk streaming, lightning placement hooks, dspine/mtp as applicable) behind flags with CPU-first adaptation and tests.
5. Run gated verification (module `--selftest` → `python -m tools.selftest` as applicable; paired/bootstrap gates with token counts/95% CI; spec token-identical) and record evidence. Do not push unless explicitly requested. 
