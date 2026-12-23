# Phase 0 triage and experiment plan (2026-11-15)

Continues from `docs/phase0-execution-status-2026-11-15.md`. Branch target: capability-preserving upstream 0.6 reconcile for Intel CPU/AVX2 (no AVX-512, DDR4, Windows/Linux), lossless/measurable import, MoE/streaming/spec/CPU optimization. **No model packs, no CUDA, no `B:\datasets`, no nyx/lyre access, no running-experiment logs in this session**; results below are code/diff analysis and gates only (not measurements).

## 1. Verified baseline (this turn, no code changes)
- `python -m tools.selftest` → **133 ok, 1 skipped, 0 failed** (RC 0, 92.9s) at session start; tree unchanged functionally since status doc.
- `kindi/cache.py` retains fork `Runner` APIs required by fork `server.py`/tools: `spec_begin/spec_next/spec_stop/step` present; also has upstream-aligned turn-save additions (`Turns`, `PINNED/_host_ckpt`, `_set_host/_host_rows`, `turn_end`, `prepare(...,session)`, boundary/session tracking). `kindi/server.py` calls both `eng.spec_begin` and `runner.spec_begin/spec_next/spec_stop`, and `runner.turn_end()` in `finally` — **runner spec APIs must remain** until server/speccheck/specbench are reconciled together.

## 2. Per-file hunk triage (upstream 0.6 diffs vs fork)

Legend: **KEEP FORK** = reject upstream hunk(s) that remove/replace fork capability; **ADAPT** = reimplement intent compatibly; **ADOPT** = low-risk compatible uptake; **DEFER** = needs deps/assets/wiring or breaks contract. All adopted/adapted changes require `py_compile`/targeted selftests and, when assets exist, token-identical + paired 95% block-bootstrap CI (same tokens/order, per-token Δ, token count & corpus stated). **No "lossless" claim before P2 functional screen.**

| File (diff) | Hunks/size | Fork-critical dependencies / risk | Default decision | Rationale & first slices |
|---|---:|---|---|---|
| `kindi/cache.py` (726, 17) | 17 | `Runner.spec_*`, spec-log/gating, `server.py`/`speccheck.py`/`tools/specbench`; image/chunked-prefill paths may be upstream-only | **KEEP FORK APIs; ADAPT intent** | Intent largely in-tree (Turns/turn_end/session/prepare/enforce/victim/host_ckpt/fingerprint). Do line-by-line signoff: keep runner spec methods + fork cancel semantics; reject incompatible image/chunked-prefill encode paths; ensure `turn_end` snapshots state safely without breaking active request. Gate: selftest now; token-identical cache/resume/spec later. |
| `kindi/spec.py` (1001, ~34/41) | 34 stated / 41 heuristic | Fork: cupy-guard, lookup opt-in, spec-log/gating, token-identical; upstream makes `cupy` unconditional, adds `mtp/dspine/tcp`/TC/Pascal/HP/auto-spec/layout coupling | **KEEP FORK core; ADAPT selective, mostly DEFER** | Reject: unconditional `import cupy`, wholesale TC/HP/Pascal/FD/layout/graph/auto-spec rewrites, mtp/dspine integration hunks until deps/wiring/flags verified. Review per-hunk for portable fixes only (docstrings/constants isolated from deps, guard-preserving). **Do not merge mtp/dspine imports/calls without flag+dependency plan.** Gate: `py_compile`+selftest each slice; token-identical (CUDA+pack) before any spec behavior claim. |
| `kindi/cpu.py` (1153, 4) | 4 | Fork CPU path, pair/paging/quant/layout experiments, Windows/AVX2 focus, possible expert/paging hooks | **KEEP FORK** | Upstream removes/restructures large fork-relevant CPU/paging/kvq/layout machinery (diff shows heavy deletions around packing, expert paging, cache formats, spec plumbing). High regression risk to fork capabilities and perf work. Only ADOPT tiny, obviously-safe portability fixes if proven isolated. Gate: cpu selftests/tools if present + full selftest; perf claims require paired measurement. |
| `kindi/engine.py` (169, 9) | 9 | Weight loading, rope/scaling, KV/kernel selection, pack format compatibility with fork packs | **KEEP FORK / ADAPT selectively** | Upstream shifts to `file_to_card`, drops packio/rope handling patterns and changes kernels/load paths; fork packs/pipelines differ. Accept only hunks that are format-compatible and do not regress fork import/rope/KV behavior. Gate: load/generate smoke on available packs + selftest. |
| `kindi/convert.py` (493, 6) | 6 | Fork conversion pipeline (pack_format2/dscale/pcodes/rope/Q1/catalog/moeconv routing), research artifacts depend on it | **KEEP FORK pipeline** | Upstream strips paircodes/dscale/rope-override/arch-catalog/MoE-requant handling and reverts behaviors fork relies on. Keep fork; only ADOPT additive arch support if guarded and non-breaking. (Already added guarded `lightning_cli`/`nanbeige_cli` optional routes.) Gate: convert/selftests for touched paths; paired likelihood/functional checks for any quant/pack-affecting change. |
| `kindi/server.py` (678, 17) | 17 | Fork generate loop uses `runner.spec_*` + `eng.spec_*`; upstream adds scheduler/ContextOverflow/dry-run/tokenize/detokenize/RLock/background/yielding | **ADAPT incrementally, DEFER high-coupling** | Keep current fork request path contract. Safe/adoptable in slices: explicit `ContextOverflow` semantics & early prompt checks, `/tokenize`/`/detokenize`/richer `/v1/models` *if* wired to fork tokenizer/engine without breaking generate; additive `head_active`/progress/drafting helpers. Defer scheduler/background-yield/RLock-wide refactor and wholesale generate rewrite until runner/eng spec+turn APIs unified under test. Gate: API smoke + selftest + streaming/non-stream parity. |
| `kindi/moe.py` (460, 1 large replacement) | 1 | Fork has `moe-check`/kernel-arithmetic validation tooling; upstream replaces with planner/policy (`MoESpec/Usage/plan/Placement`) | **KEEP FORK module; ADOPT as new module** | Do not delete fork `moe-check`. Upstream planner already preserved as `kindi/moeplan.py` (module selftest ok). Future: integrate `moeplan.Placement` into CPU pager/residency behind opt-in flag with deterministic, byte-counted whole-slab reads. Gate: planner selftest/unit invariants + no behavior change when disabled. |

## 3. Staged upstream modules: dependency & wiring plan (CPU-import-safe)

| Asset | Status now | Deps / fork hooks needed | Integration strategy | Gate |
|---|---|---|---|---|
| `kindi/mtp.py`, `kindi/dspine.py` (+ `dspine.cu`, `mtp_heads.json`) | Staged, `cupy` import guarded for CPU hosts | CUDA/CuPy kernels, `tc`/engine/spec hooks, head weight loading, fork `spec.py` API/plan graph expectations | Keep behind explicit flags/env (`KINDI_MTP_HEAD`, `KINDI_DSPINE`, `KINDI_SPEC=mtp/dspine/auto` as upstream intended) only after per-hunk compatible spec/engine wiring; never default-on; preserve token-identical plain path | `py_compile`/import (done), selftest (done), CUDA functional+token-identical acceptance-latency A/B |
| `kindi/moe_cpu.py`, `kindi/moe_cpu.c` | Staged, unwired | Build toolchain (gcc/clang/OpenMP), pack/layout expectations, CPU engine integration points | Treat as opt-in CPU backend experiment; audit ABI/layout vs fork packs before wiring; Windows build path must be explicit | build+unit smoke on Windows/Linux; correctness vs reference on small fixture |
| `kindi/spm.py` | Staged, unwired | Tokenizer/prompt cache interaction, model assets | Flag-gated; validate no impact when off | import/selftest; behavioral A/B with assets |
| `kindi/tcp.cu`, `kindi/tcl.cu`, `kindi/f16p.cu`, `kindi/nbq_mtp.cu` | Staged kernels, unwired | CUDA arch/compile path, matching Python loaders (`tc`/quant/mtp paths) | Do not reference until loader/feature flags and arch guards exist; keep isolated | NVCC compile matrix (sm targets) + runtime kernel selection tests when CUDA available |
| `kindi/lightning_*`, `kindi/nanbeige_*`, `kindi/nbq_mtp.cu` | Staged/partly import-guarded | Pack formats/tokenizers/engine backends (`backend=kindi_lightning/nanbeige` paths) | Guarded CLI/backend routing only (convert/server) with explicit manifests; no effect on existing backends | manifest/load smoke with matching packs; selftest unchanged |

## 4. Hypotheses, methods, gates (requested tracks)

### A. N-gram speculative drafter to **80% success** (per-model, on-policy)
- **Hypothesis:** acceptance is dominated by prompt/domain match and proposal length/verification cost; raising context/domain alignment (on-policy local set from `B:\datasets`) and tuning `KINDI_SPEC`/`KINDI_SPEC_NGRAM` (fork lookup opt-in, `kept(j,n)` feedback) improves acceptance, but latency break-even and correctness constraints may cap gains below 80% for some domains/models.
- **Method:** (1) Build reproducible on-policy eval corpus from `B:\datasets` (document source, size, split, token counts). (2) Baseline: plain greedy + current n-gram/lookup (flag states recorded), token-identical outputs, specbench acceptance rate, drafts accepted, tokens/s, overhead. (3) Iterate: corpus-conditioned tables, window/k tuning, lookup feedback/policy, per-model thresholds; evaluate stronger drafters (MTP/DSpine) only if dependencies wired and behind flags. (4) Control: disable drafter path yields identical tokens/likelihood-relevant outputs to plain path.
- **Gate:** token-identical greedy decoding when spec disabled or on verified accept path; paired runs on same prompt/token stream with **95% block-bootstrap CI** over per-token/step outcomes, report token counts and corpus; declare "80% success" only for a specified model+corpus+config with held-out prompts and full command/env recorded. A failed experiment does **not** by itself prove/disprove hypothesis—record conditions and rerun/ablate.
- **Status:** blocked on `B:\datasets`, target model/packs, runtime.

### B. Intel CPU inference optimization, then OpenVINO (i9 Ultra; **OpenVINO Toolkit/GenAI**, not model runner)
- **Hypothesis:** decode is memory-bandwidth/bytes-per-token bound on AVX2 DDR4 (no AVX-512); wins come from reduced bytes touched, better residency/paging, thread/core affinity to physical cores, and avoiding page-fault/overfetch patterns (cf. masterplan P5/P6 principles), before backend swaps. OpenVINO GenAI may help on supported ops/models/hardware paths but must be compared fairly.
- **Method:** (1) Measure baseline: end-to-end tok/s, TTFT, p50/p99 latency, RSS, bandwidth counters where available, on fixed prompts/models; `tools/bitnet_gemm/stream_probe.py`/prefetch/roofline where applicable. (2) CPU-side low-risk optimizations with A/B (thread pinning policy, mmap/paging behavior, hot-tensor pinning/residency planning via `moeplan` concepts) — each isolated, measured. (3) OpenVINO GenAI prototype path for eligible models on i9 Ultra; same prompts/tokenization/output checks; report unsupported layers/fallbacks explicitly.
- **Gate:** paired before/after on identical machine/state, ≥N runs, report variance/CI where meaningful; correctness parity (token-identical greedy where applicable) before perf claim. No extrapolation from one host to another.
- **Status:** blocked on target hardware/models/build deps for OpenVINO GenAI.

### C. N100 tests on lyre (`ssh zcode` or `zcoder@lyre`, **always docker**)
- **Hypothesis:** low-power memory-bound behavior differs materially; configs that help desktop may regress or be neutral.
- **Method:** reproducible Docker image/command capturing CPU flags, governor, RAM, model/pack hash, commit, env, thread count; run fixed benchmark suite and correctness smoke.
- **Gate:** same paired methodology; archive logs/artifacts; compare against i9/desktop baselines only as separate reported environments (no cross-machine Δ conflation).
- **Status:** blocked on SSH/docker access and assets.

### D. TokenSkipping (10.1145/3787330.3787361) independent gate
- **Hypothesis:** token skipping may reduce compute with acceptable quality loss on some tasks but can harm others; must not be conflated with n-gram/spec acceptance gains.
- **Method:** separate feature flag and eval arm vs baseline and vs spec-drafter arms; same corpus split and decoding settings.
- **Gate:** independent quality/latency/acceptance metrics with paired CIs; report task dependence and failure cases.
- **Status:** blocked (needs implementation wiring + assets).

### E. Lossless import / functional acceptance
- **Hypothesis:** likelihood parity on converted/imported artifacts does not guarantee functional parity.
- **Method:** maintain "lossless on likelihood over N tokens" language only; build/run P2 functional screen (`tools/astvalid` + fixed 40-prompt set where applicable) around import/quant/requant arms (e.g. `moeconv` re-quant packs are lossy by construction per existing docs—screen, do not overclaim).
- **Gate:** P2 pass criteria as defined in repo docs; report unrun checks.
- **Status:** blocked on packs/models/corpora.

## 5. Immediate next code actions (executable now)
1. **`cache.py` closure:** finish line-by-line signoff vs `docs/upstream-hunks/kindi_cache.py.diff`; preserve `Runner.spec_*`, `turn_end`, session/turn behavior; reject incompatible upstream-only paths → `py_compile` + full selftest.
2. **Triage matrices to patches:** produce per-hunk accept/adapt/reject tables for `spec.py`, `cpu.py`, `engine.py`, `convert.py`, `server.py`; land only provably safe/compatible slices.
3. **Wiring inventory:** enumerate exact symbol/flag dependencies for `mtp`/`dspine`/`moe_cpu`/`spm` and required `spec.py`/`engine.py`/`tc` hooks; no enablement without gates.
4. **When assets arrive:** establish token-identical + specbench/on-policy paired baselines (95% block-bootstrap CI, token counts/corpora recorded), then iterate per tracks A–E.

## 6. Commands/artifacts to record for every future experiment
- Commit SHA, dirty state summary, env vars (`KINDI_*`), model/pack hashes, dataset path/split/hash, token counts, prompt ordering, hardware/OS/driver, exact command lines.
- Paired analysis: same tokens/order, per-token delta, block-bootstrap 95% CI (`tools/nll.py`/repo helpers), and limitations/unrun checks.
- Store large outputs under `B:/models/scratch` (or external scratch), not in git; commit findings and small JSON summaries/docs.

## 7. Open risks
- `spec.py`/`server.py` upstream diffs are structurally divergent from fork runtime contract; wholesale adoption likely breaks spec logging/gating and CPU-import safety.
- `cpu.py`/`engine.py`/`convert.py` upstream changes can silently alter pack semantics/perf; preserve fork formats and measure before/after.
- No correctness/perf claims are established in this session beyond existing repo state and passing selftest.
