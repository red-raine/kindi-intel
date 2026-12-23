# TODO (2026-11-12)

## Gates & Baselines
- [x] Bonsai-2b-v2: stabilize prepost template/stop/extraction (pack-derived EOS ids; selftest green; 5/5 probed items pass)
- [ ] Record baseline50/100 JSON on the stabilized harness
- [ ] P2 funcscreen: run control-vs-merge64 separation when packs ready
- [ ] MoE faithful control (H1): routed calibration/refit/distill plan + first gated experiment for qwen3moe

## nyx (Intel Core Ultra 9 285H) - measured 2026-11-13

- [x] Hybrid thread default fixed: `topo_threads()` picks the P-core count, pins, sets `OMP_PROC_BIND=close`; 5.83 -> **63.57 tok/s** (10.9x), 64.33 tok/s in Docker
- [x] Bandwidth measured: CPU 6 P-cores **80.02 GB/s** read, iGPU SYCL **79.12 GB/s** - iGPU adds none, A5 holds
- [x] Gate cost on nyx: **22.37 s** vs 82.80 s local for the same 64-token v1-vs-v2 walk (3.70x)
- [x] kindi runs in Docker on nyx (`rsi/llamacpp-sycl` + host numpy + `--device /dev/dri --group-add 992 --group-add 44`)
- [ ] Time a real prune job end to end (selftest timings only; they are startup-bound)
- [ ] K6000: boot kernel 7.0.14-43 or `sudo dkms install nvidia/470.256.02 -k 7.1.5-finalboss-U1`
- [ ] Decide `-mtune`: `-march=alderlake` and `x86-64-v3 -mtune=alderlake` both measured slower than `native` (sierraforest) in one run each - not a verdict yet
- [ ] Containers on nyx have **no egress**; any future image must be pre-seeded

## Accelerators (`docs/ACCELERATORS-2026.md`)
- [ ] A1 K6000: `sm_35` + CUDA 10.2 + CuPy 9.6, token-identity vs CPU engine, then tok/s, then paired NLL
- [ ] A2 K6000 at 288 GB/s: 2B pack, 40 tokens, same prompt as the CPU numbers
- [ ] A3 Arc Pro B50: one ternary GEMV in OpenCL C 3.0 behind a third `gpudrv` shim; achieved GB/s vs 224, kill under ~50
- [ ] A4 Xe2 SIMD8/16/32: restate warp reductions (`__shfl_down_sync` is 32-wide on NVIDIA)
- [x] A6 killed on nyx (2026-11-13): the shipped n-gram drafter is exact and hits **0.715 acceptance**, and the arm is still **0.643x** because the two-token pass costs **3.131x** a step (local: 1.602x, 1.193x end to end). A wider verify batch or a TMAC GEMV does not fix that - both shorten the part that already batches
- [ ] Re-measure the pass cost at N=4 and N=8 before any future drafter work: the N=8 kill is arithmetic from N=2, not measured
- [ ] A5 iGPU: prefill offload only (decode is rejected: 4 Xe-LPG cores, no XMX, shares the CPU's DDR5)

## Autoresearch Lab & Infra
- [ ] Wire lab stack (mini-minion/NanoResearch/jitral-scientest/Mecha-Sharness/model-zoo) into workflow
- [ ] Codify autoresearch loop in research.md/log/TSV usage
- [ ] Extend `tools.autoresearch_eval` for prepost/funcscreen integration
- [ ] Colab CLI+OAuth bootstrap and job template (preferred cloud path now)
- [ ] Modal/Kaggle routing notes/templates (already set up)
- [ ] Paperspace optional: keep as secondary; revisit Pro only with concrete measured need

## Spec drafting, SteerDistill & Ultra AI PC (2026-11-14)
- [x] Dataset request/handoff authored: `docs/DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md` (SteerDistill arXiv:2611.13410 + Draft-OPD; coding/math/science/tool + on-policy/spec-draft + redacted local-session mining; decontam/eval contract)
- [x] B1a/B1b/B2 (nyx, 2026-11-14): paired probe `tools/specbench/probe.py` — `step2` is **1.52x** one step (20.3 ms vs 13.1), snapshot **0.14–1.64 ms** (not the 13 ms §11 suspected), `rollback` 1.6 ms; `step2` now emits its own `TS` stages (gemv 18.60 of 20.34 ms) and the snapshot copy is spread across threads. §11's attribution withdrawn; B2 answered (fusion already right).
- [x] A0 on nyx: **1.09x** (median of 4 runs, per-prompt median 1.11x) at acceptance 0.74–0.79, replacing the 0.643x single run; `bench-spec` now reports per-prompt ratios, host load and `--offset` slices. Still open: the same walk on {docs,prose,goqa}.
- [x] A3 spike: `tools/specbench/accept.py` — spine ∪ dynamic and longest-suffix both land at **157/192** accepted tokens vs 153 for the shipped drafter, i.e. +1% end-to-end; a static corpus spine is not the lever at p≈0.86
- [ ] A0 (rest): median bench-spec (>=4 runs) on {docs,prose,goqa} with fixed slices; the nyx pycode row is done (1.09x)
- [ ] A1/A3: static corpus spine (convert-time/indexed) ∪ dynamic n-gram acceptance sim on repetition-heavy + code-editing prompts; p-gram/skip-gram sim (token-identical verify)
- [ ] B4: measure pass cost at N=4,N=8 (nyx/local) before wider/tree drafts — needs a `kc_step4` (no N>2 pass exists); the int8 VLUT export bounds cost only, it is not verifiable
- [ ] C1: probe OpenVINO **GenAI/toolkit** (not OVMS) on nyx in pre-seeded docker (`--device /dev/accel --device /dev/dri`), drafter/aux viability + sync cost; iGPU decode-verify rejected by BW parity
- [ ] Design/ingest: build SteerDistill-style train/eval bundle per spec (once delivered) + mine/redact local AI coding sessions; define acceptance/Pass@k gates (paired CIs)
- [ ] Stage lyre (zcoder@lyre, N100 avx2/avx_vnni, docker) with pack+corpus (no egress) for low-power contrast bench

## Compression, Pruning & Conversion
- [ ] P0 guards enforced everywhere; verify
- [ ] H3 progressive prune stages gated
- [ ] H2/H7 mixed-precision & importance-aware allocation (RCO/GSQ/NatScale style, layer/expert residency)
- [ ] H4 dense ternary recovery experiments
- [ ] RCO/GSQ v2: audit `kindi/rco.py`, `kindi/gsq.py`, `kindi/convert.py`; prototype analyze-existing-then-improve pipeline with provenance

## Runtime & Memory
- [ ] H6 layerwise vs resident vs paged profiling (nyx, then sol) with correctness checks
- [ ] Hot/important layer & MoE expert residency/precision policy experiments
- [ ] KV-cache quantization/context research spike (QVAC TurboQuant/ICLR 2026) — capacity gate, not latency eviction

## Reverse Engineering & Upstream
- [ ] learnrea/rea triage llama.cpp
- [ ] learnrea/rea triage Colibri/Strata/AirLLM
- [ ] Gate extracted ideas (contiguous I/O, expert cache, paging, speculative/KV)
- [ ] P-sync: fetch/review latest upstream kindi, merge plan, and Strata patch candidates for RCO/GSQ/GGUF

## Advanced/Experimental
- [ ] model2vec-rs/tokenlearn/ngram2vec/TMAC draft-or-prior spikes (token-identity or paired-gain gates)
- [ ] SemHash dataset curation spike for calibration/distill/eval (leakage-checked)
- [ ] DeepSpeed-MoE-NLG + Unsloth distill feasibility on Colab/Modal/Kaggle (provenance + decontam)

## Scale & Targets
- [ ] LFM3/Qwen3-Flash-Next family spikes
- [ ] Harbor integration plan
- [ ] Intel GPU/NPU/OpenVINO comparison plan (nyx/sol)
- [ ] Sol B50 XPU test when environment ready
- [ ] nyx backend routing matrix (CPU/NPU/iGPU/K6000) by measured workload fit


## Merge-friendliness, wiki & refactor planning (2026-11-15)
- [x] Authored merge/refactor strategy: `docs/MERGE-AND-REFACTOR-STRATEGY.md` (preserve `kindi` naming/API, per-hunk capability-preserving reconcile, no mass-rename/no whole-repo rewrite)
- [x] Created wiki: `docs/wiki/README.md`, `docs/wiki/codebase-inventory.md` (file-by-file grouped inventory + C/Rust/Python triage notes)
- [x] Probed lyre (`zcoder@lyre`, N100 AVX2, Docker 29.6.2 OK) and inventoried `B:\datasets` candidates: `docs/env-and-dataset-findings-2026-11-15.md`
- [x] Phase 0 hunk triage & experiment plan doc: `docs/phase0-triage-and-experiment-plan-2026-11-15.md`
- [x] `kindi/cache.py` 17-hunk provisional intent signoff doc: `docs/cache-hunk-signoff-2026-11-15.md` (spec APIs preserved; runtime/token-identical/parking/turn-resume verification still open)
- [x] Initial core hunk matrices for `spec/cpu/engine/convert/server/moe`: `docs/phase0-core-hunk-matrices-2026-11-15.md` (risk-ordered REJECT/ADAPT/DEFER guidance + gates)
- [x] Intel GPU inference research & plan deltas (ZLUDA experimental/deprioritized; prefer OpenVINO GenAI Toolkit/API for Core Ultra iGPU/NPU; spec strategies/gates): `docs/intel-gpu-openvino-zluda-research-2026.md`
- [x] Planning-only hashed sample manifest from B:\datasets candidates: `docs/dataset-manifests/onpolicy-candidates-sample-2026-11-15.json` (no tokenization/runtime claims)
- [x] Dataset/training-source research (HF Ujjwal-Tyagi collections + local coding/tool-call inventory) and gated usage plan: `docs/dataset-and-training-sources-2026-11-15.md`
- [x] Added ASTRA-SFT-1k (Emperorizzis, Apache-2.0, agentic/MCP tool-use trajectories) to dataset source plan: `docs/dataset-and-training-sources-2026-11-15.md`
- [x] Added HF corpora UltraData-SFT-2605, Superior-Reasoning-SFT-gpt-oss-120b, KodCode-V1-SFT-R1 (CC-BY-NC-4.0), opc-sft-stage2 to source plan; synthesized Bonsai/DSpark/MTP drafter ecosystem in `docs/speculative-drafter-ecosystem-research-2026-11-15.md` (on-policy/target-specific, cost-vs-acceptance, runtime-format constraints)
- [x] Added Qwen/QwQ per-target draft example (`tugstugi/Qwen2.5-Coder-0.5B-QwQ-draft`) to spec-drafter research; plans emphasize per-model drafter pairing + tokenizer/template/runtime compatibility gates

- [ ] Finish `kindi/cache.py` line-by-line 17-hunk intent signoff vs `docs/upstream-hunks/kindi_cache.py.diff` (keep fork `Runner.spec_*`/spec-log APIs) + selftest
- [ ] Per-hunk accept/adapt/reject matrices + minimal slices for `kindi/spec.py`, `kindi/cpu.py`, `kindi/engine.py`, `kindi/convert.py`, `kindi/server.py` with gates
- [ ] Dependency/flag wiring inventory for staged `mtp`/`dspine`/`moe_cpu`/`spm`/CUDA assets (CPU-import-safe, default-off)
- [ ] Build hashed on-policy eval manifests from `B:\datasets` (e.g. `trace-miner/rsi-candidates-20261021.jsonl`, `mini-minion/gauntlet_2k.jsonl`, replays/stage subsets) when model runtime available
- [ ] Lyre Docker reproducible test harness (pinned image, mounted repo/packs/datasets, recorded env/commit/threads) — docker-only
- [ ] Token-identical + specbench paired baselines (95% block-bootstrap CI, same tokens/order, token counts/corpus stated) for 80% n-gram spec target
- [ ] OpenVINO GenAI (Toolkit/GenAI, not model runner) prototype on i9 Ultra with correctness parity gates
- [ ] TokenSkipping (10.1145/3787330.3787361) independent flag A/B gate
- [ ] Any C/Rust port requires mini-spec (interface, parity tests, perf target, build matrix, rollback) before implementation

- [x] `@@`-level REJECT/ADAPT/DEFER annotations for `kindi/spec.py` (41) and `kindi/cpu.py` (9): `docs/phase0-spec-cpu-hunk-annotations-2026-11-15.md` (default REJECT/DEFER, keep fork contracts).
- [x] 2026 spec-decoding research pass (Draft-OPD/on-policy distillation, adaptive draft/verification, acceptance-aware objectives, ngram/prompt-lookup CPU/agent findings) folded into planning.
- [x] Authored `docs/phase0-convert-server-hunk-annotations-2026-11-15.md`, `docs/staged-assets-inventory-2026-11-15.md`, `docs/specbench-and-harness-protocol-2026-11-15.md`.
- [x] Executed & expanded CPU n-gram spec baselines (spec-check PASS; 7 bench-spec runs across bonsai-1.7b/2b-v2, README/spec.py/cache.py/toolhelper, offsets 0/1000/2000; 320/498 drafts accepted overall ~0.643 [0.601,0.685], 36/36 token-identical; net speed 0.669x–1.422x, highly slice-dependent): `docs/experiments/spec-ngram-cpu-bonsai2b-2026-11-15.md`.
- [x] Built deterministic CPU specbench harness `tools/specbench_cpu_harness.py` (manifest windows, per-window metrics, paired bootstrap 95% CIs, JSON) and executed 12-window CI runs: spec.py 107/185 acc 0.578 [0.474,0.706] agg 1.255x speed CI>1.0; README 120/187 acc 0.642 [0.532,0.749] agg 1.233x speed CI crosses 1.0 (`docs/experiments/spec-ngram-cpu-bonsai2b-2026-11-15.md`, `B:/models/scratch/specbench-harness-2b-*.json`).
- [x] Ferro (paragontasx/ferro) researched for Lyre/N100: GGUF+iGPU OpenCL engine (not a drop-in for kindi packs) with applicable ideas (split-K, prefix cache, parking, exactness/bench discipline). Findings/plan: `docs/research-ferro-lyre-inference-2026-11-15.md`. Lyre has `/dev/dri` but OpenCL ICD/platforms currently unavailable (clGetPlatformIDs=-1001); probe container started.
- [x] Additional deterministic harness runs (token-identical): 2b-v2 `kindi/cache.py` 8w acc 0.605 agg 0.962x; bonsai-1.7b README 8w acc 0.443 agg 0.821x; **Lyre docker (N100, OMP=4)** bonsai-1.7b `kindi/spec.py` 8w acc 0.579 agg 0.987x (`zcoder@lyre:~/kindi-bench/out/lyre-bonsai17b-specpy-w8.json`).
- [x] Lookup probe (CLI path, small N): `KINDI_SPEC_NGRAM=lookup` 2 prompts identical, 7/14 acc, 1.095x — not harness-comparable.
- [ ] `@@`-level annotations for `kindi/convert.py` and `kindi/server.py` (identify low-risk guardable slices).

- [x] Prepared lyre (N100, `zcoder@lyre`) bench workspace: synced repo subset + `bonsai-1.7b` pack, cached `python:3.12-slim`; venv created (numpy install pending/timed out). Docker-only benchmark run pending deps-in-container/runtime.
