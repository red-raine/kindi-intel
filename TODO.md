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
