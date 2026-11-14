# TODO (2026-11-12)

## Gates & Baselines
- [x] Bonsai-2b-v2: stabilize prepost template/stop/extraction (pack-derived EOS ids; selftest green; 5/5 probed items pass)
- [ ] Record baseline50/100 JSON on the stabilized harness
- [ ] P2 funcscreen: run control-vs-merge64 separation when packs ready
- [ ] MoE faithful control (H1): routed calibration/refit/distill plan + first gated experiment for qwen3moe

## Accelerators (`docs/ACCELERATORS-2026.md`)
- [ ] A1 K6000: `sm_35` + CUDA 10.2 + CuPy 9.6, token-identity vs CPU engine, then tok/s, then paired NLL
- [ ] A2 K6000 at 288 GB/s: 2B pack, 40 tokens, same prompt as the CPU numbers
- [ ] A3 Arc Pro B50: one ternary GEMV in OpenCL C 3.0 behind a third `gpudrv` shim; achieved GB/s vs 224, kill under ~50
- [ ] A4 Xe2 SIMD8/16/32: restate warp reductions (`__shfl_down_sync` is 32-wide on NVIDIA)
- [ ] A6 `dspine` spec decode port from upstream; gate token-identical + acceptance + tok/s
- [ ] A5 iGPU: prefill offload only (decode is rejected: 4 Xe-LPG cores, no XMX, shares the CPU's DDR5)

## Autoresearch Lab & Infra
- [ ] Wire lab stack (mini-minion/NanoResearch/jitral-scientest/Mecha-Sharness/model-zoo) into workflow
- [ ] Codify autoresearch loop in research.md/log/TSV usage
- [ ] Extend `tools.autoresearch_eval` for prepost/funcscreen integration
- [ ] Colab CLI+OAuth bootstrap and job template (preferred cloud path now)
- [ ] Modal/Kaggle routing notes/templates (already set up)
- [ ] Paperspace optional: keep as secondary; revisit Pro only with concrete measured need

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
