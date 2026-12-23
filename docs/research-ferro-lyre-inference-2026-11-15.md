# Ferro (paragontasx/ferro) research + Lyre inference improvement plan (2026-11-15)

## Source (evidence)
- Repo: https://github.com/paragontasx/ferro (cloned for inspection to `B:/models/scratch/ferro`, shallow)
- Metadata: C++, pushed 2026-10-30, 9 stars, topics: c-plus-plus, inference, intel-n100, gguf, llm, embeddings, opencl, llama-cpp, decision-models, self-hosted.
- Description: "Native OpenCL inference engine for Intel N100-class SoCs... on the iGPU. Measured ~2x llama.cpp's own Vulkan backend on the same N100 (2.1-2.3x); OpenAI-compatible server, CPU fallback, bit-exact batch invariance."
- README/bench highlights (read 2026-11-15): single C++ binary, loads GGUF directly; **iGPU by default (OpenCL, int8 DP4A)** with CPU fallback; supports EmbeddingGemma-2, LiquidAI d1-omni, LFM2/LFM2.5, Gemma4 text paths; split-K decode attention (major long-context decode win), fp16/f32/int8 KV options, prefix/snapshot cache, CPU pool parking, continuous batching, OpenAI-compatible `/v1/*` + `/v1/systemone`; extensive parity/benchmark methodology vs llama.cpp on N100 (`bench/RESULTS.md`).

## Applicability to this fork (kindi-intel)

**Not a drop-in runtime for kindi packs.** Ferro is a GGUF inference engine for specific architectures/models; kindi here uses custom ternary/pack artifacts (`.kindi` packs, `kindi_pack.json`, custom kernels `kcpu.c`/`kindi/cpu.py`, MoE/ternary pipeline, spec/n-gram/MTP components). Ferro cannot directly execute bonsai-*.kindi packs.

**Relevant as:**
1. **Companion engine on Lyre for GGUF workloads** it supports (embeddings/decisions/LFM2.x/Gemma4 chat where model+format match) — can materially improve those inference tasks on the same N100 if iGPU path is enabled.
2. **Technique/measurement transfer** to kindi CPU/GPU work: split-K attention for long-context decode, prefix/snapshot caching semantics, worker parking to avoid idle CPU burn in shared power budget, int8 DP4A/VNNI utilization focus, exactness/batch-invariance discipline, benchmark protocols comparing against llama.cpp baselines.
3. **CPU-path insight:** ferro/llama.cpp notes highlight AVX-VNNI int8 dot advantage on N100-class CPUs for GGUF-style Q8 paths; kindi's CPU kernel tier/packing is different (ternary/bit-sliced) — opportunity to evaluate VNNI/AMX (N/A) or int-dot microkernels only where format-compatible (hypothesis, needs measurement).

## Lyre host profile (measured 2026-11-15, `zcoder@lyre`)
- CPU: Intel(R) N100, 4C/4T (1 socket), AVX2 + AVX-VNNI + FMA, **no AVX-512**, 15 GiB RAM.
- GPU: `/dev/dri/card1`, `/dev/dri/renderD128` present (Alder Lake-N iGPU expected).
- OpenCL: `libOpenCL.so.1` loader present; `clinfo` absent; `clGetPlatformIDs` returned **-1001 (CL_PLATFORM_NOT_FOUND_KHR), 0 platforms** — **no usable OpenCL ICD/runtime detected** yet. Ferro's headline iGPU gains require a working OpenCL device (Intel NEO/compute-runtime or Mesa rusticl per ferro docs).
- Docker 29.6.2 available; `python:3.12-slim` cached; repo subset + `packs/bonsai-1.7b` synced to `~/kindi-bench/`; `.venv` with numpy 2.5.5 available (pip installs were slow/timed out earlier but numpy now present).

## Experiments / execution status (Lyre, docker-only runs)

### Completed locally (this session, deterministic harness `tools/specbench_cpu_harness.py`)
- bonsai-2b-v2: `kindi/spec.py` 12w/107-185 acc 0.578 [0.474,0.706], agg 1.255x; `README.md` 12w/120-187 acc 0.642 [0.532,0.749], agg 1.233x (speed CI crosses 1.0); `kindi/cache.py` 8w/69-114 acc 0.605 [0.500,0.685], agg 0.962x.
- RSI trace sample (20kB prefix): 8w/86-113 acc 0.761 [0.538,0.908], agg 1.058x (outlier-sensitive per-window mean).
- bonsai-1.7b README 8w: 47-106 acc 0.443 [0.219,0.630], agg 0.821x (1 window null ratio). All token-identical.
- Lookup probe: `KINDI_SPEC_NGRAM=lookup python3 -m kindi --pack B:/models/packs/bonsai-2b-v2 bench-spec README.md --tokens 16 --prompts 2` -> identical 2/2, acceptance 7/14=0.500, 1.095x overall (small N, non-harness path evidence only).

### Lyre (docker, in progress at time of writing)
- Harness run (corrected path): `docker run --rm --cpus=4 -v $PWD:/work -w /work python:3.12-slim ... KINDI_DEVICE=cpu OMP_NUM_THREADS=4 python3 tools/specbench_cpu_harness.py --pack packs/bonsai-1.7b --text kindi/spec.py --tokens 32 --prompt-len 48 --windows 8 --offset 0 --bootstrap-iters 2000 --out out/lyre-bonsai17b-specpy-w8.json` (background). Prior attempt failed: `--text README.md` missing in container cwd.
- **Collect result:** `ssh zcoder@lyre 'cat ~/kindi-bench/out/lyre-bonsai17b-specpy-w8.json'` and compare paired CIs vs local Windows runs (hardware/timing variance expected).

## Hypotheses for improving inference on Lyre

| ID | Hypothesis | Why plausible | Test / action | Risk/cost |
|---|---|---|---|---|
| H-L1 | Enabling OpenCL ICD for iGPU unlocks ferro's fast path for supported GGUF models (2x-class vs Vulkan/CPU baselines on N100 per ferro) | `/dev/dri/renderD128` exists but no CL platforms; ferro built for this exact SoC class | Install/provide ICD (intel-opencl-icd/neo or Mesa rusticl) in container with `--device /dev/dri`, build `ferro-embed`, run `clinfo` + ferro bench on a small supported GGUF (e.g. LFM2.5-350M Q8_0) with matched settings; compare tok/s/latency | Needs packages/root or custom image; GPU driver stack sensitivity (ferro notes NEO vs rusticl differences) |
| H-L2 | Correct CPU affinity/threading (4 physical cores, no HT) improves kindi CPU decode/spec stability on N100 | N100 is 4C/4T; oversubscription/contention hurts small-batch latency | Run harness with `OMP_NUM_THREADS=4`, `taskset -c 0-3`/docker `--cpuset-cpus`, compare aggregate ratio and variance (paired windows/manifests) | Low |
| H-L3 | VNNI-aware kernels could help CPU paths only if data layout matches int8 dot contracts; likely limited for ternary/bit-sliced kindi packs | CPU has `avx_vnni`; ferro CPU gap vs llama.cpp attributed to VNNI int8 dots in GGUF path | Audit `kcpu.c`/`kindi/cpu.py` hot ops and pack formats for VNNI-applicable matvec/matmul; microbench before/after (stream_probe/prefetch_budget style) | Medium dev cost, format-dependent |
| H-L4 | Prefix/cache reuse and request batching ideas from ferro can reduce repeated-prefill cost in kindi server/spec workflows | Ferro reports large TTFT wins from prefix snapshots; kindi has cache/turn/spec machinery | Map ferro cache semantics to kindi `cache.py`/spec flow; prototype additive caching metric hooks, measure on repeated-prefix traces | Integration complexity; correctness/token-identity gates required |
| H-L5 | Speculative decode speedup on Lyre depends more on draft/verify overhead balance than acceptance alone; current CPU path drafts 1 token | Prior runs show speed variance and <1.0x windows despite acceptance | Profile per-window draft vs verify time; test `KINDI_SPEC_NGRAM=lookup` on comparable harness path if wired; evaluate adaptive gating/early-abort with token-identical checks | Need instrumentation |
| H-L6 | Outlier-sensitive timing on short windows inflates CIs; robust aggregates give truer read | RSI run showed 76.7x single-window artifact | Use median/trimmed means + aggregate sum ratio as primary (implemented in harness patch); increase window count/tokens | Low |

## Immediate next actions (prioritized)
1. **Collect Lyre harness JSON** and append paired results to `docs/experiments/spec-ngram-cpu-bonsai2b-2026-11-15.md` (include host, docker image, OMP threads, command).
2. **Run controlled Lyre CPU tuning matrix** (docker-only): `OMP_NUM_THREADS={1,2,4}`, cpuset pinning, same manifest/windows; bootstrap CIs.
3. **Probe OpenCL ICD availability paths** without invasive host changes: try docker image with Mesa rusticl or Intel runtime packages mounted/installed ephemerally and `--device /dev/dri` to run `clinfo` and (if present) build/run ferro on a tiny supported GGUF.
4. **If iGPU CL works:** benchmark ferro on a supported small GGUF on Lyre (prefill/decode) as a validated "improved inference" option for GGUF tasks; document exact commands and comparability caveats.
5. **Kindi-specific CPU work:** instrument spec draft/verify breakdown; audit VNNI applicability in `kcpu.c`; continue Phase 0 low-risk ADAPT slices only with gates.
6. **Scale on-policy manifests** (trace-miner/replays/mini-minion) with deterministic hashing and larger N before any acceptance/speed claims.

## Constraints / claims discipline
- No "lossless" claim without P2 functional screen; this note covers performance/feasibility research.
- Report per-run environment, token counts, CIs, and non-runs.
- Lyre tests executed via Docker where stated; host-native runs (if any) must be labeled separately.
- User authorized installing numpy on lyre; avoid unapproved system-wide changes.
