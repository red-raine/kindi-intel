# Intel GPU inference & speculative decoding research (2026-11-15, synthesis)

**Purpose:** inform fork planning for Intel iGPU / Core Ultra (incl. NPU/iGPU) inference and speculative drafting, in response to user-provided links and current state-of-art. This is a planning/research note, **not** a performance or correctness claim for this repo.

**User-provided references (as given):** oneAPI/SYCL interoperability with CUDA (Intel dev articles), Hothardware note on CUDA-on-Intel via ZLUDA, and `vosen/ZLUDA`.

## 1) CUDA-on-Intel / ZLUDA / SYCL-oneAPI (practical 2026 view)

### Findings (web synthesis, 2026 sources)
- **Native CUDA on Intel GPUs:** not supported; CUDA targets NVIDIA hardware/runtimes.
- **ZLUDA:** drop-in CUDA compatibility layer concept (binary/runtime translation path, PTX-oriented) with **AMD as the mainline/active target** in recent releases; Intel backend is historically explored but not a dependable production path for general LLM/CUDA stacks. Practical coverage for modern ML/LLM workloads is partial, project/maintenance/legal-risk considerations apply (CUDA EULA/toolchain constraints may be relevant for translated outputs—needs legal/product review if ever considered). Treat as **experimental** only.
- **SYCL / oneAPI / Level Zero:** Intel-native heterogeneous programming path. Porting CUDA→SYCL (e.g. SYCLomatic) can migrate large portions of kernels but typically requires manual completion, validation, and performance tuning; portability/perf are workload- and backend-specific. For LLM inference, ecosystem/tool support matters more than language portability alone.
- **llama.cpp ecosystem note (recent reporting):** SYCL backend positioned primarily for Intel GPUs; cross-vendor CUDA/ROCm-via-SYCL support in some tools has shifted—validate per tool/version.

### Implication for this fork
- **Do not plan core inference around ZLUDA.** Keep it as an optional, isolated experiment only if a specific binary-only CUDA artifact must be probed on Intel hardware; expect breakage and no correctness/perf guarantees.
- **Prefer native Intel runtimes/toolkits** for “Intel GPU/NPU” goals: **OpenVINO GenAI / OpenVINO Runtime** (and Level Zero-backed GPU plugin) over CUDA-compat layers. Any SYCL kernel work should be justified by measured gaps vs existing C/CPU path or OpenVINO path and maintained behind clear build/runtime gates.

## 2) OpenVINO GenAI on Core Ultra (iGPU/NPU) — 2026 planning notes

### What it offers (documented/project reports)
- **LLM inference via OpenVINO GenAI** on CPU/iGPU/NPU with model export/IR pipelines (e.g. optimum-intel/OV export), INT4/NF4 compression flows, compile caching, and device selection (`CPU`, `GPU`, `NPU`, heterogeneous patterns in some stacks).
- **Speculative decoding strategies exposed in GenAI/OVMS contexts:** fast-draft (smaller assistant LLM), prompt-lookup/n-gram in continuous-batching contexts, and **EAGLE3** (draft head using target hidden states; highest acceptance potential, training-dependent). Availability/behavior differs by **stateful vs continuous-batching**, device, and model format.
- **Heterogeneous/AI PC patterns:** pipeline-parallel or device-split experiments exist in research/prototypes (e.g. pre-compiled shards across devices/fleets in recent arXiv work), but production integration is non-trivial (shape/static constraints on NPU, KV/state handling, compile times, bandwidth sharing).
- **Measured tradeoffs (community/Intel discussions):** NPU draft can be **slower** than GPU-only for some small draft/target setups (dispatch/compile/shape overheads), while **prefill/TTFT** improvements are possible across runtime versions; results are model/hardware/config specific—must be benchmarked locally.

### Planning guidance (aligned with user ask: “OpenVINO Toolkit or GenAI for Ultra AI PCs, not OpenVINO Model Server/runner” unless specified)
- **Target API/runtime:** OpenVINO **GenAI** C++/Python APIs for local inference integration/prototyping; use Model Server only if an explicit serving product requirement appears later.
- **Experiment design (when i9 Ultra/Core Ultra available):**
  1. **Baseline:** current fork CPU path (AVX2) on same prompts/corpus; record tok/s, TTFT, acceptance (if spec), power/thermals if possible.
  2. **OV GenAI CPU/iGPU:** same model family/quantization intent (or closest supported export), greedy/token policy matched where possible, correctness spot-checks.
  3. **OV GenAI speculative:** evaluate fast-draft and prompt-lookup (if supported in chosen pipeline) before custom-trained heads; EAGLE3 only if a compatible trained head exists.
  4. **NPU:** treat as opportunistic (static-shape/compile constraints); compare end-to-end, not micro-metrics alone.
- **Gates:** correctness/parity checks on fixed prompts (deterministic settings), throughput/latency with hardware/env recorded (driver, OV version, device, power mode). No claim without measurement.

## 3) Speculative drafting / n-gram acceptance (2026 context, for “80% success” goal)

### State of art (synthesis)
- **Model-based drafters (EAGLE/EAGLE-3, MTP, Medusa, DFlash/DSpark-like lines, distilled drafters):** generally highest acceptance/speedups when well-matched and (often) on-policy/distilled; Draft-OPD/DFlash-era results report strong gains but depend on training budget, target, and domain. Training/integration cost is non-trivial.
- **N-gram / prompt-lookup / suffix:** zero/low extra-model cost, competitive or superior in **high-repetition, structured, or prompt-copying** regimes; acceptance is highly corpus- and context-dependent (can be low on free-form prose). Dynamic/gated enablement is standard practice.
- **On-policy alignment matters:** offline-to-online mismatch hurts fixed drafters; on-policy distillation/feedback (e.g. Draft-OPD direction) improves acceptance. (Related but different objective: SteerDistill targets quantized-agent behavior correction, not spec-drafter acceptance.)
- **vLLM/SGLang/OpenVINO GenAI (2026 docs/discussions):** expose n-gram/prompt-lookup, EAGLE-family, MTP, draft-model and adaptive/gating knobs—useful reference for interface/heuristics, but porting requires engine-specific kernels/state handling.

### Hypotheses for this fork (to test, not assumed)
- **H1 (domain):** On **agentic/coding/trace-like** corpora from `B:\datasets` (replays, gauntlet, coding_tool_helper, RSI candidates sampled appropriately), n-gram/lookup acceptance can materially exceed generic prose baselines; 80% global is unlikely without strong context repetition or model-based drafting.
- **H2 (gating):** Per-request adaptive gating (`KINDI_SPEC_GATE*` / rolling acceptance) prevents regressions on low-acceptance segments while preserving wins on repetitive ones—token-identical by construction when fallback is plain step.
- **H3 (on-policy):** Drafter tables/prompts built from **on-policy target outputs** (same tokenizer/template/decoding settings) outperform off-policy/static corpora for acceptance.
- **H4 (OpenVINO path):** For Intel iGPU/NPU targets, GenAI’s native spec strategies may outperform custom fork speculation on that backend—but require export/format compatibility and separate correctness baselines.

### Measurement plan (scientific method)
- **Datasets:** build hashed manifests with fixed splits (train/tune/eval), record token counts, template, decoding params, and corpus/domain. Candidate sources: `trace-miner/rsi-candidates-20261021.jsonl`, `mini-minion/gauntlet_2k.jsonl`, `mini-minion/coding_tool_helper_sft.jsonl`, `traces/replays/*` (sampled), exclude smoke-only sets for claims.
- **Primary metric:** draft acceptance rate and mean accepted length (define precisely: per-draft and/or per-verified-token as used by tool), plus end-to-end tok/s and latency; **paired** runs (same prompts/tokens/order/seed/greedy settings where applicable).
- **Gates:** token-identical output vs plain greedy verifier path when spec is “correctness-neutral”; 95% block-bootstrap CI over per-step/per-request deltas when comparing configs; report corpus and N.
- **Stop/iterate:** ablate n, cache size, gating thresholds, prompt/history seeding, and on-policy refresh; if a hypothesis fails, record condition and pivot (no over-claiming).

## 4) Immediate planning deltas (added)
- Add **OpenVINO GenAI (Toolkit/GenAI API)** track for Core Ultra iGPU/NPU with correctness-first baselines and optional spec strategies; explicitly deprioritize ZLUDA except isolated spike.
- Add **dataset manifest + on-policy specbench harness** as prerequisite for 80% acceptance work.
- Keep all claims gated (token-identical/spec correctness, paired CI, env recorded).

## 5) Sources consulted (non-exhaustive, for traceability)
- User links: Intel oneAPI/SYCL-CUDA interop articles, Hothardware ZLUDA note, https://github.com/vosen/ZLUDA
- Web results (2026): ZLUDA project/status pages and analyses (AMD-mainline, Intel experimental/limited), SYCL/oneAPI portability discussions, OpenVINO docs/discussions on GenAI NPU/iGPU/spec decoding and heterogeneous pipelines, vLLM/SGLang spec-decoding docs, Draft-OPD (arXiv:2605.29343) and related surveys/blogs on acceptance/on-policy distillation. (Exact reproducibility of web snippets depends on retrieval time.)
