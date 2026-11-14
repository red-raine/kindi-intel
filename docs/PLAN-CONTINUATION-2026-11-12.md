# Continuation plan (2026-11-12): lossless / near-lossless pruning, quantization, and ternarization

This document continues the work recorded in `masterplan.md`, `docs/EXPERT-MERGE.md`, `docs/EXPERT-PRUNE.md`, and the 2026-11-11 P2 precondition measurements. It is a backlog and audit note, not a result: every item below is **open unless a paired, intervalled gate says otherwise**, and no item is called lossless on likelihood alone once a functional/outcome screen exists for it.

**Primary goal (branch):** lossless or near-lossless **pruning, quantization, and ternarization** on Intel CPU first, with measured end-to-end behavior preserved after import/conversion. "Near-lossless" must name the tolerance, corpus/token count, and task/outcome metric (paired NLL delta CI, P2/functional pass, and—when defined—the pre/post outcome harness). A sign is not a result; an interval covering zero stays open.

**Expanded goal (2026-11-12):** perfect every part of the pipeline end-to-end using the local lab stack (mini-minion/NanoResearch/jitral-scientest/Mecha-Sharness/model-zoo), the autoresearch skill, cutting-edge 2026 research, and reverse engineering of llama.cpp/airllm/colibri/strata via `leanrea`/learnrea. Target: create an improved final model that is **measurably better than the original** (paired gains in quality/speed/bytes), not just runnable locally. See `docs/AUTORESEARCH-LAB-2026.md`, `docs/REVERSE-ENGINEERING-RUNNERS.md`, `research/lossless-conversion/research.md`.

---

## 1. Measured state (do not re-litigate)

- **Ternary refit (dense, Bonsai/Ingot 27B context):** +0.021 nats over QAT original (split arms measured). Scales alone +0.02143 [-0.02261,+0.07851]; norms/float tensors +0.01881 [+0.00362,+0.06186]; 8-bit retable storage +0.00000. Codes are the hard floor where wrong.
- **MoE pruning (Qwen3-Coder-30B-A3B, 48x128x8, held-out prose/code docs):** 112/128 **+0.0045 [-0.0082,+0.0174]** lossless-within-0.02 (1,785 tokens); 96 **+0.0164 [-0.0023,+0.0356]** not established (also +0.0264 [+0.0036,+0.0482] on 1,270-token corpus — different corpora, not comparable); 64 **+0.0902/+0.0965 class loss** (certified). Super-expert guard (P0) necessary but insufficient at 64. P1 (saliency/entropy) measured: keep uniform mass as established rule.
- **Uniform pairwise merge 128→64:** **+1.0770 [+0.9362,+1.2156]** (1,270 tokens), routing ≤~+0.17, arithmetic dominant. Absorb-96 (heterogeneous, byte-matched to prune-96): **+0.2533 [+0.1803,+0.3209]** vs control, **+0.2269 [+0.1549,+0.2937] worse than prune-96**. Rank-8 residual pre-gate restores median 1.5% of absorbed output difference (not low-rank) — P13 activation-weighted follow-up only remaining merge-side lever.
- **P2 functional screen:** built (`tools/funcscreen`, 40 fixed items, greedy, stored outputs, `astvalid`). Kill property measured (bonsai-2b 32/40 vs shuffled 6/40, −0.65 [-0.80,-0.50]).
- **qwen3moe re-quantisation precondition (2026-11-11, decisive):** ternary-rounding a non-ternary Q4_0/Q2_K source destroys it. 40-token paired ref walk: source 5.6749 → ternary 13.0547 (**+7.3798 [6.6584,8.5821]**) → control pack 13.4931; 1,016 held-out tokens control pack **13.3940** vs source 3.8268 (floor ln 151936=11.93). Control funcscreen **0/40**. **No merge/prune verdict may be read through `moeconv` packs of a non-ternary MoE.** Merged arm `B:/models/scratch/kindi-qwen3moe-merged64-absmean` exists but is not a faithful comparison arm.
- **Rotation before rounding (P10):** measured/parked (mean ~−2.6% weight error, worse on expert matrices; reopen only with early-attention paired NLL walk).

Artifacts: `B:/models/scratch/moe-requant-probe.json`, `pack-nll-control-absmean.json`, `funcscreen-qwen3moe-control.json`, `kindi-qwen3moe-control-absmean/`, `kindi-qwen3moe-merged64-absmean/`, `prune-*.json`, `p11/p12/p13*`.

---

## 2. Audit: pipelines and claims

| Subject | Evidence | Verified now? | Gap / next proof |
|---|---|---:|---|
| **Dense ternary GGUF → kindi pack (qwen35/qwen3 shipped profiles)** | `kindi/convert.py`, `recipes.py`, `docs/QAT-CONVERSION.md`, `docs/PACK-ZOO.md`, packs in `B:/models/packs` (bonsai 1.7b/2b/8b/27b, ingot/refit/retable, scale gates, nll/kl JSONs) | **Partially by existing artifacts** (not rerun this session) | Re-run paired NLL + `tools.funcscreen` (and any located pre/post outcome harness) on representative packs with fresh intervals/token counts; publish a single status table. |
| **qwen3moe GGUF → runnable pack** | `kindi/moeconv.py`, control/merged64 packs load and decode | **Runnable, not faithful** | Requires ternary-trained/refit/distilled MoE source or calibration-aware refit path; then paired NLL + P2/outcomes. |
| **Qwen3-Coder-30B-A3B (local Q2_K GGUFs)** | `B:/models/Qwen3-Coder-30B-A3B-Instruct/*Q2_K*.gguf`, measured as qwen3moe class | **Source present, faithful ternary conversion not done** | Treat as scale-up target after a perfected tiny/small pipeline (faithful refit/distill + pruning/quant/mixed-precision + gates). Not "convert now" without a gateable ternary arm. |
| **LFM3 / LFM2.5** | `B:/models/lfm2.5-1.2b-instruct` present; `recipes`: `lfm2 none yet`; no lfm3 family/profile in convert/archs | **No** | Family spike: tensor/tokenizer/rope/layout audit, profile/mapping, converter path, then gate. GPTQModel LFM3 support is a reference to reverse-engineer behavior/edge cases from, not an import. |
| **Qwen3(.8)-Flash-Next 35B** | External GSQ-RCO/GPTQModel references; `Qwen3-Coder-30B-A3B` is different model | **No working pipeline evidenced** | Identify exact checkpoint artifacts, architecture deltas, quant/calibration requirements; scope as separate family experiment. |
| **GLM-5.3-Flash / MiniMax M3** | `kindi/archs.py`, `docs/IMPORT-CATALOG.md` catalog-only | **No runtime/kernel** | Remain catalog/research until forward kernels, tokenizer/runtime parity, and gates exist. |
| **"1,000 question pre/post importing test"** | No named harness in `tools/`, `scripts/`, `docs/` (repo search); `funcscreen` is 40 items; "1000" in docs mostly context length | **Not found in-repo** | Locate externally (B: datasets, data-miner/exodus/forge, Gitea sidecars) or define/specify: 1,000 prompts, multi-chain thinking, outcome/action scoring, pre vs post import, paired reporting. |
| **Harbor benchmarking** | No integration found | **No** | Add as a benchmark adapter once a faithful pack + serving/eval contract is defined. |
| **Intel GPU / NPU / OpenVINO acceleration** | Engine is CPU AVX2/AVX512 kernels today; OV mentioned as comparison baseline in appendix/masterplan context | **Not implemented in kindi** | Plan and measure, not assume: same-model/same-prompts comparison kindi CPU vs OpenVINO (CPU/iGPU/B50/NPU) and native Intel GPU path experiments where feasible; report tok/s, quality, memory, and correctness. |
| **Layer-by-layer / progressive pruning** | Pruning is budgeted per-layer planning/masking (`tools/expert_merge/prune.py`, P0/P1); `moeconv` streams layer-by-layer for conversion; residual/absorb work is per-expert assignment research | **Partial building blocks, not a unified progressive pipeline** | Consolidate into a reusable progressive/layerwise prune+evaluate loop (cheap early layers first, gate after each stage/budget) reusing `prune`, `prunegate`, route/saliency profiles, and NLL/funcscreen. |

**Note:** "Not supported by the program" is treated as an implementation/research task in this fork, but completion still requires a measured gate.

---

## 3. Research to reverse-engineer and build on (ideas + code/features, measured)

| Source | Features/ideas to steal & reimplement/adapt | Experiment / gate |
|---|---|---|
| **GPTQModel** (MoE, Qwen3 GSQ-RCO, LFM3, routing/failsafe, GGUF/MLX, kernel fixes) | (a) Calibration that observes routed experts / routing-bias and failsafe behavior for MoE; (b) per-expert/per-projection handling and error accounting; (c) Qwen3/LFM3 tensor-layout and tokenizer edge-case checklist; (d) cross-check GSQ/RCO outputs on identical checkpoints where possible; (e) GGUF interop validation tooling. | Implement calibration/routing-aware hooks in our quant/refit path; paired NLL + funcscreen/outcome before/after on same corpus/prompts; document any kernel/layout bug class found. |
| **GSQ (2604.18556v2)** | Learn assignments+scales on calibration activations/output error (not weight-only), local-shift for larger grids, K-quant/GGUF refinement insights; MoE-scale behavior. | Compare against current `kindi.gsq`/lsq/absmean on dense and (once faithful) MoE arms: weight error, activation/output error, paired NLL CI, functional/outcome score. |
| **NatScale (2610.20353v1)** | Contrast-calibrated sensitivities, **joint** gate/up/down output error, budgeted mixed-precision allocation (LP/knapsack) for MoE experts/tensors. | Offline allocator producing per-expert/per-tensor bit/keep/prune/absorb plan; bytes-matched paired walk + P2/outcomes; compare to uniform/prune-only baselines. |
| **BitNet b1.58 fine-tuning/distillation / 1.58-bit FT** | Progressive/recipe-driven ternarization, STE/scale handling, distillation from teacher, capacity retention where needed. | Small-model-first (bonsai/2B-class or smaller) refit/distill-to-ternary experiments; measure convergence, NLL/functional/outcome delta vs source, then scale up. |
| **Rotation/equalization (QuaRot/SpinQuant/DuQuant/GSR context)** | Only where probe/gate justifies (early attention/outlier-clipped cases). | Reopen only with paired early-attention NLL walk showing interval excluding noise; no proxy-only promotion. |
| **Action/outcome-based distillation, self-play, RSI** | Distill on successful actions/outcomes/tool traces, verifier-selected trajectories, iterative self-improvement loops. | Define outcome/verifier metrics first; paired pre/post and against teacher; contamination controls for eval sets (HumanEval/held-out outcomes remain eval-only). |
| **Layerwise / progressive pruning & mixed precision** | Reuse per-layer mass/saliency/output profiles, super-expert guards, RCO byte budgets, staged pruning (coarse→fine) with gates between stages. | Each stage must pass or report paired delta; stop/rollback on regression per kill criteria. |

---

## 4. Faithful ternary MoE path (P2/MoE unblocker)

**Problem:** naive GGUF→ternary re-quant of non-ternary qwen3moe is catastrophically lossy (+7.38 nats, 0/40).  
**Required direction (experiments, gated):**

1. **Refit/distill to ternary** against source logits/hidden states/outputs on calibration data (`kindi/refit.py`-style extension or training/distill loop where needed), preserving routed-expert behavior.
2. **Calibration corpus** aligned with target use (code/math/prose as relevant) and, when applicable, model/CoT-style traces for reasoning-sensitive quantization (per literature warning: domain mismatch collapses tasks).
3. **Mixed precision hypothesis:** keep a budgeted fraction (e.g. ~25%, to be measured not assumed) of sensitive experts/tensors/layers at higher precision (8–16 bit) under exact byte/latency budget (RCO/NatScale-style allocation); compare bytes-matched to pure ternary and to prune-only.
4. **Gate before screening merges:** control (faithful ternary) must be non-floor on NLL and produce meaningful P2/outcome scores; only then run control-vs-merge/prune arms with paired intervals.

---

## 5. Ternary-aware fine-tuning / distillation / pretraining track

Goal: make quantized/ternary models match or exceed originals on chosen outcome metrics, not merely minimize perplexity.

- **Ternary-aware fine-tuning:** train/adapt with ternary constraints or STE-aware objectives (BitLinear/scale handling lessons from `tools/bitnet_qat` and literature) on small models first; preserve eval integrity.
- **Distillation:** teacher→student (larger→smaller and/or fp/bf16→ternary) using logits/hidden/trace supervision; include **action/outcome-based** objectives where tasks are procedural/tool-using.
- **Data:** curated high-quality traces (e.g. Claude-class / other high-quality reasoning traces where legally/operationally available) for pretraining/finetuning experiments; strict train/eval separation and contamination checks.
- **RSI / self-play:** iterative generate→verify→train loops only with deterministic verifiers/outcome scoring and regression gates.
- **Scale-up rule:** perfect and gate on tiny/small model + one complete process, then move to medium (qwen3moe/coder-30b class), then larger. No ungated scale jumps.

---

## 6. Model zoo and evaluation infrastructure

- **Local model zoo of domain-focused agents/pipelines:** define `B:`-backed layout (models, packs, adapters, evals, traces, manifests with hashes/configs/gates) for reproducible domain agents; track provenance and gate results per artifact.
- **Pre/post outcome harness (missing, required):** specify and implement the "1,000 question/prompt" pre-vs-post import benchmark with **multi-chain reasoning and outcome/action correctness** (not just token likelihood). Store prompts, seeds, scoring rules, and results as auditable artifacts.
- **Harbor benchmarking:** integrate/adapter for standardized runs on supported packs/models; report with hardware, threads, context, and quality metrics.
- **Intel + NVIDIA K6000 (oculink) experiments:** measure heterogeneous/offload feasibility where useful; correctness and reproducibility first, speed second.

---

## 7. Intel GPU / NPU / OpenVINO (planned, must be measured)

- **Inventory/targets:** Arrow Lake iGPU, Arc dGPU (e.g. B50 class where available), NPU, CPU via OpenVINO and/or native kernels; document driver/runtime/toolkit versions per machine.
- **Experiments:** same converted/source-equivalent model, same prompts/tokens/decoding settings — compare kindi CPU vs OpenVINO backends vs any native Intel GPU path we implement.
- **Gates:** output correctness/token behavior where deterministic, quality (NLL/functional/outcome) when quantization differs, tok/s, latency, memory/VRAM, and stability.
- **Deliverable:** reproducible scripts/configs and a measured comparison table (no "accelerated" claim without numbers).

---

## 8. Execution order (next)

1. **Establish one faithful, gated baseline end-to-end** on a tiny/small dense ternary model (existing bonsai/qwen3 profile path): rerun/confirm paired NLL + funcscreen + (once defined/found) outcome harness; freeze as reference.
2. **Consolidate layerwise/progressive pruning pipeline** on that baseline: per-layer budgets/saliency/guards, stagewise gates, reusable artifacts.
3. **Make qwen3moe faithful** (refit/distill/calibration + mixed precision budget experiments) so P2/outcomes can separate control vs pruned/merged/quantized arms.
4. **MoE pruning/quant/ternarization experiments** on faithful qwen3moe, then scale method to Qwen3-Coder-30B-A3B Q2_K sources after fine-tuning/distillation prep.
5. **Add LFM3 and Qwen3.x target-family spikes** (reverse-engineer GPTQModel/import quirks), each blocked on a paired gate.
6. **Integrate Harbor + model zoo + Intel accel comparisons** as infrastructure supporting the above, not replacing quality gates.

---

## 9. Evidence/logging rules (unchanged)

- Paired walks, 95% block-bootstrap intervals, explicit token counts/corpora; never compare deltas across corpora.
- Perplexity/weight error/proxy metrics are diagnostics, not acceptance.
- Report what was not run; machine-local large artifacts stay under `B:/models/scratch` (not in git) with commands/JSON cited in docs.
- Commits describe the finding/change; push only when asked.


---

## 10. SteerDistill + spec-drafting continuation (2026-11-14)

- **Dataset request/handoff (authored):** `docs/DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md` (complete path `E:\viber_coding\freebuff\kindi-fork\docs\DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md`). SteerDistill (arXiv:2611.13410, closed-loop teacher steering: env-transition divergence, restore pre-error state, execution-verified retries, retain locally verified corrections; distill unguided: steered-student at corrected turns / teacher elsewhere) + Draft-OPD/on-policy domain drafting references. Builder prompt covers coding/math/science/tool-use, spec-draft acceptance/spine corpora, and redacted local AI coding-session mining, with manifests/decontam/eval.
- **Fork/stack:** this is the `kindi-intel` fork (gitea `lair/kindi-intel`). Intel AI PC core today: hybrid `topo_threads` pinning and CPU AVX2/ternary engine; **OpenVINO GenAI/toolkit** (`openvino_genai`, not OVMS) is the intended Ultra AI PC runtime path for prefill/drafter/aux experiments — no in-core `openvino_genai` integration implemented yet; iGPU decode-verify rejected by measured BW parity (79.12 vs 80.02 GB/s on nyx), NPU present (`/dev/accel`) but runtime unprobed.
- **Spec decode (measured, B0):** on nyx `step2` GEMV fusion ~1.45×/pair but ~20.2 MB GDN snapshot + orchestration overhead yields ~2.19×/step and 0.643× end-to-end at 0.715 acceptance (local 1.193×, 1.602×/step). A1 sim: longer contiguous n-gram gave no gain on low-repetition pycode (0.508→0.508).
- **Next (gated, paired/median where timing):** B1a/B1b isolate snapshot/rollback and non-GEMV overhead (correct step2 timers), B2 microbench `rows8_b2` vs 2×`rows8` (1T/6T), B4 N=4/8 pass cost; A0 median reconciliation (fixed slices/corpora), A3 static corpus spine ∪ dynamic + repetition-heavy/editing eval, A4 p-gram/skip (token-identical); C1 probe OpenVINO GenAI/NPU in pre-seeded docker on nyx (no egress); stage lyre (`zcoder@lyre`, N100 avx2/avx_vnni, no packs/corpora) for contrast.
- **Running experiments:** no active kindi/prepost jobs found in session check; EXP-001 qwen3moe prepost arms (B: `prepost-qwen3moe-*`, `paired-*`) are completed degenerate same-pack harness checks (0/20, CI spans zero) on a ternary-requant control pack (floor) — not a model/distill verdict. Future arms must use non-floor/faithful packs when available, correct template/stop/extraction, and sufficient items/tokens.
