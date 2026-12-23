# Advanced Experiments & Pipeline Phases (2026-11-12)

This document extends `docs/AUTORESEARCH-LAB-2026.md`, `masterplan.md`, and `research/lossless-conversion/research.md`. Every idea is a hypothesis until gated by paired measurements (AGENTS.md).

## 0. Current baseline snapshot
- **bonsai-2b-v2 prepost baseline20** (`B:/models/scratch/prepost-bonsai2b-v2-baseline20.json`, 2026-11-12): **4/20 (0.20)**, 128 greedy tokens/item, 126s. Failures dominated by template/think leakage (`<think>`, repeated `<|im_end|>`), JSON non-emission, and arithmetic/reasoning extraction issues; one code item passed by execution. This is a **format-sensitive baseline**, not a capability ceiling — stabilize template/stop/answer extraction before using as a comparison arm.
- **qwen3moe ternary re-quant floor**: +7.3798 [6.6584, 8.5821] nats @40 tokens, funcscreen 0/40 (`B:/models/scratch/moe-requant-probe.json`). Naive `moeconv` is not a faithful control.

## 1. Distillation, static embeddings, and n-gram/TMAC ideas (experimental)

| Idea | Source | Hypothesis | Gate / Kill |
|---|---|---|---|
| **model2vec-rs + tokenlearn** | https://github.com/MinishLab/model2vec-rs, https://github.com/MinishLab/tokenlearn | Distill/token-learned static embeddings can provide a cheap draft/spine or retrieval/rerank signal for speculative decoding, n-gram priors, or lightweight heads without changing model answers when used only as a draft/verifier aid. | Must be **token-identity** if used in decode path (draft-verify exact acceptance like P7), or paired quality gain with cost reported if used as assistant signal. Kill if no acceptance/quality lift or if it biases outputs. |
| **ngram2vec / n-gram TMAC spine & MoE head** | https://github.com/zhezhaoa/ngram2vec, https://arxiv.org/html/2510.13999v3 | N-gram embeddings/tables can form a cheap spine/cache prior for exact speculative drafts, router hints, or MoE expert-selection priors; TMAC-style table lookup may help CPU-bound draft paths. | Exact-match/spec acceptance rate and tokens/s per workload class; paired NLL unaffected (identity path). For routing hints, compare route fidelity and end-task/NLL with bootstrap CI. Kill if acceptance <30% on target traffic or overhead dominates. |
| **SemHash for dataset curation** | https://github.com/MinishLab/semhash | Semantic dedup/near-duplicate filtering improves calibration/distillation/eval datasets (less leakage, better domain match) for RCO/GSQ/refit/distill and prepost/funcscreen corpora. | Measure dataset stats (dedup rate, leakage checks) and downstream paired gate impact (CI). Kill if no measurable improvement or if it removes needed diversity. |
| **DeepSpeed-MoE-NLG + Unsloth distillation** | https://www.deepspeed.ai/2021/12/09/deepspeed-moe-nlg.html + Unsloth | Use MoE/distillation recipes to recover quality after aggressive ternary/prune/merge (H5) or to train compact/student specialists; run on free/cheap GPU (Colab/Paperspace) when local CPU infeasible. | Only accept with paired pre/post gates (NLL + funcscreen/prepost), dataset provenance/decontam, and cost recorded. Training-heavy — not on i9 CPU; use cluster/Colab. |

**Integration notes:** keep all draft/routing aids behind flags; default off until measured. n-gram/TMAC work complements P7 (exact speculative decoding). Distillation must preserve evaluation integrity (no train-on-test leakage).

## 2. Autoresearcher & Science Labs infrastructure experiments

### 2.1 Compute targets (nyx/sol/cloud)
- **nyx (local)**: ~100 TOPS CPU, ~40 TOPS NPU, ~40 TOPS iGPU, NVIDIA K6000 (legacy CUDA/Kepler-era, limited VRAM/compute) — profile each backend for what it actually accelerates (OpenVINO/NPU/iGPU for inference kernels where supported, K6000 only for legacy/small CUDA experiments if drivers/toolchain viable; expect poor modern-framework support).
- **sol**: Arc Pro B50/XPU/OpenVINO/NPU (see masterplan cluster inventory) — preferred for XPU/OV experiments.
- **Cloud/free tiers (preference: Google Colab now)**: Colab (CLI + OAuth) primary for quick GPU experiments; Modal and Kaggle already set up as alternatives; Paperspace secondary/optional (see 2.3).

### 2.2 Capabilities to add to autoresearcher/science labs
- [ ] **Colab integration (preferred now)**: install/use Google Colab CLI if not present, OAuth setup flow, notebook/job launch templates, artifact sync back to `B:/models/scratch/` or lab storage, reproducible runtime bootstrap (deps, seeds, manifests).
- [ ] **Modal/Kaggle integration (existing)**: document when to route jobs there vs Colab (runtime limits, GPUs, persistence, cost/credits) and add experiment launch templates.
- [ ] **Paperspace integration (optional)**: account setup checklist, environment bootstrap script, job submission template, cost/time logging; only pursue if free-tier availability materially beats Colab for a needed workload.
- [ ] **Backend routing policy**: decide per-experiment backend by measured fit (CPU for gates/small runs, NPU/iGPU for supported inference, XPU/K6000/Colab/Paperspace/Modal/Kaggle for training/distill). Record tokens/s, memory, and correctness per backend.
- [ ] **Layerwise scheduling experiments**: determine when layerwise/offload is best (model size vs RAM/VRAM, disk speed, cache hit rate). Measure throughput, latency, and fault counts.
- [ ] **Memory/importance-aware quantization**: keep most-used and important layers/experts less quantized and resident in memory when budget allows (sensitivity + usage). Same principle for MoE (hot experts higher precision/resident). Gate by paired quality vs bytes/speed.
- [ ] **PostTrainBench read-first follow-through**: after the gated entry is in the pipeline, the next action is the repo README/structure read and then either (a) a concrete adapter plan or (b) a closed mismatch note. Do not run anything from PostTrainBench before that reconciliation.

### 2.3 Paperspace research (DigitalOcean docs, verified 2026-07-13)
- **Plans/machines:** Free $0 (5 GB storage). Free notebook machines on Free/Pro/Growth: **Free CPU (C4, 2 vCPU/4 GB)** and **Free GPU (M4000, 8 GB/8 vCPU/30 GB)**. Pro $8/mo individual (15 GB) lists additional free notebook machine classes (P4000, P5000, RTX4000, RTX5000, A4000) per pricing; Growth $39/mo adds higher tiers (A5000/A6000/A100-80G etc.). Paid compute billed only while powered on; storage/IPs/add-ons billed while resources exist. Machine types reference shows C4 and GPU+ (M4000) specs as above.
- **Constraints:** M4000 is Maxwell-era 8 GB and C4 is small; modern distill/FT support/tooling may be limited. Free-tier sessions/availability and private-workspace rules apply per Gradient docs.
- **Worth it for Pro? (current assessment):** likely **low ROI now** for our use case. Pro's main upside would be access to stronger "free" notebook GPUs (e.g. P4000/RTX4000/A4000 where available) and 15 GB storage, but we already prefer Colab and have Modal/Kaggle set up. Pay/upgrade only if a concrete experiment cannot run on Colab/Modal/Kaggle/sol/nyx and Paperspace free-tier availability is measurably better. Keep $8/mo as optional, not default.

### 2.4 QVAC / TurboQuant context-expansion angle (research input)
- **Source:** QVAC blog "Local AI without memory limits..." (2026-06-01, via web search snippets; page extraction limited in this environment) reports **QVAC SDK 0.12.0** integrating **TurboQuant** (Google Research, ICLR 2026) for **KV-cache quantization**, claiming up to **~5x more context** on-device at similar accuracy with no retraining/code changes in that SDK context.
- **Hypothesis for this branch:** KV-cache quantization/compression (separate from weight quantization) may extend usable context or reduce memory pressure for CPU/MoE inference and layerwise/paged setups, especially on RAM-constrained nyx/K6000 paths.
- **Experiments:** (1) literature+implementation survey of TurboQuant and comparable KV-cache quantization schemes; (2) prototype or integrate behind flag if compatible with kindi engine/KV layout; (3) gate with paired long-context/perplexity/funcscreen deltas, throughput, and memory at fixed hardware. **Kill** if quality loss, incompatibility, or no memory/context win on our targets. Distinct from `P8` "not KV eviction as latency play": this is **capacity/context**, not decode-latency eviction.

## 3. Layerwise & MoE memory/quant optimization (new phase)

### H6: Layerwise execution policy
- **Question:** when is layerwise loading/offload better than resident/paged-expert strategies on nyx/sol?
- **Method:** benchmark resident vs layerwise vs paged-expert (where applicable) across model sizes; vary cache/RAM budgets; measure tokens/s, peak RSS, disk IO, page faults.
- **Gate:** throughput/latency improvement without correctness regression; report hardware and storage (B: HDD vs C: NVMe matters per P6).

### H7: Importance/usage-aware mixed precision & residency
- **Question:** can we keep important/hot layers and MoE experts less quantized and memory-resident to improve quality-per-byte?
- **Method:** combine sensitivity (RCO/GSQ error, activation impact), routing mass/saliency/super-expert flags, and runtime hit stats. Allocate precision tiers (e.g. ternary/int/f16/f32) and residency tiers under byte/RAM budgets.
- **Gate:** paired NLL/funcscreen/prepost vs uniform baseline at equal or lower effective cost; report bytes, residency, and intervals. Kill if gains are within noise or cost dominates.

## 4. RCO/GSQ conversion pipeline v2 (analyze-then-improve)

**Goal:** our own conversion pipeline that, when an existing RCO/GSQ/quantized artifact or plan is available, analyzes it and produces a better one (measured), otherwise builds an optimal plan from scratch.

### Pipeline stages
1. **Inventory & provenance**: detect source format (GGUF, HF/safetensors, existing kindi pack, prior RCO/GSQ manifests), tensor stats, quant types, calibration metadata, and any existing allocation plan.
2. **Analysis**: compute per-tensor sensitivity/error proxies (weight reconstruction, activation-aware where calibration available), size/byte costs, routing/mass importance for MoE, super-expert protection, and hardware fit (nyx/sol target).
3. **Plan synthesis**: generate candidate allocation (precision per tensor/group/layer/expert, residency hints) using RCO/GSQ + budget solver; compare against existing plan if present.
4. **Gated selection**: run smallest cheap proxy first (reconstruction/error), then paired NLL/funcscreen/prepost on promising candidates.
5. **Emit**: pack + manifest with full provenance (`analyzed_from`, `plan_diff`, metrics, gate results).

### Concrete next steps
- [ ] Audit current `kindi/rco.py`, `kindi/gsq.py`, `kindi/convert.py`, manifests and existing `--rco`/GSQ paths.
- [ ] Define manifest fields for "analyzed existing plan" and "improved plan" with evidence.
- [ ] Prototype analyzer that reads an existing pack/GGUF quant plan and reports per-tensor opportunities.
- [ ] Integrate with autoresearch loop (H2/H4/H7) and `tools.autoresearch_eval`.

## 5. Upstream sync & patch integration phase (master plan)

### P-sync: Update kindi and integrate runner patches
- **Objective:** keep branch current with latest kindi repo code and selectively port/steal useful patches (especially from Strata and llama.cpp patterns) for future RCO/GSQ/GGUF model running.
- **Steps:**
  1. Identify upstream kindi remote/branch and current divergence; fetch latest.
  2. Review changes (conversion, pack format, GGUF support, RCO/GSQ, MoE, CPU kernels, paging/cache).
  3. Decide per-patch: adopt now, gate-and-prototype, or ignore with note.
  4. After sync, re-baseline affected gates (convert, load, RCO/GSQ, MoE import paths).



### A. Gateway experiment: PostTrainBench
- **Source:** https://github.com/aisa-group/PostTrainBench and https://arxiv.org/html/2603.24647v5
- **Status:** gated research — past the first GitHub page read, not yet reconciled.
- **What changed this session:** the GitHub page title reframes this entry more sharply than the arXiv title alone. The repo looks like a **CLI-agent post-training task/benchmark** — “Measuring how well CLI agents like Claude Code or Codex CLI can post-train base LLMs on a single H100 GPU in 10 hours” — rather than a generic artifact-benchmark.
- **Why that matters here:** that framing is closer to what the branch cares about than the arXiv HPO-only read, but it also raises the gating question: is this a benchmark we can use to **score a given artifact/setup**, or is it primarily a task for testing **agent-driven post-training**.
- **What the arXiv v5 HTML actually says (so we do not re-litigate it later):**
  - Title: *Can LLMs Beat Classical Hyperparameter Optimization Algorithms? A Study on autoresearch*
  - Core: benchmark LLM-based HPO agents vs classical HPO on an autoresearch-style training-code optimization task under a fixed compute budget.
  - Main read: under a fixed search space, classical methods like CMA-ES and TPE beat LLM agents; code-editing LLMs close part of the gap; the hybrid **Centaur** shares CMA-ES state with an LLM and wins in their experiments.
  - Conclusion read here: LLMs look most effective as a complement to classical optimizers, not a replacement.
- **What the GitHub landing page said this session:**
  - Title: "Measuring how well CLI agents like Claude Code or Codex CLI can post-train base LLMs on a single H100 GPU in 10 hours"
  - Landing-page tag counts this session: PostTrain 151, agent 147, codex 34, post-train 32, benchmark 28, Claude Code 23, CLI agent 17, posttrain 21, Post-Train 10, AGENT 10.
  - Artifact: `research/posttrainbench/github_page_read.txt`.
- **So far the read is consistent with:** the repo and the arXiv paper are likely related but not identical; the repo’s title suggests an agent-task angle that the arXiv paper’s autoresearch framing also touches. That is enough to keep the item **gated** and not pretend we can wire it into kindi yet.
- **Next action:** read the repo README/structure directly, then either (a) build a concrete adapted harness plan for something we can run here, or (b) close it as “not the right tool for this artifact claim,” with the mismatch written down.
- **One concrete tie-in to this branch:** if PostTrainBench is an agent-driven post-training test, the paper's Centaur result is a useful caution for any **agentic hyperparameter/rewrite loop** we might propose here — it would be a complement signal to watch, not a replacement for our gates.
- **Artifact from this session's read pass:** `research/posttrainbench/github_page_read.txt` records the landing-page title and landing-page tag counts used for the gating note.
- **Readiness note:** this entry was copied here as the final write-up, not resolved. The README/structure read has not happened yet, so the item is still **gated**, not done.

### B. Prepost harness stabilization (this session's actual runnable work)
- Harness gained `--apply-chat-template`, `--enable-thinking`, `--reset-to-greeting`, `--no-stop-on-eos`, and an EOS cut on `<|im_end|>` (id 248046 on this pack).
- `tools/prepost/bonsai_preamble.py` deduces and writes the Bonsai-2 assistant greeting prefix to JSON.
- `run_arm` crash fixed: the summary now lives in helpers instead of being left out of scope.
- Selftest still passes: `python -m tools.prepost --selftest` → `prepost selftest: ok`.
- Baseline20 reruns this session: raw-prompt baseline20 was 4/20; the chat-template + greeting-reset + EOS-stop-off rerun was 0/20. So the harness is now reproducible, but the control format is not yet fixed.

### C. Session wrap-up (2026-11-12)

**What got done this session:**
- Prepost harness: refactored into shared `tools/prepost/helpers.py` + `tools/prepost/run_impl.py`; added the new controls above; added EOS cut and the preamble helper; fixed the `run_arm` crash. Selftest still passes.
- Prepost baseline work: reran the baseline20 `--reset-to-greeting` arm and got 0/20, same flavor as the earlier raw-prompt baseline20 run (4/20). The harness is now reproducible; the control format is not yet fixed.
- PostTrainBench: added to the experimentation pipeline as a gated entry in `docs/ADVANCED-EXPERIMENTS-2026.md` and `research/posttrainbench/plan.md`; read arXiv v5 HTML and the GitHub repo landing page this session (title + landing-page tag counts); treated it as a possible CLI-agent post-training task/benchmark and kept it gated pending a real README/structure read.

**What did NOT get done this session:**
- No full gated experiment was completed and written into a doc with an interval/token count this session; the work went into harness stabilization and planning/read-first for PostTrainBench.
- The real PostTrainBench decision (adapter vs mismatch) is still pending the README/structure read.

**Current standing items carried forward:**

- Fix the bonsai control format so baseline20 is a usable control across item families.
- Close the PostTrainBench README/structure reconciliation.
- Then pick the highest non-README, actually-runnable gated item and run it.### D. Infra note on Colab OAuth (from this session's trail)
- Previous hands-on trail in this environment ended on a Colab OAuth roadblock: the CLI helper failed with `AttributeError: module 'google.colab' has no attribute 'auth'` when its code tried to do a Colab-in-Colab auth handshake. Practical implication: any Colab automation here should use the normal Colab user-auth flow (browser-based login / saved credentials) and treat headless-in Colab auth as a known limitation, not retry the Colab-in-Colab path.

### E. Pipeline hygiene reminder
- Every new experiment in this doc is drafted as a gate, not a result. Until it has a paired measurement with an interval and token count, its status stays `gated`, `open`, `killed`, or `not_run` — never `passed` from a single number.
### F. Files changed this session (for the record, not the commit list)

- `tools/prepost/helpers.py` — fixed `run_arm`’s `summarize` call by moving `_summarize`/`_sum_kind` into helpers; added `preamble_ids` into run JSON `flags`.
- `tools/prepost/run_impl.py` — added `--preamble-json` CLI control.
- `tools/prepost/bonsai_preamble.py` — new helper to deduce the Bonsai-2 assistant greeting prefix and write it to JSON.
- `tools/autoresearch_eval.py` — light gate-status writer used for session notes.
- `docs/ADVANCED-EXPERIMENTS-2026.md` — PostTrainBench gated entry; bonsai control-format ticket carried forward; prepost harness stabilization notes; Colab OAuth trail note; pipeline-hygiene reminder; session wrap-up; file list; PostTrainBench read-first follow-through line added to §2.2; PostTrainBench reconciliation step added to §6 priority list.
- `research/posttrainbench/plan.md` — PostTrainBench research entry with arXiv v5 read, GitHub landing-page read, and a readiness note that keeps it gated.
- `research/posttrainbench/read_url_snippet.txt` — v5 HTML read note.
- `research/posttrainbench/github_page_read.txt` — GitHub landing-page title + tag-count read note.


### B. Baseline stabilization & control format
- Latest prepost work this session: harness grew `--apply-chat-template`, `--enable-thinking`, `--reset-to-greeting`, and `--no-stop-on-eos`; EOS cut added for `<|im_end|>` (id 248046 on this pack).
- Bonsai-2 greeting prefix deduced from the chat template: `[248045, 74455, 198, 248068, 271, 248069, 271]` (`B:/models/scratch/prepost-bonsai2b-v2-preamble.json`).
- Latest run shape: 20 items, 128 tok/item, chat-template on, greeting reset on, EOS stop off → 0/20 on this sample and the earlier raw-prompt baseline20 run was also 4/20. This is expected to look format-sensitive; do not treat either run as a capability ceiling until the control format is fixed.
- Next step: commit to one control setting per experiment family and compare apples-to-apples; do not mix bare-prompt baseline20 with chat-template runs and call the delta meaningful.

### C. Gated planning policy
- Keep new items **gated** until a paired measurement exists. Current additions from this session:
  - PostTrainBench eval surface (gated research + prototype)
  - PostTrainBench README/structure reconciliation (gated read-first; next concrete step for this entry)

### G. Quick check this session

- `python -m tools.prepost --selftest` still passes after the harness changes.
- `tools/prepost/bonsai_preamble.py` ran this session and wrote `B:/models/scratch/prepost-bonsai2b-v2-preamble.json` with ids `[248045, 74455, 198, 248068, 271, 248069, 271]`.
- `tools/autoresearch_eval.py` exists as a light gate-status writer but was not used to close any gate this session; it stays available for the next one.

  - QVAC/TurboQuant KV-cache context spike (distinct from P8 latency eviction)
  - RCO/GSQ v2 analyze-then-improve pipeline
  - layerwise/importance-aware quant+residency (H6/H7)
  - draft/embedding/n-gram/semhash/distill ideas remain behind flags, default off

- [x] **First**: stabilize prepost baseline and pick the right control format for Bonsai-2. Harness gained `--apply-chat-template`, `--enable-thinking`, `--reset-to-greeting`, `--no-stop-on-eos`, EOS cut on `<|im_end|>` (id 248046), and a preamble helper. wrap-up: harness is refactored and passes selftest; baseline still looks format-sensitive (`0/20` on the chat-template + greeting reset sample). CONTROL FORMAT NOT YET FIXED — keep that as an open item, not a solved one.

- [ ] **Then**: run the current highest-gated open item that can actually be gated this session. This session did not selectively land one full gate; it shifted the pipeline toward planning/read-first for PostTrainBench and stabilized prepost by making the harness runnable and reproducible. So **‘continue’ now means: pick the highest non-README item we can gate this session and run it**, not just add more plan entries.- [x] Add PostTrainBench to the experimentation pipeline and read it well enough to decide whether it is an adapter candidate or a mismatch. Done this session: repo added as a gated entry; arXiv v5 HTML + GitHub landing page read this session (title + landing-page tag counts); next step is the real README/structure read.

- [ ] Keep all new ideas (distillation, static embeddings, n-gram/TMAC, SemHash, DeepSpeed-MoE+Unsloth, QVAC/TurboQuant, layerwise/importance-aware quant, RCO/GSQ v2, upstream sync) behind flags and **gated** until paired measurements exist.

- [ ] PostTrainBench README/structure reconciliation (next concrete step for the PostTrainBench entry; keep it gated until the README is read).

  3. Merge/rebase carefully; resolve conflicts preserving measured behavior and gates.
  4. Triage Strata/llama.cpp-derived ideas already documented in RE notes into patch candidates (expert cache/paging/contiguous I/O/speculative/KV layout) — implement minimal, gated.
  5. Run repo gates/selftests relevant to touched areas; record regressions/limitations.

- **Gate:** no correctness regressions (token-identity where applicable), existing paired results reproducible or explained, new capabilities measured.
- **Artifacts:** changelog/notes in commit messages and `docs/REVERSE-ENGINEERING-RUNNERS.md` or a sync log.


## 6. Execution priority (near-term)

1. Stabilize bonsai prepost baseline (template/stop/extraction) and run larger paired baseline.
2. Faithful MoE control (H1 routed calibration/refit/distill) before prune/merge claims on qwen3moe.
3. RCO/GSQ pipeline v2 audit + analyzer prototype.
4. Layerwise/H7 profiling experiments on nyx (and sol when ready).
5. P-sync upstream kindi review/merge plan.
6. Cloud/autoresearch infra spikes (Colab CLI/OAuth, Paperspace bootstrap) for distill experiments.
7. PostTrainBench README/structure reconciliation as the next gated read; adapter vs mismatch decision only after that.

All results logged to `research/lossless-conversion/research_log.md`, `autoresearch-results.tsv`, and JSON artifacts in `B:/models/scratch/`.

