# Dataset Request: SteerDistill-style training & eval for Kindi (spec drafting + quantized-agent recovery)

**Date:** 2026-11-14  
**Branch:** `freebuff/i-am-making-a-branch-of-this-to-support-intel-cpu--5b5aa0d9-f359-4bae-960d-4e41966d24c5` (kindi-intel fork)  
**Status:** request/spec — **no dataset built or trained on yet**; all resulting gains must be measured with paired gates (95% block-bootstrap CIs, per-token/per-turn deltas, explicit token/item counts, task/outcome metrics). Perplexity is not an acceptance test.

## Purpose

Request a dataset (and packaging contract) to (1) improve speculative drafting / acceptance for local CPU inference in Kindi (n-gram/spine + future lightweight/learned drafters) and (2) enable **SteerDistill-style** recovery of quantized/ternary agent behavior on coding, math, science, and tool-use tasks.

**Primary references (read before building):**
- SteerDistill (arXiv:2611.13410, 2026-11): *Quantizing LLM Agents via Closed-Loop Teacher Steering*. Closed-loop: locate behavioral divergence (student vs successful full-precision reference by **environment transitions**), restore pre-error history/state, frozen BF16 teacher issues structured steering prompt, student retries and executes, teacher refines from **execution feedback**, retain **locally verified** corrections (even if task unsolved). Distill unguided student to match **steered student at corrected turns** (forward KL) and **teacher elsewhere** (reverse KL). Repo: https://github.com/air-embodied-brain/SteerDistill
- Draft-OPD (arXiv:2605.29343, 2026): on-policy distillation for speculative draft models — target-assisted rollout with error-position collection, replay, acceptance-aware objective; OPD prompt pool example 16K (GSM8K-train 2K, MATH excl. MATH-500 5K, AoPS 4K, CodeAlpaca 5K), **responses generated online by target** (not static refs only).
- Domain-draft SFT/distill best practices (e.g. arXiv:2503.07807): offline KD/forward-KL strong for domain draft models; domain-matched data matters.

**Local constraints & measured context (inform sampling, do not assume):**
- Bonsai 2B v2 (`B:/models/packs/bonsai-2b-v2`, 24 layers, 6 attn/18 GDN, dense): nyx Ultra 9 285H decode ~63 tok/s plain (6P pinned), `step2` fused pass amortization currently poor on nyx (B0: GEMV fusion ~1.45×/pair ok but ~20.2 MB GDN snapshot + orchestration overhead dominates) — spec win needs lower `t_step2/t_step` and/or higher acceptance; token-identical verify required.
- n-gram drafter (nmax=4): acceptance ~0.51–0.72 by workload (pycode/docs/prose measured slices); **longer contiguous suffix alone gave no gain** on a low-repetition pycode sample (A1 sim 0.508→0.508) — prioritize repetition-heavy, templated, tool/schema, and editing traces for spine/lookup gains; test p-gram/skip/static-spine hypotheses.
- Intel Ultra AI PC target: OpenVINO **toolkit/GenAI** (`openvino_genai`), CPU P-cores + iGPU (prefill/XMX, BW parity for decode on nyx) + NPU (`/dev/accel`) for aux/static/drafter-only if sync << verify (unprobed). Do **not** assume OVMS as the integration path.
- Quant/ternary: ternary re-quant of non-ternary MoE sources can be catastrophically lossy (measured elsewhere on branch); SteerDistill is directly relevant to recovering W4A16/W4A8/W2A16/ternary agent behavior.

## Deliverables requested

1. **Training set(s)** in JSONL (or sharded JSONL/Parquet) with schema below, split by purpose.
2. **Held-out eval set(s)** (never used for training/calibration/distill prompts), stratified by domain/task type/difficulty.
3. **Manifests:** `manifest.json` per split with counts, token/item stats, source provenance, license/PII notes, contamination/decontam checks, and generation config (teacher/student models, decoding, env versions, seeds).
4. **Decontamination report:** overlap checks vs target evals (HumanEval/MBPP/SWE-bench subsets used, MATH-500, GSM8K-test, BFCL/τ²/WebShop/ALFWorld/SearchQA evals as applicable, and any internal holdout). **HumanEval remains eval-only.**
5. **Optional but valuable:** on-policy target continuations/logprobs hooks metadata (prompt ids, model id, decoding params) so draft-OPD/acceptance-aware training can regenerate rollouts if needed.

## Prompt to give the dataset builder

Copy the block below to the dataset builder:

---
**Dataset build request — “Kindi-SD-Spec v0” (SteerDistill + speculative-drafting support)**

Build training and held-out eval datasets for (A) SteerDistill-style quantized-agent behavioral correction and (B) speculative-drafting acceptance/domain adaptation for a local CPU LLM runtime (Kindi, Bonsai/Qwen-class, greedy and low-temp decode). Prioritize **execution/tool/environment verifiability, on-policy relevance, and domain coverage** over raw size.

### A. SteerDistill agent-correction data (primary)
Goal: produce **locally verified behavioral corrections** at divergent turns, plus clean supervision elsewhere.

**Tasks/environments (cover all four, balanced; include tool-using and multi-turn):**
- **Coding/agentic coding:** edit/debug/test loops, repo navigation, shell/tool calls, JSON/tool schemas, API usage, code review fixes. Include tasks where failure is “overlooked requirement/env condition” (wrong path/cwd, missed constraint, empty/partial file, wrong test target, schema mismatch).
- **Math:** stepwise problem solving with verifiable final answers; include GSM8K-train-style, MATH-train (exclude MATH-500 from train), AoPS/contest-like where licensed; programmatic or exact-match verification.
- **Science:** short multi-step reasoning with checkable facts/calculations/units (physics/chem/bio/CS fundamentals); prefer verifiable answers or rubric+checker.
- **Tool-use / structured action:** BFCL/τ²-style function calling, stateful multi-turn tool sequences, retrieval/search-style QA with evidence, form/JSON completion.

**Collection protocol (per SteerDistill):**
1. Run a **student** policy (quantized/perturbed or weaker checkpoint) to produce rollouts; keep full histories, tool calls, observations, env states/transitions.
2. Obtain a **successful reference** trajectory for the same task+initial state when possible (stronger/BF16 teacher or verified gold solution trace). Align by **environment transitions** (state/result equivalence), not token equality.
3. At first behavioral divergence `t*`: restore pre-error history+state; frozen **teacher** emits a structured steering prompt `G` (what was overlooked: task requirement/env condition; when guidance applies; corrective rule). Student retries conditioned on `G`, executes action; if verification fails, teacher refines `G` using execution feedback (budget k attempts, record all). Mark **locally verified** when resulting transition/info matches reference (or passes deterministic verifier).
4. Retain verified corrected turn (response + `G` + verification evidence) and continue rollout unguided; if task still fails, realign and repeat until success / no divergence locatable / budget exhausted. **Retain corrections even if terminal task remains unsolved** (label outcome).
5. For each retained trajectory record supervision targets: **steered-student target** at corrected turns (context `c` without `G`, target conditioned on `c,G`) and **teacher target** at other turns (same `c`, no guidance).

**Minimum fields per example/turn (JSONL):**
```json
{
  "id": "...", "split": "train|dev|eval", "domain": "code|math|science|tool",
  "task_id": "...", "env": {"name":"...", "version":"...", "initial_state_hash":"..."},
  "history_before_t": [...], "turn_index": 0,
  "student_response": "...", "student_action": {...}, "student_transition": {...},
  "reference_response": "...", "reference_transition": {...},
  "is_divergence": true, "is_corrected": true, "correction_attempt": 1,
  "steering_prompt_G": "...", "teacher_feedback": "...",
  "verification": {"method":"env_state|unit_test|exact_match|schema", "passed": true, "evidence": "..."},
  "terminal_success": false,
  "supervision": {"type":"steered_student_fkl|teacher_rkl|none", "context_no_guidance": "...", "target_conditioning": "c|c,G"}
}
```
(Adapt to your storage; preserve the semantics: pre-error context, G, execution feedback, local verification, and turn-level supervision label.)

**Scale/shape targets (v0, adjustable but state actuals):**
- ≥20k corrected-turn records total across domains (with full attempt traces), plus matched non-divergent/continuation turns for RKL supervision; stratified so coding/tool ≥40%.
- ≥2k held-out eval tasks (disjoint task ids/prompts/env seeds) with outcome verifiers; report Pass@1/Pass@4-style turn/task metrics where applicable.
- Include W4A16-like and stronger-perturbation subsets if feasible (label quantization/student config) to stress behavioral-divergence modes.

### B. Speculative-drafting / acceptance-support data (secondary, same build pass if possible)
Goal: corpora/prompts that improve **next-token proposal acceptance** (token-exact verify) and train/eval lightweight drafters or static spines.

- **Repetition/templating-heavy:** code edits, boilerplate, JSON/tool schemas, config/CLI transcripts, multi-turn agent logs where variables/paths repeat, doc/code mixed sessions.
- **Domains:** coding, math (worked solutions), science (structured explanations) — prompts that elicit predictable continuations and n-gram/p-gram structure.
- **On-policy continuations:** for sampled prompt pools, include **target-model greedy/low-temp continuations** (model id, tokenizer, decode params) so draft alignment/acceptance-aware training is possible (Draft-OPD style: online/recorded target responses, not only static gold).
- **Static-spine source corpora:** cleaned domain text/code/token-id shards (with provenance/licensing) suitable for building suffix structures at convert-time; include coding + tool-schema + math/science subsets.
- **Eval:** fixed prompt suites with measured baseline acceptance/opportunity (report n-gram n=1..4 hit rates, repetition stats) and held-out domains.

### C. Local AI coding session mining (user-approved, privacy-preserving)
Mine local AI coding sessions/logs to create realistic agent traces (Claude/Cursor/Codex/IDE/terminal agent transcripts available locally):
- **Extract:** user goal, environment/tool observations, model plans, tool calls+results, edits/diffs, test/build outputs, retries, final outcome — as multi-turn trajectories.
- **Redact:** secrets/keys/tokens, credentials, private URLs/internal hostnames, PII, proprietary payloads not cleared for training; replace with typed placeholders (`<SECRET>`, `<PATH>`, `<INTERNAL_HOST>`). Keep structure and failure modes.
- **Label:** success/failure, verified by execution where possible (tests/build/lint ran) vs heuristic; mark unverifiable.
- **Output:** same trajectory schema + `source="local_session"` and redaction manifest. **Do not include raw secrets; quarantine any item that cannot be safely redacted.**

### D. Quality, splits, and reporting
- Deterministic, scriptable preprocessing; fixed seeds; document tokenizer/model versions.
- Stratified splits by domain, difficulty, and divergence type (missed requirement vs env misread vs schema/path/state error).
- Decontam against all eval/benchmark sets named above; drop/leakage-report overlaps.
- Provide summary stats: #tasks, #turns, #corrected turns, correction success rate, avg attempts-to-verify, token lengths, domain mix, and per-split hashes.

**Deliver as:** versioned dataset bundle + README + manifests + decontam report.
---

## How this fits the Kindi pipeline (integration/debug plan)

- **Spec drafting:** use (B) + mined coding sessions to build/eval static corpus spine and acceptance-aware drafter experiments (A1/A3/A4 in `docs/SPEC-RESEARCH-2026-11-13.md`), gated by tok/s and token-identical output on fixed corpora (medians, ≥3 runs).
- **Quantized/ternary agent recovery:** use (A) to run SteerDistill-style distill on a BF16 teacher → quantized/ternary student for agentic tasks, evaluated on paired outcome/Pass@k and (when applicable) P2/funcscreen — **never** claim recovery without a measured delta/CI.
- **Tooling/OpenVINO:** target OpenVINO **GenAI/toolkit** runtime experiments on Ultra AI PC (CPU/iGPU/NPU) for prefill or drafter placement only where measured (NPU drafter sync << verify; decode verify BW parity on nyx measured) — separate from OVMS.

## Handoff

- **This file (complete path):** `E:\viber_coding\freebuff\kindi-fork\docs\DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md`
- **Related:** `docs/SPEC-RESEARCH-2026-11-13.md`, `docs/PLAN-CONTINUATION-2026-11-12.md`, `docs/ADVANCED-EXPERIMENTS-2026.md`, `docs/AUTORESEARCH-LAB-2026.md`, `DOING.md`, `TODO.md`, `masterplan.md`.

## Not run / limits

- No dataset generated here; no SteerDistill training/distill executed; no new acceptance/tok/s benchmarks beyond those already recorded in `docs/SPEC-RESEARCH-2026-11-13.md`. Local session-mining requires user-approved access and redaction tooling not executed in this turn.
