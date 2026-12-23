# Dataset & training-source research (HF collections + local `B:\datasets`, 2026-11-15)

**Purpose:** planning inventory for (a) speculative drafter acceptance improvement (n-gram/lookup seeding, distilled/on-policy drafters), (b) agentic/tool-call and coding evaluation/training signals, and (c) capability-preserving import/pipeline validation. **No training, no download, no runtime claim performed.**

## 1) User-provided Hugging Face collections (Ujjwal-Tyagi)

> Links provided: `distillation-datasets`, `agentic-training-datasets`, `rlreason-model`, `coding-datasets` (and collections index). Contents below reflect web-observed collection pages/snippets at time of research; verify licenses, schemas, provenance, and freshness before use.

### Distillation Datasets
- **URL:** https://huggingface.co/collections/Ujjwal-Tyagi/distillation-datasets
- **Observed theme/examples:** reasoning/distillation-style corpora from strong teachers (e.g. Claude Opus/Gemini/GPT/DeepSeek/Qwen reasoning traces, coding/prompt sets; sizes from ~600 to ~45k+ in listed items).
- **Relevance:** potential SFT/distillation material for small drafters or assistants **if** format/teacher-target alignment matches our target model and decoding policy. For speculative drafting, naive off-policy traces often misalign with verifier distribution; prefer **on-policy regeneration/target-aligned** data (cf. Draft-OPD direction) or treat as bootstrap only with measured acceptance gates.
- **Cautions:** license/ToS per dataset, contamination vs eval sets, chain-of-thought leakage/verbosity vs target style, tokenizer/template mismatch.

### Agentic Training Datasets
- **URL:** https://huggingface.co/collections/Ujjwal-Tyagi/agentic-training-datasets
- **Observed theme/examples:** large-scale agent/trajectory corpora (e.g. SWE/terminal/coder trajectories, OpenHands-style traces, Toucan/AgentTrove-like collections; 10^5–10^6+ scale items listed).
- **Relevance:** strong fit for **on-policy-like agentic prompt distributions** and spec acceptance experiments on repetitive tool/code-edit loops; also useful for replay/benchmark construction and stress-testing saved-turn/session behavior. Tool-call format normalization required.
- **Cautions:** environment-specific actions may not replay verbatim; filter to text/decision traces usable for language-model drafting or convert carefully.

### Coding Datasets
- **URL:** https://huggingface.co/collections/Ujjwal-Tyagi/coding-datasets
- **Observed theme/examples:** broad coding corpora (pre/post-training oriented). Local/HF overlap likely; must dedupe.
- **Relevance:** coding-domain drafter seeding, code-completion acceptance tests, and P2-adjacent functional prompt pools (with proper harness).

### RL+reason model (collection)
- **URL:** https://huggingface.co/collections/Ujjwal-Tyagi/rlreason-model
- **Observed theme:** RL/reasoning methods/models/papers mix (collection metadata); not a single uniform training set.
- **Relevance:** indirect (ideas for reasoning/verification loops); any dataset use requires item-level inspection.


### ASTRA-SFT-1k (Emperorizzis) — added 2026-11-15
- **URL:** https://huggingface.co/datasets/Emperorizzis/ASTRA-SFT-1k (companion: `ASTRA-RL-1k`; models `ASTRA-14B/32B-Thinking-v1`; paper arXiv:2601.21558)
- **License/size (observed):** Apache-2.0, ~1k rows (train), text/agent/tool-use trajectories (EN/ZH indicated); parquet on HF.
- **Schema (observed):** fields include `query_info`, `mcp_info`, `graph`, `trajectory` (tool-grounded, multi-step/MCP-oriented agentic traces per ASTRA pipeline).
- **Relevance:** high-quality **agentic/tool-calling SFT trajectories** for (a) on-policy prompt-distribution sampling and spec-acceptance eval on structured tool loops, (b) tool-use behavior baselines, and (c) candidate distillation/bootstrap data after format alignment to target chat/tool template.
- **Cautions:** small (1k) so best as eval/tune seed not sole training corpus; MCP/tool schemas may not match our runtime tools; verify license/provenance, convert/harmonize trajectory format, and measure under paired gates (no quality/acceptance claim without runs). Consider contamination relative to BFCL-style evals if used for benchmarking.


## 2) Local `B:\datasets` findings (inventory, non-exhaustive)

> Scans sampled (some broad scans timed out); paths below are confirmed hits/examples.

### Directly relevant to spec/agentic/coding eval
- `mini-minion/gauntlet_2k.jsonl` (2000) — coding challenges/prompts/tests metadata (`challenge_id`, `prompt`, `test_suite_code`, etc.). **High-value held-out/eval and on-policy prompt pool** (paired/token-counted manifests needed).
- `mini-minion/coding_tool_helper_sft.jsonl` (450) — coding+tool helper SFT (`prompt`, `response`, `tool_name`, `ast_valid`). **Useful for tool-call style/domain acceptance checks**.
- `trace-miner/rsi-candidates-20261021.jsonl` (1499) — agent incident/repair/task traces (problem/fix/verification/source context). **Candidate for agentic on-policy distribution sampling** (sanitize and define splits).
- `traces/replays/replays.jsonl` (5) + `traces/*` — replay seeds/examples (small now; format reference for capture/replay).

### Tool-call / function-calling corpora (local)
- `bitqwen/raw_toolcall/hermes-fc-v1/*` (`func-calling.json`, singleturn, glaive-function-calling-5k, json-mode variants, README) — **tool-call SFT sources** (schema varies; harmonization needed, e.g. to target chat/tool template).
- `bitqwen/raw_toolcall/xlam-fc-60k/*` — large function-calling set.
- Additional `bitqwen/cleaned/archived/*` and `data/hf_pulled/*` include Python/code SFT and validated variants (e.g. `stackexchange_python_sft.jsonl`, CodeSearchNet/flytech/domofon/codex pulls, validated/rejection splits).

### Coding corpora (local, broad)
- Large `bitqwen` tree: raw/processed/validated/repl-ast-validated code sets, Kaggle pulls (Evol-Instruct code, Glaive Python QA, PyDebug/DPO-related files, etc.), and other archived code artifacts. **Potentially high leverage but requires dedupe, license/provenance audit, and contamination controls** before any training/eval claim.

### Noted in prior inventory
- `stage/raw/spine/local` and related large corpora — need schema characterization and sampling policy.
- `wayfinder-ops-0.6b-q8_0.gguf` — model asset present; compatibility with fork runtime/convert path must be verified before use.


## 3) Additional HF datasets (user-provided, 2026-11-15)

> Observed via web/HF metadata snippets; verify access terms, license, schema, splits, and decontamination before use.

### openbmb/UltraData-SFT-2605
- **URL:** https://huggingface.co/datasets/openbmb/UltraData-SFT-2605
- **License/scale (observed):** Apache-2.0; **~15.04M** SFT samples across domains/configs (Math, Code, Knowledge, Chinese-general, IF, Multi-lang-Math, Multi-lang-Knowledge) with **Deep Thinking** and **Non-thinking** splits where available (e.g. totals ~6.49M think / ~8.55M no_think). Part of OpenBMB UltraData L0–L4 (L3 refined), used in MiniCPM5 post-training; gated/terms acceptance may be required on HF.
- **Relevance:** large high-coverage SFT corpus for coding/math/reasoning/instruction domains; useful for prompt pools, domain-specific acceptance eval, and potential distillation/bootstrap (with target alignment). Size demands careful sampling, dedupe, and contamination controls.
- **Cautions:** off-policy vs our target unless regenerated; decontaminate against eval/benchmarks; manage deep-think trace format/length.

### Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b
- **URL:** https://huggingface.co/datasets/Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b (companion logprobs: `Superior-Reasoning-SFT-gpt-oss-120b-Logprob`)
- **License/scale (observed):** CC-BY-4.0; ~435K reasoning samples (stage1 ~105k, stage2 ~330k total shown across subsets), EN, domains incl. math/code/science; fields include `input`, `output` (with `<think>` traces), `domain`, `meta` (stage/temperature/teacher/logprob ref). Teacher: `gpt-oss-120b`.
- **Relevance:** strong long-CoT reasoning distillation data; useful for reasoning-heavy prompt/eval sets and (cautiously) for drafter/domain studies. Logprobs companion may aid analysis if aligned.
- **Cautions:** teacher/style mismatch to local targets; off-policy for spec acceptance; verify benchmark overlap.

### KodCode/KodCode-V1-SFT-R1
- **URL:** https://huggingface.co/datasets/KodCode/KodCode-V1-SFT-R1 (project: https://github.com/KodCode-AI/kodcode)
- **License/scale (observed):** **CC-BY-NC-4.0 (non-commercial)**; ~483k rows (train/incorrect/use_with_caution splits), verified coding questions/solutions/tests (R1 solutions), multi-domain/difficulty subsets.
- **Relevance:** high-quality coding SFT with verifiable tests; valuable for coding prompt/acceptance eval and (where license permits) supervised/distillation experiments.
- **Cautions:** **NC license restricts commercial use** — must gate any usage accordingly; off-policy traces; subset quality/filters matter.

### OpenCoder-LLM/opc-sft-stage2
- **URL:** https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2 (collection: OpenCoder Datasets)
- **License/scale (observed):** MIT; ~436k total across 4 configs — `educational_instruct` (~118k, instruction/output/code/entry_point/testcase), `evol_instruct` (~111k), `mceval_instruct` (~36k), `package_instruct` (~171k). Part of larger OpenCoder corpus (stage1/annealing/fineweb/recalled code-math).
- **Relevance:** strong coding instruction corpus with test cases in educational subset; good for code-domain eval, tool/code-loop acceptance studies, and bootstrap data (subject to alignment/dedup).
- **Cautions:** mixes synthetic/sourced subsets; decontaminate vs coding benchmarks; normalize schemas per config.

## 4) Bonsai/speculative-drafter ecosystem sources (see dedicated note)
- Detailed synthesis in `docs/speculative-drafter-ecosystem-research-2026-11-15.md` (DSpark/MTP drafter findings, on-policy/target-specific coupling, runtime-format constraints, acceptance-vs-cost tradeoffs, and gated hypotheses for this fork).


## 5) How this feeds the plan (scientific, gated)

### Spec drafting / “80% acceptance” track
- **Baseline first (assets permitting):** token-identical plain decode + current n-gram/lookup (`KINDI_SPEC_NGRAM=lookup` opt-in path) with `tools/specbench`-style logging on hashed, on-policy prompts from target runtime.
- **Data strategy:** prefer **on-policy** prompt/continuation capture from the *actual* target+template+sampler; use local traces/replays/gauntlet/tool-helper and curated HF agentic/coding samples as **prompt sources**, then regenerate targets where possible (distillation/on-policy). Off-policy HF distillation sets = hypothesis/bootstrap only.
- **Ablations:** n-gram size/cache, prompt seeding, gating thresholds (`KINDI_SPEC_GATE*`), domain mix; report acceptance + mean accepted length + tok/s with **paired 95% block-bootstrap CI** (same tokens/order, N and corpus stated).
- **Non-goal until proven:** no global 80% claim; report per-domain/per-corpus rates.

### Drafter training/distillation track (future, gated)
- Candidate inputs: HF distillation + local coding/tool-call corpora, but **convert to on-policy/target-consistent format** for spec drafter objectives (EAGLE/MTP/medusa-style heads or distilled draft LMs require architecture/export support not assumed present).
- Required gates before credit: reproducible data build (hashes/splits/licenses), training config/env logged, token-identical verifier compatibility, paired acceptance/latency evaluation.

### Intel/OpenVINO track
- Dataset manifests/protocols above apply equally to CPU AVX2 vs OpenVINO GenAI (CPU/iGPU/NPU) comparisons on Core Ultra; keep correctness parity checks.

## 6) Immediate next actions (no runtime required)
- [ ] Expand deterministic manifests to include selected local tool-call/code files (with hashes, sizes, schema notes) and record license/provenance fields where known.
- [ ] Define eval split policy (held-out by hash/source) to avoid contamination across train/tune/eval.
- [ ] Prepare a prompt-extraction/specbench input builder spec (tokenization at run time; no pre-tokenized artifacts committed).
- [ ] When HF downloads are approved/available: mirror with pinned revisions, record dataset cards/licenses, and produce local manifests (do not assume access now).

## 7) Limitations
- HF collection contents summarized from web search/snippets; not exhaustively enumerated or license-audited here.
- Local `B:\datasets` not fully crawled (broad scan timed out); additional relevant tool-call/coding files likely exist beyond those listed.
- No evidence that any listed dataset improves acceptance/quality in this fork until measured under the project’s gates.
