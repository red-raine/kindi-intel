# On-policy / local domain datasets (B:\datasets) — inventory 2026-11-14

Inventory of CoT/trace corpora on `B:\datasets` relevant to building an on-policy local domain set for this branch (spec acceptance / draft mining, outcome-gated shorter CoT per SteerDistill). **Sampled, not exhaustive** (`find` over B: is slow); counts/schemas from first-line inspection on 2026-11-14. No license audit, no decontamination, no training run performed.

## Key corpora

| bucket | path(s) | count (lines) | schema (sampled) | outcome signal | notes / fit |
|---|---|---:|---|---|---|
| Fable-5 CoT (merged) | `B:\datasets\distilling\raw\Glint-Research_Fable-5-traces\fable5_cot_merged.jsonl` | 4,665 | `uid, source_file, session, model="claude-fable-5", context, cot, output_type, output, completion, origin` | none explicit (reasoning+answer; task outcome reconstructable per session) | Rich agent/code reasoning traces; good distill/SFT candidates once outcome-labeled. Sandbox extras: `factory\plugins\framework\_sandbox\{fix,sample}_traces_fable.jsonl` (2 rows each). |
| Claude Opus 4.6 coding tool traces | `B:\datasets\bitqwen\raw_v10\hf-coding-tools-traces_april26\claude_code__claude-opus-4-6__{high,low,max,medium}__{enabled,disabled}.jsonl` (+ Sonnet 4.6 / Copilot variants in same dir) | e.g. `high__enabled` 808 | raw events: `parentUuid, isSidechain, userType, cwd, sessionId, version, gitBranch, type, message{role,content}, uuid, timestamp` | reconstructable from tool/session transcript | Strong tool-use traces but **not** flattened to (prompt,cot,answer,outcome); needs reconstruction and outcome labeling. |
| Qwen 3.8 code (cleaned, scored) | `B:\datasets\bitqwen\data\hf_pulled\guell00__qwen-3.8-code\code_clean.jsonl`, `code_high_quality.jsonl` | 14,057 / 33 MB | `source, messages[{role,content}…] (system often "<think>"), ground_truth, quality_score, completion_tokens, generation_time, question, response, token_num_qwen` | generator-side `quality_score` / `ground_truth` (not an end-task verifier) | Closest to a ready domain code/CoT pool. |
| Python CoT 18k (HF pull) | `B:\datasets\bitqwen\data\hf_pulled\domofon_python_code_cot_18k.jsonl` | 14,238 raw; **40** `*_validated`; 11k `*_rejections` | raw/validated: `text` chat (`<|im_start|>…`) with `<think>…</think>` + code | "validated" subset is **tiny (40)** | Treat raw as unvetted unless re-filtered. Same dir holds many pulled/validated/mutant code sets (flytech, kejian/codesearchnet, nemotron, codex, repl-ast-validated). |
| Synthetic debug CoT | `B:\datasets\bitqwen\data\synthetic\cot_debug_generated.jsonl`, `cot_debug_or.jsonl` | 40,941 (validated **42**) / 13,650 | generated: `messages, category, seed_index, variation, model, valid`; or: `text, category, model, provider, cost, valid` | `valid` flag; validation rate very low in stored “validated” splits | Volume; needs outcome/exec filtering before trust. |
| **Execution-grounded traces** | `B:\datasets\bitqwen\data\processed\execution_traces.jsonl` | 8,752 | `text, code, trace, output, stdout, return_value, error, exec_time_ms, status` | **yes — execution result (`status/error/stdout`)** | Most directly outcome-verified/on-policy for CoT quality; best seed for an outcome-gated set. |
| Cleaned/archived training mixes | `B:\datasets\bitqwen\cleaned\archived\bitqwen_v{4..11}_{train,eval}*.jsonl` (latest fixed: `v11_train_fixed`/`v11_eval`?) | versioned | e.g. v11: `validation_source, text, validation_method, validated, category, source, complexity` | `validated`/`validation_method` (pipeline labels) | Curated/iterated mixes; select latest fixed pair, then decontaminate against the eval gate. |

Also present (not fully sampled): `B:\datasets\trace-miner\` (canon/score/ship/mining pipeline, `rsi-candidates-20261021.jsonl`), `B:\datasets\traces\` (casts/spans/replays), numerous `hf_pulled/*-repl-ast-validated.jsonl` and `*_mutants*.jsonl` sets.

## How this maps to this branch

- **Spec/draft “on-policy” (acceptance, token-identical):** none of these are `bonsai-2b-v2` draft-accept logs. The true on-policy signal is `(pos, tok, proposed, ref, accepted)` from `Runner.spec_next`/`step2` on our model over target domains. `kindi/cache.py` now supports opt-in logging via `KINDI_SPEC_LOG=<path>` (JSONL per drafted pass, no behavior change) — mine over `scale-gate` corpora and over domains sampled from the sets above to size headroom for a learned drafter (ceiling remains ~1.24× at a 1.52× pass).
- **Shorter CoT, equal/better final answer (SteerDistill):** requires **(problem, trace, final, outcome/verifier)**. `execution_traces.jsonl` carries exec outcomes; Fable/Opus carry reasoning but need a reconstructed verifier/outcome; generator-side `quality_score/validated` are not end-task gates. Keep/shorten only when a functional outcome gate holds (paired), never by length or perplexity.
- **Domain set assembly:** candidate core = `guell00__qwen-3.8-code` (scored) + `execution_traces` (exec-grounded) + flattened/outcome-labeled Fable/Opus reasoning + latest `cleaned/archived/bitqwen_v11_*`. Requires decontamination against the chosen eval/benchmark and an outcome-aware filter/split.

## Not done / caveats
- No license/source audit per dataset; no decontamination. “Validated” subsets are tiny for `domofon_*` (40) and `cot_debug_generated` (42). Opus traces are raw event streams, not SFT rows. No training or inference run against these sets. Schema/counts are spot samples, not a full scan.

## On-policy draft-accept mining (nyx, 2026-11-14, `bonsai-2b-v2`, greedy, raw `KINDI_SPEC_GATE=0`)

Mined via `tools/specbench/mine.py` (`KINDI_SPEC_LOG`, token-identical `step2` verifier), 6 prompts × (48+96) from offset 0, `scale-gate` corpora (edit trace 4 prompts). Per-draft JSONL logs kept on nyx (`~/specmine_*.jsonl`).

| corpus | drafted | accepted | rate | per-prompt rates | note |
|---|---:|---:|---:|---|---|
| pycode | 273 | 169 | 0.619 | 0.94, 0.26, 0.75, 0.33, 0.83, 0.55 | high variance by window; 2/6 prompts < break-even 0.52 |
| docs | 297 | 233 | 0.785 | 0.92, 0.42, 0.88, 0.63, 0.92, 0.96 | mostly high, one low window |
| goqa | 301 | 244 | 0.811 | 1.00, 0.61, 0.86, 0.76, 0.81, 0.66 | above break-even |
| prose (offset 0) | 298 | 233 | 0.782 | 0.92, 0.52, 0.85, 0.69, 0.71, 0.84 | front matter/repetitive start (consistent with earlier 0.71–0.76 shipped at offset 0) |
| edit-trace (synthetic, small local diffs) | 193 | 150 | 0.777 | 0.83, 0.55, 0.82, 0.98 | not a real edit/re-emit trace; a true diff trace still needed |

**Findings:** acceptance is strongly **request/window-dependent** within a corpus (pycode spans 0.26–0.94), confirming the gate’s premise; pooled rates can hide losing windows. Prose at offset 0 is high here but narrative slices measured 0.46–0.53 earlier — the log is the right unit for domain-specific drafter training/eval. The synthetic “edit-trace” did **not** show a ceiling effect (0.78); a corpus of actual re-emits with shared prefix/small diff remains unmeasured.

## Outcome-gate seeds (sampled 2026-11-14)

- `bitqwen/data/processed/execution_traces.jsonl` (8,752): status `ok` 6,032, `skipped_too_long` 1,908, `skipped_token_budget` 449, `failed_runtime` 252, `failed_nondeterministic` 86, `failed_timeout` 25; all rows carry exec fields (`status/error/stdout/return_value/trace`). → ready-made outcome labels for exec-grounded shorter-CoT selection (keep/shorten only where status/outcome holds).
- `distilling/raw/Glint-Research_Fable-5-traces/fable5_cot_merged.jsonl` (4,665): uniform `claude-fable-5`, keys include `context,cot,output,completion,origin` — reasoning-rich but needs a per-task verifier/outcome attached.
- Opus tool traces (`claude_code__claude-opus-4-6__high__enabled`, 808 events): alternating `user`/`assistant` events — require reconstruction into turns and outcome labeling before SFT/distill use.

**Planning implication:** assemble outcome-labeled core as `execution_traces(ok)` + verifier-labeled Fable/Opus reconstructions + scored Qwen3.8 code, decontaminated against the chosen eval gate; mine draft logs over the same domains to co-train/select a drafter where acceptance < break-even.

## Follow-up mining (nyx, 2026-11-14)

- **Edit/re-emit corpus** (`tools/specbench/corpora/edit_reemit_pycode.txt`, 5 blocks = original + 4 localized revisions of the same functions): 194/285 = **0.681**, per-prompt 0.735, 0.610, 0.750, 0.717, 0.774, **0.455** (6×48+96). Despite large repeated spans, the 4-gram n-gram draft did not reliably capitalize (one window below break-even) — a true re-emit session trace (shared prefix, small diff, continuations reusing recent in-request spans) is still the right test; this synthetic chain is not it.
- **Prose offset probes** (3×48+96, offsets 2000/4000/6000/8000 tokens into `scale-gate/prose`): 129/147=0.878, 132/144=0.917, 121/153=0.791, 121/149=0.812 — all above break-even at those windows. Earlier 0.46–0.53 narrative acceptance came from deeper/narrative slices (different windowing); locating a consistently sub-0.52 prose slice for disciplined gate-timing proof remains open (needs the original spine-frac/narrative slicing reproduced).

## Outcome-labeled seed extracted (outside repo)
- `B:/models/scratch/exec_traces_ok_6032.jsonl` — 6,032 `execution_traces` rows with `status=="ok"`, fields `{text,code,trace,stdout,return_value,status}`. Exec-verified base for outcome-gated shorter-CoT experiments (shorten/admit only where execution outcome holds). No decontamination or task-dedup performed.
