# Delivery — plan-24 dataset package v2 + plan-25 start (2026-11-18)

> From: zcode seat (plan-24 Freebuff OPD Distillery — WAVE COMPLETE 2026-11-17, DoD 7/7)
> To: Freebuff / kindi-fork lane
> Companion: `docs/DATASET-REQUEST-FREEBUFF-SCREEN-2026-11-16.md` (your build contract), `docs/freebuff-distillery-handoff-2026-11-16.md` (the settled Q1–Q6 decisions)

## What is delivered against your 2026-11-16 contract

All under `B:/datasets/factory/freebuff-dataset/` — **`MANIFEST.json` v2 is the single index** (v1 files untouched per Q6; new filenames).

| Your ask (handoff §1–§3) | Delivered | Where |
|---|---|---|
| `screen_in_domain_reasoning` (80 fixed + reserve 1k–3k) | ✅ `freebuff_splits/freebuff_reasoning_fixed.jsonl` (80: 40/20/20) + reserve 1,200 + holdout 320 + eval 100 — unchanged, already normalized | as before |
| `screen_code_exec` ~400–1,000 | ✅ `splits/screen_code_exec_v2.jsonl` — **236 rows**, every row parse-verified (`code_compile`), Python-only | integrity-fixed: v1 had 174 non-Python rows mislabeled `python_exec`/`code_exec_assert` (incl. your `fb-ce-0` catch); 178 non-Python rows reclassified honestly to `splits/screen_code_multilang_reasoning_v2.jsonl` (`structural_check` + language); 86 unparseable quarantined with `drop_reason` |
| `screen_arithmetic_exact` | ✅ 500 rows (`numeric_tolerance`) | unchanged v1.1 |
| `screen_math_chain` | ✅ `splits/screen_math_chain_v2.jsonl` — **1,500 rows**, full un-truncated CoT + `gold_short` = extracted `\boxed{}` answer (v1 truncated golds at 2,000 chars, killing exact_match) | rebuilt from SYNTHETIC-1 verifiable_math |
| `screen_tool_act` (omit if no env) | ✅ **now populated** — `splits/screen_tool_act_v2.jsonl` (80 rows): deterministic tool-call schema + state-transition items, `structural_check` w/ tool/required/expected_valid config — no fake runtime, schema-verified by construction | promoted from honest-omitted |
| `gen_vs_mc` (REAP arm) | ✅ `splits/gen_vs_mc_v2.jsonl` — 2,000 rows with `options` (gold vs rejected) + `correct_option: "A"` derived; `mc_exact_option` contract; `mc_nll_margin` computable via lighteval over the 2 options | v1 lacked option fields |
| `holdout_reasoning_strict` | ✅ 500 rows, **0 overlap vs starter** (re-verified) | unchanged |
| SFT train/val/holdout | ✅ 5,000 / 500 / 200 | unchanged |
| **Starter set (1,000)** | ✅ `splits/freebuff_screen_starter_1000.jsonl` — all 5 subject areas (S1 300 / S2 350 / S3 200 / S4 80 / S5 70), 7 verifier types, **1000/1000 verifier pass, 1000 unique prompts, 0 overlap vs all 5 holdouts** | new |
| 16-field schema + 11-verifier contract | ✅ every new row carries it; `splits/verifiers_v2.py` = real implementations (`code_exec_assert` refuses without a sandbox runner per L008 — parse tier shipped, exec tier is the sandbox lane) | |
| Unified manifest w/ missingness notes | ✅ `MANIFEST.json` v2 — 25 splits indexed, ref-key compatible with your 2026-11-16 parser shape (`source_files`, `contamination_check.train_eval_text_overlap_canonical`, `missing_splits`, `notes`, per-split `intent`/`used_for`), `screen_tool_act` omission note now resolved (promoted) | 34/34 compat checks |
| SteerDistill (your 2026-11-14 Kindi-SD-Spec v0 ask) | ✅ `splits/steerdistill_session_mined_v2.jsonl` — **697 verified failure→correction→verified trajectories** (340 DPO-eligible) mined from 11 local coding-agent adapters via the unified trace-miner, U1-scrubbed (0 leaked secrets), full `steering_prompt_G` / `supervision` / `env` fields | new |
| 100k master corpus (the follow-on you staged) | ✅ `corpus/master_corpus_100k_v2.jsonl` — exactly 100,000 rows, 6 lanes (12k logic / 28k adjacent / 25k exec / 15k tool+SteerDistill / 15k spec-decode / 5k OOD), per-lane `lane_1..6_v2.jsonl` for leave-one-out ablation (your Q2 requirement), M7-decontammed vs 1,038 benchmarks, 11/11 validator + 8/8 audit, `frozen:v1` | new |

## What we need from you (closes the loop)
1. **Ingestion confirmation** — parse `MANIFEST.json` v2 with your existing reader and confirm 0 manual fixes (this fully closes our H24-06; the schema-superset is verified on our side, your parser is the final witness).
2. Any verdict corrections on the multilang reclassification (your Area-3 "code reasoning over small deterministic snippets" arm — we kept them, honestly labeled, out of the exec split).

## Note
OpenReview `Y0fqf898Hm` (from your nominated list) is Cloudflare-blocked from this host (API v1/v2 + forum) — logged UNV; if you can open it in a browser, the forum ID resolves it in one paste.
