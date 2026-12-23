# Handoff: freebuff dataset request and build contract

Full path in repo: `docs/DATASET-REQUEST-FREEBUFF-SCREEN-2026-11-16.md`

This handoff is the dataset request I am writing for the next builder / mining step. It is written to match the branch’s existing handoff style (`AGENTS.md`, `AGENTS-MINIMINION-HANDOFF.md`, `docs/DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md`) and the plan’s gate discipline: paired walks, stated token counts, functional screen before any “lossless” claim, verifier-gated selection for “better answers”.

Do not treat this as a wish list. It is a build contract. If the dataset I ask for does not exist yet, the first output should be the dataset and a short factual README, not a different dataset.

---

## What I got

Source file received: `B:/datasets/factory/freebuff-dataset/freebuff_train.jsonl` (14,624,164 bytes).

I inspected it directly. Facts:

- Line count: **8,795 records**.
- Category composition:
  - `syllogism`: 5,700
  - `logic_propositional`: 2,000
  - `fallacy_id`: 1,000
  - `plan-20`: 27
  - `lessons`: 26
  - `rsi-gym`: 16
  - `plan-01`: 15
  - `plan-19`: 5
  - `tool-health`: 4
  - `wayward-log`: 1
  - `trace-miner`: 1
- The dataset is overwhelmingly in-domain reasoning, with two near-monoliths: syllogism and propositional-logic style items.
- Validation metadata is present per record (`validated`, `validation_method`, `validation_source`, plus `category`, `complexity`, `source`). That matters: this is not an unlabeled dump.

I then isolated the subset that actually carries the Freebuff reasoning template with a terminator tag in the assistant field and the picked metadata fields. I wrote that to:

`B:/datasets/factory/freebuff-dataset/freebuff_validity_mix.jsonl`

It has **8,795 records**, the same size as the source. Critically, every record still has at least one of the picked metadata fields, and the reason I could not carve out a smaller clean subset here is not that I wanted to: it is that the assistant field in practice already carries the `<|im_end|>` terminator inside the record, so the template-based filter did not drop rows in a usable way.

Validation method counts in that file are dominated by:
- `logos_truth_table`: 5,989
- `logos_countermodel`: 2,711

and everything else is

- long-tail “per-example” / “audit / recompute / verify” style method strings, most with count 1.

So the training set is real and mostly verifiable, but it is also narrowly scoped.

---

## Critical response to what I got

This dataset is useful, but only as one slice.

What it is good for:
- It is exactly the kind of on-domain logical-reasoning data this repo’s current screen and verifier habits can consume.
- It already has a validation method attached, so it is closer to a “scorable” set than a raw completion dump.
- The two main methods, `logos_truth_table` and `logos_countermodel`, are deterministic-ish classical-validity checks. That is good for a screen if we treat them as the verifier contract they are.

What I do **not** think it can do by itself:
- It is not enough for `P2`’s intent. `P2` is not “evaluate on more in-domain prose”. It is a functional acceptance screen designed to catch the failure mode where a model is fluent but invalid. A pure syllogism/propositional set is not the right stress test for coding, arithmetic execution, tool correctness, or out-of-distribution logical forms.
- It is not enough for the broader “better answers” route in `P9`, because `P9`’s gate is verifier-gated selection over diverse tasks with a cheap deterministic verifier. A narrow reasoning set does not give us coding, math-with-executor, or tool-execution signals.
- It is not enough to support the REAP-style split the plan keeps mentioning: generative vs multiple-choice / discriminative. The existing set is not built as a held-out discriminative benchmark with correct/wrong options and an option scorer.
- The long tail of validation methods looks like project metadata attached to individual experiments, not a unified verifier contract. That is fine as provenance, but I would not use it as the basis for a repeated gate without normalizing it into a small set of rerunnable evaluator types.

My honest verdict on this dataset alone:
- Use it as the **in-domain reasoning seed**.
- Do not pretend it is a full evaluation regime.
- Do not mine it into a larger file and then claim that larger file answers any question outside its domain.

---

## What I want instead

I want one handoff-grade dataset package with several clearly separated splits, each with its own purpose and its own verifier contract.

### 1. Primary splits I actually need

#### 1a. `screen_in_domain_reasoning`
Purpose: `P2`-style in-domain screen item pool, reusable and deterministically sampled.

Target size: **around 80 fixed items** for the fixed screen, drawn from the existing reasoning categories, plus a reserve pool so the screen is not the entire dataset.

Ideal composition for those 80:
- roughly 40 syllogism-style validity items with a clear valid/invalid decision and a verifiable conclusion
- roughly 20 propositional-logic items
- roughly 20 fallacy-ID or “does the conclusion follow” items

Each item must carry:
- a deterministic prompt template
- the system prompt used
- a gold decision/classification where possible, not just a free-text answer
- the verifier type and its config, so the item can be re-scored without re-deriving the evaluation

Target total for this split, including reserve: **~1,000–3,000 high-quality reasoning items**, with at least enough easy/medium ones to sample a fixed 80 without exhausting the good ones.

#### 1b. `screen_code_exec`
Purpose: the part of `P2` the current dataset cannot cover: code that can be compiled or run, or at least statically checked, with a deterministic verifier.

Target size: **~400–1,000 items**.

I would want:
- small self-contained Python snippets
- a verifier that is one of: compile/parse check, import+run with assertions, or a deterministic unit-test style check
- no open-ended “write a library” items unless the acceptance criterion is concrete and rerunnable

This split is the reason I am not satisfied with the received dataset alone. Without it, the functional screen is only half-built.

#### 1c. `screen_arithmetic_exact`
Purpose: exact-match arithmetic / procedure items that can be scored with a deterministic numeric verifier, not with fuzzy text overlap.

Target size: **~400–1,000 items**.

These should be:
- multi-step arithmetic or small procedure problems
- answered with a final numeric or short exact form
- paired with an evaluator that checks the answer exactly or against an allowed tolerance with a fixed rule

#### 1d. `screen_math_chain`
Purpose: chain-reasoning math items where the verifier can check intermediate structure or the final result with a deterministic rule.

Target size: **~400–1,500 items**.

I am not asking for a giant benchmark here. I am asking for enough diversity that the screen is not only logic puzzles plus arithmetic.

#### 1e. `screen_tool_act`
Purpose: tool-use / action-selection items with a deterministic acceptance rule, if you can supply them without inventing a fake environment.

Target size: **~200–800 items**, or omit this split if the environment is not available.

If present, each item should say what “correct” means in a rerunnable way: approved tool call, approved parameter shape, approved outcome check, or equivalent.

#### 1f. `gen_vs_mc`
Purpose: the REAP-style discriminative arm. I want a multiple-choice or option-ranking set so we can run a proper MC-style scorer and compare it against the generative screen.

Target size: **~400–2,000 items**, with each item having:
- a question
- a small set of options
- a marked correct option
- an evaluator that is the per-item NLL margin or accuracy, not a free-text judge

This split is what lets the plan say something about generative vs discriminative behavior instead of staying inside one corpus.

#### 1g. `holdout_reasoning_strict`
Purpose: a clean held-out slice for final reporting, never used as a development pool.

Target size: **~200–1,000 items**, depending on how big the rest of the package is.

This should be the “we report numbers on this and do not train-shape it” split.

---

### 2. One schema I want for every record

I want every record in every split to look like a single self-contained JSONL line with enough fields to rerun the evaluation without human judgment.

Minimal fields:
- `id`
- `split`
- `category`
- `subcategory` or `topic`, if available
- `system_prompt`
- `user_prompt`
- `gold_answer`
- `answer_format`
- `verifier`
- `verifier_config`
- `validated`
- `validation_method`
- `validation_source`
- `seed`, if the item is meant to be deterministic
- `max_tokens`, if the item has a reasonable bound
- `notes`, optional

Verifier values I would accept:
- `logos_truth_table`
- `logos_countermodel`
- `exact_match`
- `numeric_tolerance`
- `code_compile`
- `code_exec_assert`
- `code_unit_test`
- `mc_nll_margin`
- `mc_exact_option`
- `ast_valid`
- `structural_check`

I do **not** want a verifier that is “pretend the assistant answer is right unless a human disagrees”. Every verifier above should be rerunnable from the record alone.

---

### 3. SFT-style split intent, if this is also for training

If you are going to use this for supervised fine-tuning style work, I want the same package split into:

- `sft_train`: the main training pool
- `sft_val`: a validation slice used for early stopping / monitoring, not for final claims
- `sft_holdout`: a separate held-out slice for final reporting

For the reasoning-heavy data, I would want:
- `sft_train`: **~5,000–15,000 items**
- `sft_val`: **~500–2,000 items**
- `sft_holdout`: **~200–1,000 items**

The exact numbers should follow the package size, not the other way around. If the package is small, I would rather see a small clean split than a big messy one.

If there is also an on-policy / mining component, I would want those mined records kept as a separate split with their own provenance, not merged into the verified set and labeled as if they were the same thing.

---

### 4. What I am not asking for

- I am not asking for a giant raw chat corpus with no verifier.
- I am not asking for a single monolithic file that mixes screen items, training items, and mined items with no split labels.
- I am not asking for non-deterministic judging where the evaluation method depends on a person reading outputs.
- I am not asking for the current dataset to be relabeled as broader than it is.

---

## How big I want it

For the screen package only:
- Fixed screen core: **~80 items**
- Reasonable screen pool across reasoning + code + arithmetic + math + MC: **~2,000–5,000 items** total if you can supply them cleanly
- If the package is bigger, that is fine, but only if the extra size is real diversity and rerunnable verifiers, not more near-duplicate logic puzzles.

For the training-oriented package:
- If this is also meant to support SFT-style work, I would want **~6,000–20,000 verified or high-quality items total**, split into train/val/holdout as above.
- 20,000 is the practical upper bound I would choose for a single package like this. Above that, I would want it broken into named sub-splits anyway.

If you can only supply one size, I care more about clean splits and real verifiers than about hitting a big number.

---

## What I would accept as the first deliverable

If the full package is not ready, the first acceptable deliverable is:

1. The new dataset file or files, written to the path this handoff names.
2. A short factual README that says:
   - exact file paths
   - exact row counts per split
   - exact category and verifier-method counts per split
   - which splits are deterministic and which are not
   - which splits are safe to use for a repeated screen and which are not
3. A short critical note about what the package cannot do yet.

I would rather have 80 excellent screen items and 4 clean splits than a single large file with no split discipline.

---

## Why I wrote the handoff at this path

Repo-relative path I want used:

`docs/DATASET-REQUEST-FREEBUFF-SCREEN-2026-11-16.md`

That keeps it with the other dataset/request docs in `docs/` and gives it a date-stamped, machine-readable name, same pattern as the existing SteerDistill handoff.

The dataset I would actually build or mine from this request would go outside the repo, same rule as everything else large on this machine. If a file belongs in the repo, it should be small: the handoff doc, a manifest, and maybe a small sample. The raw data lives elsewhere and is referenced by path.

---

## Current status of the request

Received so far:
- `B:/datasets/factory/freebuff-dataset/freebuff_train.jsonl`
- `B:/datasets/factory/freebuff-dataset/freebuff_validity_mix.jsonl` (my filtered copy, same 8,795 rows, metadata preserved)

Still missing for the handoff I actually want:
- a code execution screen split
- an exact arithmetic screen split
- a math chain split
- a discriminative / MC split
- a clean train/val/holdout split if this is also for SFT-style use
- a normalized verifier contract across splits

If you only want me to write the handoff and stop, this file is the handoff. If you want me to continue, the next step is to compare the received dataset against this request row-by-row, decide which splits can be carved out now and which must be built, and then write the manifest counts before anything is treated as a screen.
