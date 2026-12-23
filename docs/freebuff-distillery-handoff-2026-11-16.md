# Freebuff distillery + in-domain corpus expansion — answers to frontier round 1

generated: 2026-11-16
status: answered
questions: 6
default rule: skip = accept the recommendation

---

## Q1 — Scope of this cycle: 1k starter now, 100k when?

Answer: **(a)**.

Ship the 1,000-question verifier-backed starter plus a 10-split screen package this cycle. Stage 100k as a follow-on, not as a same-cycle commitment.

Why I agree:
- The handoff already says the scarce resource is split discipline, not raw rows.
- A 1k starter is the smallest thing that can actually exercise the verifier contract and the split machinery.
- If 100k arrives before we have a clean 1k manifest, we just repeat the same normalization, overlap, and split problems at 100x cost.

What I want folded into the tickets:
- 1k is the deliverable for this cycle.
- 100k is explicitly staged, with its own later manifest, not promised as “soon.”
- The follow-on 100k should reuse the same pipeline, not a new bespoke one.

---

## Q2 — The 6-lane composition

Answer: **accept as-is**, with one explicit caveat.

I accept:
- 12% logic
- 28% adjacent
- 25% exec
- 15% tool
- 15% spec-decode
- 5% OOD

Caveat:
- This is a composition to falsify, not a claim of optimality.
- The first run should be able to ablate it, especially the OOD slice and the spec-decode slice, because those are the easiest places for a mix to hide its weaknesses.
- If H24-01 is the real first experiment, I want the ablation readable from the first manifest, not saved for a later rewrite.

I do not want the mix tuned before we have any screen readout. Favor a fixed, documented, refutable mix first.

---

## Q3 — Trace-miner unify BEFORE dataset build?

Answer: **(b)**, with a reservation about (c).

I agree with:
- do not serialize dataset build behind T001
- do not unify trace-miner before it is actually needed by Lane 4

Reservation:
- I am wary of handing T001 to a quiet lane and then losing the trace in the usual silent-lane way.
- So I agree with taking T001 ourselves when we reach it, rather than pushing it off to plan-23 as if that were a schedule.

In short:
- build dataset work without waiting for trace-miner unify
- keep T001 visible and owned
- do not treat “plan-23 will do it” as a real plan

---

## Q4 — screen_tool_act: build a real tool-use env or omit honestly?

Answer: **omit v1 honestly**, unless the operator explicitly wants the RSI gym wired this cycle.

I agree with:
- documenting the omission in MANIFEST omitted_splits
- not pretending we have a real tool-use split when we do not
- letting the RSI gym feed Lane 4 SteerDistill rows instead of pretending it is already a screen lane

Condition for promotion:
- only promote screen_tool_act to a real split if someone makes the gym wiring a real decision this cycle
- otherwise, keep it listed as omitted with a reason, not as “planned and pending”

This is one of the places where honesty in the manifest is more valuable than a placeholder.

---

## Q5 — Which eval-harnesses to wire for the FIRST run, and where?

Answer: **lm-eval first, host-side, local CPU/small-model run on fixed-80 if green-lit**.

I agree with:
- lm-evaluation-harness as the first harness to wire
- host-side execution for the first run
- deferring containers until opencompass is actually needed
- keeping the first pass narrow rather than wiring every profile up front

What I need before this becomes real work:
- explicit green-light per Law 1 for a model call
- even a local small model counts as a model call for this purpose
- if there is no green-light, then the screen package exists but the first harness run does not

My preference for the first run:
- run lm-eval over the fixed-80 screen split
- use --log_samples so results are inspectable
- avoid turning the first run into a full multi-harness rollout before the pipeline is proven

---

## Q6 — Dataset location + naming convention?

Answer: **extend in place under B:/datasets/factory/freebuff-dataset/**, with one unified MANIFEST.json v2.

I agree with:
- keeping the existing freebuff-dataset path
- leaving v1 files untouched
- giving new files new names so there is no confusion about what is old and what is new

Likely new file names from this round:
- freebuff_screen_starter_1000.jsonl
- screen_*_v2.jsonl as needed

Manifest policy:
- one unified MANIFEST.json v2 supersedes both:
  - splits/MANIFEST.md
  - freebuff_splits/MANIFEST.json
- the manifest must make it obvious which splits exist, which are omitted, which are staged, and which are from v1 versus v2

I prefer in-place extension because:
- the parser already points there
- it avoids inventing a parallel folder structure before we need it
- it keeps the next ingestion step from having to choose between two homes for the same data

---

## Summary of decisions

- Q1: (a) ship 1k + screen v2.0 first, stage 100k
- Q2: accept the 6-lane mix as-is, but require first-run ablation
- Q3: (b) dataset build does not wait for T001; keep T001 owned and visible
- Q4: omit screen_tool_act honestly in v1; promote only if the gym is wired this cycle
- Q5: lm-eval first, host-side, fixed-80 first run, subject to Law 1 green-light for a model call
- Q6: extend in place, new filenames, one unified MANIFEST.json v2

If any of these need to be turned into tickets, I would make each one carry:
- the exact file path or manifest field it touches
- the exact decision recorded here
- what is in scope for this cycle
- what is explicitly staged for later
