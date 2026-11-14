# Area: On-policy local domain set & outcome-gated shorter CoT

## Status (2026-11-14)
- Inventory/manifest: `docs/ONPOLICY-DATASETS-2026-11-14.md`.
- Exec-verified seed: `B:/models/scratch/exec_traces_ok_6032.jsonl` from `bitqwen/data/processed/execution_traces.jsonl` (6032 ok / 8752; exec fields). Best base for outcome-gated shorter-CoT.
- Reasoning traces available but need labeling/reconstruction: Fable-5 merged 4665 (cot/output/completion), Opus coding tool traces (raw events), Qwen3.8 code 14k scored. Some “validated” subsets tiny (domofon 40, cot_debug_generated 42).
- No decontamination, no license audit, no training run.

## Principle (SteerDistill-informed)
- Shorter CoT acceptable only when **final/verified answer ≥ baseline** (outcome/functional, paired), never by length or perplexity.
- Draft gains = higher token-identical acceptance at zero answer drift; on-policy to the reference (`step2`).

## Open
- Outcome-gated pilot on exec_traces (paired, re-exec verifier).
- Reconstruct+label Fable/Opus into (problem,trace,final,outcome).
- Assemble core: exec_traces_ok + scored Qwen3.8 + labeled reasoning, decontaminated vs eval gate.
- Mine draft logs over these domains for drafter training data.
