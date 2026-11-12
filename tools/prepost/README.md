# prepost: 1k pre/post importing + outcome/action harness

Paired, auditable evaluation of a **pre** (baseline/reference) vs **post** (converted/imported/quantized/pruned/distilled) model on the same prompts, with **verifiable outcomes and action checks** and multi-step chain labels.

This is the acceptance harness for lossless/near-lossless conversion claims (complements `tools.nll` likelihood walks and `tools.funcscreen`). A delta without a paired interval, token/item count, dataset hash, and stored outputs is not a gate result.

## Dataset

- Default: `data/prepost/prepost_1k.jsonl` (deterministic, seed 1337, 1000 items).
- Categories: `arithmetic` (multi-step math → final number), `code` (function completion → `python_exec` tests), `action_json` (intent/fields → exact JSON action), `reasoning_outcome` (multi-step reasoning → verifiable final answer). Each item records `chain` (step labels) and a machine-checkable `outcome`.
- Schema (JSONL): `{id, index, category, chain[], prompt, outcome}` where `outcome.type` ∈ `{number, exact_text, json_eq, python_exec}`.
- Build/regenerate: `python -m tools.prepost --build-dataset --dataset data/prepost/prepost_1k.jsonl --n 1000 --seed 1337`

### Extending to trace-derived / domain evals (B: and HF)

The starter set is verifiable-by-construction. For the full target (multi-chain traces, tool/action outcomes, coding/agent planning/memory/tool-use, domain-focused agents) import or derive items from:

- **Local (B:)**: `B:/datasets/traces`, `distilling/`, `data-miner/`, `exodus/factory/forge`, `model-zoo/` (and trace-mining corpora such as cleaned Claude/Opus/Fable/CoT collections present on this host). Run existing cleaning/decontam/dedup pipelines before promotion; keep train/eval separation and decontam against held-out evals.
- **HF trace/reasoning sources (curate & clean, do not train on eval contamination)**: e.g. `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x`, `cudabenchmarktest/Astra-COT-40K`, `jasonrqh/Math-CoT-44k-Qwen3-32b-n32-16384-with-logprob-and-entropy`, `haowu89/open_parallel_think_code_cot`, `domofon/python-code-cot-18k` (verify licenses/quality; filter, normalize, and convert to verifiable-outcome items).
- **Trace generation**: use existing trace lab / CoT generation tools and (where configured) OpenRouter/free models to synthesize additional outcome-labeled traces; score with deterministic verifiers where possible.

Recommended eval/calibration mix for distillation + quantization + ternarization (keep fixed per experiment family): calibration (e.g. 128–1024 FineWeb/ShareGPT/domain samples), core eval (IFEval, GSM8K, MMLU(-Pro), HumanEval/EvalPlus, Arena-Hard/MT-Bench as applicable), agentic/custom (reasoning, coding, tool-calling, planning, memory/retrieval, instruction-following — 500 each as a target), and this 1k pre/post outcome pack for import regressions. Record dataset/code hashes.

## Run

```bash
# run an arm (greedy, outputs stored)
python -m tools.prepost --pack B:/models/packs/bonsai-2b-v2 --out B:/models/scratch/prepost-bonsai2b-pre.json
python -m tools.prepost --pack B:/models/packs/bonsai-2b-v2-post --out B:/models/scratch/prepost-bonsai2b-post.json

# paired comparison (per-item bootstrap, 95% CI, block=1)
python -m tools.prepost --compare pre.json post.json --compare-out cmp.json

# smoke
python -m tools.prepost --pack B:/models/packs/bonsai-2b-v2 --limit 20 --out /tmp/smoke.json
python -m tools.prepost --selftest
```

## Output

Run JSON: pack, ntokens/ctx, dataset sha256, per-item `{id, category, chain, prompt, output, passed, score, detail}`, and summaries by category. Compare JSON: paired deltas per category and overall with `ci_lo/ci_hi`, regressions/improvements, resolvability. Deterministic greedy generation (no sampling seed).

## Notes

- `python_exec` scoring executes only the extracted target function in a restricted builtin environment against declared tests (like funcscreen); it is for evaluation, not untrusted code execution at scale.
- A 1000-item run is ~1000 generations; budget time on CPU (start with `--limit`). Store outputs so arms are compared on the same item set.
- "Pre vs post importing" means the same dataset, same decoding settings, different artifacts (e.g. source/reference pack vs converted/quantized/pruned/ternarized pack). Report what was not run.
