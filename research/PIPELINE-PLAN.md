# Training / conversion pipeline: plan to finish it (2026-12-18)

Continues `research/PLAN-CONTINUATION-2026-11-12.md` (§4-§8) and the measured state in
`research/masterplan.md` §1. Goal: one pipeline that takes a source model and produces a pack that is
**gated** (paired NLL + functional screen + pre/post outcomes), with datasets, fine-tuning and an RSI
loop built in — and that runs on the 9th-gen CPU first.

Nothing here is called lossless until the pair of gates passes: a 95% block-bootstrap interval on a
paired NLL walk **and** the functional/prepost screen. A sign is not a result.

## What exists today (do not rebuild)

| stage | code | state |
|---|---|---|
| GGUF → pack (dense ternary) | `kindi/convert.py`, `kindi/recipes.py`, `kindi/archs.py` | works on shipped profiles (bonsai 2B/4B/9B/27B) |
| refit / ternary packing | `kindi/refit.py`, `kindi/gsq.py`, `kindi/rco.py` | refit +0.021 nats over QAT original; scales/norms arms measured |
| MoE convert | `kindi/moeconv.py` (new streamed writer on this branch) | qwen3moe re-quant loses +7.38 nats — **control must come from refit/distill, not from re-quant** |
| pruning / merge | `tools/expert_merge/{routes,prune,superex,merge,mergepack,real}.py` | prune 112 lossless within 0.02; merge killed; guard shipped |
| gates | `tools/nll.py` (`_bootstrap`), `tools/kl.py`, `tools/funcscreen` (40 items), `tools/astvalid`, `tools/prepost` (1k prompts), `data/prepost/prepost_1k.jsonl` | NLL + funcscreen + prepost exist |
| training / research loop | `tools/bitnet_qat`, `tools/autoresearch_eval.py`, `tools/minion_lab`, `tools/datahub` | pieces; not wired into one loop |
| repo gate | `python -m tools.selftest` | runs every `suite:*` |

## Stages and the gate each one must pass

### S1 — Freeze one faithful dense ternary baseline
- Re-run on the bonsai-2b pack: paired NLL walk, funcscreen, prepost-1k. Write the three numbers + intervals
  into `research/`, record token count and corpus.
- **Gate:** NLL inside 0.02 nats vs the reference pack, funcscreen ≥ baseline, prepost score recorded.
  This is the control every later arm is paired against.

### S2 — Faithful ternary MoE (the blocker)
- Re-quantisation is dead (+7.38 nats, 0/40). The control must come from **refit/distill to ternary**:
  1. calibration corpus aligned with target use (code/math/prose; CoT/reasoning traces where relevant);
  2. refit weights against source logits/hidden states (`kindi/refit.py` extension or a training loop);
  3. mixed-precision budget: keep a measured fraction of sensitive experts/tensors (start 25%, not assumed)
     at 8-16 bit under an exact byte budget, allocated with `tools/.../NatScale`-style LP or a simple
     top-k by per-expert output error;
  4. control must be non-floor on NLL and produce a non-zero funcscreen **before** any prune/merge arm is run.
- **Gate:** S1's pair, on the moe pack. **Kill:** if the control cannot leave the floor, no MoE compression
  result is readable — stop and say so.

### S3 — Layerwise / progressive pruning loop
- One reusable loop: per-layer profile (mass, saliency = mass × output, super-expert flag) → budget per layer
  → apply → run paired NLL at the new budget → keep/roll back.
- Uses `prune.py` with `--protect-json` from `superex.py`; budgets non-uniform only once S1/S2 gates exist.
- **Gate:** every stage reports paired delta + CI + bytes saved; a stage that regresses is rolled back.

### S4 — Datasets and manifests (`tools/datahub`)
- Register every corpus with hash, licence, role (calibration / train / eval / held-out) and a contamination
  check against eval sets. Eval sets (funcscreen prompts, prepost-1k) never enter training.
- **Gate:** a run fails if a training manifest references an eval corpus.

### S5 — Fine-tune and RSI loop (only after S2 passes)
- Ternary-aware fine-tune with STE (`tools/bitnet_qat` lessons), distillation from the teacher
  (logits + hidden + traces), and verifier-gated selection: sample k, keep what `astvalid`/tests accept.
- **RSI loop:** sample → verify → keep verified traces → train → gate. Each round ends with S1's pair.
  A round is kept only if the interval excludes zero; otherwise it is discarded.
- **Gate:** prepost-1k paired delta and funcscreen pass-rate; contamination check from S4.

### S6 — Tests built into the pipeline
- Every stage has a `tools.selftest` suite (the S1/S2/S3/S4/S5 gates as commands), plus a smoke test on the
  synthetic fixture pack that never needs a big model.
- New suites to add: `suite:funcscreen`, `suite:prepost`, `suite:pipeline_gate` (runs a tiny fixture through
  convert → gate → prune → gate).

## Order

1. S1 (freeze baseline) → 2. S4 (dataset manifests, cheap) → 3. S2 (MoE control, the expensive one) →
4. S3 (pruning loop on the gates) → 5. S6 (tests alongside) → 6. S5 (fine-tune/RSI, last).

## Not run / open

- The prepost "1,000 question" harness was a missing spec; `data/prepost/prepost_1k.jsonl` + `tools/prepost`
  now exist but have not been run on a pack in this session.
- No fine-tune or RSI round has been run; S5 is a plan only.
- Nothing in S1-S3 was re-run today: the numbers quoted come from `research/masterplan.md` and
  `research/PLAN-CONTINUATION-2026-11-12.md`.
