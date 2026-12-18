# Training / conversion pipeline: plan to finish it (updated 2026-12-18)

Continues `research/PLAN-CONTINUATION-2026-11-12.md` (§4-§8) and the measured state in
`research/masterplan.md` §1. Goal: one pipeline that takes a source model and produces a pack that is
**gated** (paired NLL + functional screen + pre/post outcomes), with datasets, fine-tuning and an RSI
loop built in — and that runs on the 9th-gen CPU first, with the 1.1.4 kernels caught up.

Nothing here is called lossless until the pair of gates passes: a 95% block-bootstrap interval on a
paired NLL walk **and** the functional/prepost screen. A sign is not a result. Report what was not run.

## What exists today (do not rebuild)

| stage | code | state |
|---|---|---|
| GGUF → pack (dense ternary) | `kindi/convert.py`, `kindi/recipes.py`, `kindi/archs.py` | works on shipped profiles (bonsai 2B/4B/9B/27B) |
| refit / ternary packing | `kindi/refit.py`, `kindi/gsq.py`, `kindi/rco.py` | refit +0.021 nats over QAT original; scales/norms arms measured |
| MoE convert | `kindi/moeconv.py` (streamed writer on this branch) | qwen3moe re-quant loses +7.38 nats — **control must come from refit/distill, not from re-quant** |
| pruning / merge | `tools/expert_merge/{routes,prune,superex,merge,mergepack,real}.py` | prune 112 lossless within 0.02; merge killed; guard shipped |
| gates | `tools/nll.py` (`_bootstrap`), `tools/kl.py`, `tools/funcscreen` (40 items), `tools/astvalid`, `tools/prepost` (1k prompts), `data/prepost/prepost_1k.jsonl` | NLL + funcscreen + prepost exist |
| training / research loop | `tools/bitnet_qat`, `tools/autoresearch_eval.py`, `tools/minion_lab`, `tools/datahub` | pieces; not wired into one loop |
| BitNet Triton kernel study | `tools/bitnet_gemm/` (kernel, reference, tiling, host probe, fp16 simulation) | fp16 epilogue at K=1024 simulated on host (below); never run on a device |
| repo gate | `python -m tools.selftest` | runs every `suite:*` |

### New host measurement: fp16 epilogue at K = 1024 (no GPU needed)

`tools/bitnet_gemm/reference.simulate_fp16_epilogue()` simulates the Triton kernel's arithmetic
against the fp32 reference (`python -m tools.bitnet_gemm.test_bitnet`, 10 checks). M=64, N=256,
standard-normal activations, random ternary weights, scales in [0.5, 1.5]:

| arm at K=1024 | max abs | rel L2 | max abs / RMS | argmax changes |
|---|---:|---:|---:|---:|
| a fp16, acc fp32, out fp32 | 0.0341 | 2.08e-4 | 1.21e-3 | 0 / 64 |
| **a fp16, acc fp32, out fp16 (kernel)** | **0.0651** | **2.94e-4** | **2.30e-3** | **0 / 64** |
| a fp16, acc fp16, out fp16 | 0.1856 | 7.14e-4 | 6.56e-3 | 0 / 64 |
| a fp32, acc fp32, out fp16 (epilogue only) | 0.0620 | 2.08e-4 | 2.19e-3 | 0 / 64 |

Relative L2 is flat from K=256 to K=4096 (2.98e-4 / 2.94e-4 / 2.92e-4). **Decision:** keep the fp16
output store for activations (its 2.94e-4 is the same size as the fp16 input cast, 2.08e-4); do not use
fp16 accumulation (2.4x worse); use fp32 output only where bit-exact logits matter (speculative
verification against CPU logits). Device run still pending.

## S0 — Catch up the kernels and speed work that still carry over

The 0.3.0 branch work is being ported to `intel-1.1.4` (`e05581d` on `upstream/main` `c5bc22d`). Keep
what was measured; do not re-build what was rejected.

| item | where | measured | action on `intel-1.1.4` |
|---|---|---|---|
| two-token verify pass (`rows8_b2`, `kc_step2`, `kc_state_load`, `KINDI_CPU_SPEC`, `generate_spec`, `kindi spec-check`) | 0.3.0 `kindi/kcpu.c`, `cpu.py`, `server.py` | 1.351x one-token cost for 2 tokens; bit-exact to two steps; +1.18x e2e at 0.86 draft acceptance; break-even ~0.4-0.5 | **port first** through 1.1.4's `rows8_impl` dispatch; keep scalar reference |
| vector-LUT surface (`kc_vlut_gemv`, `kc_b2_gemv`, `tools/vlut/`) | 0.3.0 `kcpu.c` | measurement only, int8 activations not exact | port as measurement only, not decode |
| ISA tiers + CPUID dispatch | 1.1.4 `cpu.py`, `kcpu.c` | avx2-fma / avx512 / avx / sse4.1 / neon / scalar, q2/q5 sdot GEMM | **keep upstream's**; add `rows8_b2` to the tiers |
| `cputune.py` remainder | branch `intel-npu-gpu-acceleration-7749e` | physical-core threads, P-core affinity, THP off, governor advice, OMP env | merge into `cpu.py` (1.1.4 already has `_affinity`, `_physical_cores`) |
| MoE paging (`moe_fetch`, `kc_stage`, `--paircodes`) | 0.3.0 `kcpu.c`, `moe.py` | — | diff against 1.1.4 `moe_cpu.c` before porting |
| Intel Arc (B-series, `0xe2xx`), K6000 (cc 3.5), `intel.py` | 1.1.4 `kindi/arc/`, `tools/install_arc.sh`, `install.sh` | upstream measured B70 Qwen4 2,957 / 75.82; dual K6000 Inkling 191.2 / 20.32 | **use upstream**; our `intel.py` not ported; `ov_build.py` stays a comparison arm only |
| T-MAC tiled LUT | `tools/bitnet_gemm/tmac.cpp` | 1.80x [1.71, 1.91] tiled vs untiled at expert width, but pair table beats both by 2.8-2.9x at 14336x4096 in one process | not for the engine; keep as a studied alternative |
| unpack-on-the-fly GEMM shape | `tools/bitnet_gemm/` | unpack costs half a GEMM at 2048³ on the i9; byte table beats shifts 3.6-3.9x | right for Arc, wrong for the 9th-gen CPU — engine uses pair table |
| rotation before ternary rounding | `tools/rotq/` | −2.6% weight error but +1.5-2.1% worse on expert matrices; parked | only re-open with an early-attention paired NLL walk (now part of RCO+GSQ, S2b) |
| fp16 epilogue decision | `tools/bitnet_gemm/` | 2.94e-4 rel L2 (fp16 store) vs 2.08e-4 (fp32 store), 0 argmax changes at K=1024 | fp16 store for activations; fp32 only for bit-exact logits |

**Port gate:** `python -m tools.selftest`, `kindi spec-check`, token-exactness on the 2B pack at 8
threads; record read/write tokens/s and draft acceptance on the 2B pack. Keep the 1.1.4 CPU table in
`docs/CARDS.md` and this branch's numbers apart (different versions).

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

### S2b — RCO + GSQ converter upgrade (`--mode rco-gsq`)
Replaces the single-shot converter's assumptions. New module `kindi/rco_gsq.py`, wired into
`kindi/convert.py` (and `kindi qat-pack` where applicable) **before** packing codes:
1. **RCO (Rotation-Calibrated Outliers):** SmoothQuant-style per-channel activation scaling from a
   128-sample calibration set + block-diagonal Walsh-Hadamard rotation (`block_size=128`, powers of 2)
   to spread sink spikes before grid snapping. Keep the inverse transform on the activation path, so
   the pack stays bit-consistent; record `smooth_factors` in the manifest.
2. **GSQ (Hessian/Fisher-weighted grid snapping):** diagonal curvature `H_ii = E[x_i^2]` per group,
   `fisher_power` weighting in the per-group scale solve (`q_codes`, fp16 `scales`), 3 coordinate-descent
   steps for ternary (`thresh = 0.5 * scale`) and symmetric 3-bit IQ3-like grid for the alternative arm.
   Log `weighted_mse`.
3. CLI: `kindi convert --mode rco-gsq --calibrate-data <jsonl> --rco-hadamard --gsq-fisher`.
4. **Gates:** paired NLL delta against the same-baseline pack with 95% CI; a proposed screen gate is
   paired delta < +0.05 nats unrefit before any fine-tune; funcscreen ≥ baseline. Must also test the
   no-rotation control (rotation was parked before on weight error alone — only an NLL gate reopens it).
5. Tests: Hadamard orthogonality, block reshape order, error against dense fp32 reconstruction, a synthetic
   pack round-trip, and that `kindi convert --mode rco-gsq` produces a loadable pack in `tools/selftest`.

### S2c — Post-quant refit and subspace-rotation distillation
- Teacher = original FP16/BF16 model (or its logits/hidden states); student = fake-quant graph of the S2b
  pack. 300–800 steps forward/reverse KL distillation + NLM radial projection (freeze radial norm bloat)
  and tangential LoRA updates so the grid stays crisp; export refined scales/codes and fold LoRA deltas
  into scale factors where possible.
- Objective/gate from the proposal: paired NLL `delta_nats < -0.005` on the held-out 1,785-token walk
  (interval must exclude 0; if it covers 0 the arm is "not established"), plus funcscreen and prepost.
  This is the "strictly beats the unquantized original" claim — keep it as a hypothesis until measured.
- **Worker / hardware:** local 24 GB GPU or Colab/Kaggle L4/T4x2; no cluster needed.
- **RLVR verifier-in-the-loop:** candidate patch or Lean 4 proof gets reward +1 only if
  `lake env lean` or `pytest` exits 0; optimise with the same subspace-rotation LoRA rule. Run only
  after S2c KL distillation is non-floor (S5 gate).
- **Draft-head distillation:** train/fine-tune the 2-token MTP / DSpine head
  (`kindi.bonsai25_mtp` / `kc_step2` path) on the **post-quant student logits**, not the FP16 teacher;
  gate `draft_accept >= 0.85` on `kindi spec-check` (break-even ~0.4-0.5).

### S3 — Layerwise / progressive pruning loop
- One reusable loop: per-layer profile (mass, saliency = mass × output, super-expert flag) → budget per layer
  → apply → run paired NLL at the new budget → keep/ roll back.
- Uses `prune.py` with `--protect-json` from `superex.py`; budgets non-uniform only once S1/S2 gates exist.
- **Gate:** every stage reports paired delta + CI + bytes saved; a stage that regresses is rolled back.

### S4 — Datasets, SFT corpus and manifests (`tools/datahub`)
Build the domain corpus from what the lab already has, with deterministic checks:
- **Local sources:** `kindi-intel` git commits/diffs (issue/error trace + before code → root-cause + unified
  diff), kernel/mod and test logs, `research/` docs, coding-agent transcripts and their errors, fixes and
  failed attempts (from this session's logs), Graphify `research/wiki/*/graph.json` node/edge text.
- **Existing cleaned data at `B:/datasets`** (`clean/eq_cleaned.jsonl`, `traces`, `zcode`, `trace-miner`,
  `distilling`, `wave26_pure`, `tiny-code-stories-real-v3`, etc.): register a subset per role (calibration
  / train / eval / held-out) — never train on eval sets.
- **HF additions (streamed, capped):** APRIL Lean 4 proof repair (`uw-math-ai/APRIL`, broken proof +
  compiler error → repaired proof), LEAN-GitHub / InternLM Lean-Workbook, CLEVER/VeriSoftBench, and a
  tested Python code set. Lean 4 formal statements for kernel invariants (AVX2 alignment, loop bounds,
  tensor shape contracts) are allowed as synthetic examples only if they compile in CI.
- **Hygiene:** replace email / user paths / IPs / API keys with placeholders before writing; reject rows
  with unexecuted inline code blocks or no-progress loops; dedup by SHA-256; length bounds; balanced code
  fences; >100 deterministic dataset tests (`tools/datahub` suite); contamination check against
  funcscreen, prepost-1k and the eval sets; a run fails if a training manifest references an eval corpus.
- **Manifest fields:** hash, licence, role, source, tokenizer, token count, contamination result.

### S5 — Fine-tune and RSI loop (only after S2 passes)
- Ternary-aware fine-tune with STE (`tools/bitnet_qat` lessons), distillation from the teacher
  (logits + hidden + traces), and verifier-gated selection: sample k, keep what `astvalid`/tests accept.
- **RSI loop:** sample → verify (Lean 4 / pytest / AST) → keep verified traces → train → gate. Each
  round ends with S1's pair. A round is kept only if the interval excludes zero; otherwise it is discarded.
- **Gate:** prepost-1k paired delta and funcscreen pass-rate; contamination check from S4.

### S5b — Evaluation stack (two tiers, Docker-isolated)
Run every candidate pack through the same two tiers before/after quantization, token matching and
pre/post training:
1. **Fast static tier (in kiri or a Python container):** `lm-evaluation-harness` or `lighteval` against a
   local checkpoint or OpenAI-compatible endpoint (llama-swap / vLLM / OVMS). Six-domain suite:
   - symbolic/compositional math: GSM8K, MATH-500, GSM-Symbolic (OOD numbers);
   - formal logic/algorithmic: BBH, ZebraLogic, Dyck/SCAN;
   - coding: HumanEval+, MBPP+, LiveCodeBench, BigCodeBench;
   - scientific: ARC-Challenge, SciQ, GPQA-Diamond (small checkpoints use ARC-C/SciQ);
   - instruction/calibration: IFEval, TruthfulQA;
   - token-matching / long prompts (512–4k) for quantization sensitivity, pre/post training.
   Run every checkpoint interval (~2–5 min on a local GPU); log to `results/` JSON.
2. **Containerized agent tier (Harbor in Docker/kiri):** `harbor run --dataset harbor-index@1.3
   --agent terminus-2 --model openai/<endpoint> --n-concurrent 2` (82 audited tasks incl. Terminal-Bench
   2.0, SWE-Bench Verified subset). Trigger **only** for checkpoints that pass the static tier and the
   geometric/loss gates (dial slope / CKA / paired NLL CI) so container cycles are not burned on
   unconverged weights.
- **Gate:** an eval report per pack with task scores, intervals where applicable, latency/throughput and
  the endpoint/pack hash; a regression vs the S1 baseline blocks promotion. No cross-corpus delta mixing.
- **Kiri note:** Harbor spawns task/verifier containers and needs a Docker socket (run on a Linux node
  with Docker or kiri); run lm-eval/lighteval inside kiri or a dedicated Python container. See
  `research/INFRA-RUNBOOK.md` for the compose file (`research/infra/docker-compose.eval.yml`).

### S6 — Tests built into the pipeline
- Every stage has a `tools/selftest` suite (the S1/S2/S3/S4/S5 gates as commands), plus a smoke test on the
  synthetic fixture pack that never needs a big model.
- Suites to add: `suite:funcscreen`, `suite:prepost`, `suite:pipeline_gate` (tiny fixture through
  convert → gate → prune → gate), `suite:rco_gsq`, `suite:klut`, `suite:epilogue` (the host simulation
  already runs inside `tools/bitnet_gemm/test_bitnet.py`; wire that into selftest).
- Dataset tests: >100 checks from S4. Converter tests: RCO+GSQ invariants. KLUT tests: lookup equality
  vs a naive n-gram counter, serialization round-trip, O(1) lookup bounds.

### S7 — Knowledge LUT for speculative drafting (`knowledge.klut`, experiment)
Compile domain corpora (Graphify graphs, repo diffs, Lean 4/code SFT, b:/datasets cleaned text) into a
compact external LUT that feeds the draft engine; the big model still verifies every token through the
bit-exact `rows8_b2`/`kc_step2` pass, so a bad draft costs acceptance rate, never output quality:
1. **Suffix-trie / variable-order Markov LUT:** token sequences depth 2–8, top-2 continuation per context
   (`(ctx_hash, d0, d1)` sorted u32 table, zlib; `O(log n)` binary search / mmap) for two-token drafts.
2. **Entity/ontology tuple LUT:** `(head, relation) -> tail tokens` from `graph.json` or domain triples;
   overrides n-gram on hit.
3. **Prototype:** `tools/build_klut.py` (builder + save/load + lookup) first; only port the lookup into
   `kcpu.c` if it pays. **Measure:** `draft_accept` and write tok/s on Qwen3.6-35B-A3B / Bonsai 2.5 27B
   with `KINDI_CPU_SPEC=1`, paired before/after. **Gate:** acceptance gain with interval excludes 0 and
   no NLL/funcscreen change (lossless by construction). Kill if acceptance does not move on real prompts.

## Experiment queue (what to try, in order)

| id | experiment | where | gate |
|---|---|---|---|
| E1 | port `rows8_b2`/`kc_step2`/spec loop to `intel-1.1.4` | local i9 (8 threads) | selftest, spec-check, token-exactness, tok/s |
| E2 | S1 dense ternary baseline freeze | local CPU | paired NLL CI + funcscreen + prepost |
| E3 | RCO (Hadamard + SmoothQuant) vs GSQ (Fisher) vs both, vs the no-rotation control | local 24 GB GPU | paired NLL CI; funcscreen |
| E4 | Post-quant KL distill (tangential LoRA + NLM radial projection) | Colab/Kaggle L4 or local | delta_nats < -0.005 with CI excluding 0; funcscreen |
| E5 | Dataset build from local diffs/logs/agents + `B:/datasets` + Lean 4 APRIL | local | >100 dataset tests; contamination clean |
| E6 | Static eval tier `lm-eval`/`lighteval` on the 6-domain suite; token-matching long prompts | kiri / GPU host | score + intervals + throughput; baseline comparison |
| E7 | Harbor containerized tier (`harbor-index@1.3`, Terminal-Bench 2.0) | Docker/kiri node | pass rate on gated checkpoints only |
| E8 | Draft-head distillation on post-quant student logits | local 24 GB GPU | `draft_accept >= 0.85` on spec-check |
| E9 | `knowledge.klut` LUT from graphify + domain data | local CPU | acceptance gain CI excludes 0; lossless verify |
| E10 | RLVR verifier loop (Lean 4 `lake env lean`, `pytest`) | local GPU / kiri | reward +1 only on exit 0; prepost/funcscreen gated |
| E11 | fp16 epilogue device run on Arc B50 | `sol` | `gemm()` vs `reference.gemm_packed()` within 5e-2 at K=1024; confirm host simulation |
| E12 | `nyx` k3s join, gitea on k3s with USB media, DNS, DNS names for services | root on tye/lyre/nyx | nodes Ready, gitea repo reachable, DNS resolves |

## Infrastructure

`research/INFRA-RUNBOOK.md` records the verified state (gitea on `lyre:3000`, k3s v1.37.2 on
`tye`/`lyre`, kiri on `nyx` and locally) and the exact commands that need root. Cluster work is blocked
on root because the kubeconfig is root-only and the harness refuses sudo over ssh; everything else in
this plan runs locally or in kiri.

## Order

1. S0/E1 (port kernels) → 2. S1/E2 (freeze baseline) → 3. S4/E5 (dataset manifests, cheap) →
4. S2b/E3 (RCO+GSQ) → 5. S2/E4 (MoE control, the expensive one) → 6. S5b/E6+E7 (eval stack alongside) →
7. S3 (pruning loop on the gates) → 8. S6 (tests alongside) → 9. S2c/E8+E10, S7/E9, S5 (fine-tune/RSI,
last).

## Not run / open

- The prepost "1,000 question" harness was a missing spec; `data/prepost/prepost_1k.jsonl` + `tools/prepost`
  now exist but have not been run on a pack in this session.
- No fine-tune or RSI round has been run; S5 is a plan only.
- Nothing in S1-S3 was re-run today: the numbers quoted come from `research/masterplan.md` and
  `research/PLAN-CONTINUATION-2026-11-12.md`.
- No RCO/GSQ module, KLUT builder or eval compose stack has been run; they are plans/experiments.
- The fp16 epilogue result is a host simulation (10 checks pass); no XPU/CUDA device run exists here.
- Remote k3s join, gitea migration, Harbor run and DNS need root on tye/lyre/nyx.
