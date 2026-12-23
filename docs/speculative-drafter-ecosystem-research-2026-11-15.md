# Speculative drafter ecosystem research — Bonsai/ternary/MTP/DSpark (2026-11-15)

**Purpose:** capture external findings relevant to this fork’s speculative decoding and MTP/drafter goals (incl. “speculative drafter per model”, n-gram/spec acceptance work, and staged `mtp`/`dspine`/`spec` assets). **Planning/research only — no compatibility, speed, or correctness claims for this fork.**

**Sources reviewed (user-provided + follow-ups):**
- PrismML-Eng/Bonsai-demo `SPECULATIVE.md` (DSpark for ternary/bonsai 27B families, not default Bonsai 2 27B; converter/runtime notes)
- `killy369/Ternary-Bonsai-2-27B-MTP-drafter-GGUF` (on-policy native MTP draft head GGUF, 64k draft vocab, patched-runtime requirement)
- `NOhhh/Ternary-Bonsai-2-27B-Speculative-Drafters` (community DFlash2/latent drafters, workload/device-dependent)
- `ProCreations/Ternary-Bonsai-2-27B-MTP`, `zhaoyilun/bonsai2-27b-mtp-repro` (continued MTP heads, Hadamard/graph/vocab-sharing integration constraints)
- note.com article `n8e0ef4f34894` (Ternary-Bonsai-27B DSpark comparison: OFF vs Q4_1 vs bf16 drafter; single-run)
- PrismML Bonsai 2 docs/whitepaper context (ternary formats, PQ2_0/PTQ1_0, runtime/format specificity)

## Key findings (synthesized)

### 1) Speculative decoding is lossless-in-distribution *when verification preserves target* — it is a speed lever, not an intelligence lever
- Bonsai DSpark notes and the note.com experiment both emphasize: at temp 0 / with proper verification, output distribution/quality is preserved; drafter quality affects **acceptance and speed**, not correctness of accepted output.
- **Implication:** align with fork rule — spec must be **token-identical** to the plain greedy/verifier path to be claimed correct; treat acceptance/tok-s as the optimization objective.

### 2) Drafter cost vs acceptance is the core tradeoff; lighter/cheaper drafters can win end-to-end
- note.com (RTX 5090, 60 tasks, single-run, same target): speculation ON yielded ~1.61x (Q4_1 drafter) and ~1.48x (bf16 drafter) vs OFF; **lighter Q4_1 beat heavier bf16** despite intuition, with similar resolved quality (C47/A50/B47, within single-run noise). Variance widened under speculation (hit/miss by predictability).
- **Implication:** for our n-gram/lookup/MTP paths, minimize per-draft overhead (vocab pruning, shallow head, cheap proposal) and tune draft depth/thresholds (`n-max`, `p-min`/gate) empirically per hardware+domain; deeper/heavier is not automatically better.

### 3) Acceptance is strongly domain/content-dependent; code/math/structured repetition draft best
- Bonsai DSpark: code/math gains larger, casual chat smaller; community/GreenBit/NOhhh/killy369 results show wide spread by workload, device, context length, and runtime.
- killy369 MTP head (on-policy, 64k draft vocab, depth 3): reported held-out next-token agreement 0.910/0.794/0.740 (d1/d2/d3), live acceptance ~0.77 code / ~0.57 prose; content-dependent.
- **Implication:** 80% acceptance is plausible only in favorable domains/conditions (repetitive/structured/agentic loops, well-matched drafts) — must be reported **per corpus/domain with token counts and paired CIs**, never as a blanket claim.

### 4) On-policy / target-aligned drafter training matters
- killy369: trained on **Bonsai 2’s own generations/hidden states** with inference-time-consistent masking; domain/content-specific acceptance observed.
- Aligns with 2026 spec literature direction (e.g. Draft-OPD/on-policy distillation): reducing train–inference mismatch improves acceptance over offline SFT plateaus.
- **Implication:** for “drafter per model”, prioritize **on-policy capture** from the exact target model+template+sampler in this fork; off-policy HF corpora are prompt/bootstrap sources, not sufficient by themselves.

### 5) Format/runtime/target coupling is strict (esp. ternary/Bonsai/MTP/DSpark)
- DSpark drafters are **target-specific**; published GGUFs may require conversion/quantization steps and compatible runtimes/builds (e.g. `gguf-dspark-to-dflash`, draft block size constraints, Prism/llama.cpp fork differences, v7 format notes). Bonsai 2 27B has no official DSpark drafter in demo context; older drafters not automatically compatible.
- MTP heads can require runtime/graph-path support (Hadamard-aware matmul paths, vocab sharing/packaging choices, backend flags) and careful integration to avoid per-token overhead dominating.
- **Implication for this fork:** do not assume external Bonsai/MTP/DSpark artifacts load or help here. Any integration must start from **format/ABI/runtime compatibility audit** + token-identical correctness harness, then paired perf measurement. Staged fork assets (`kindi/mtp.py`, `kindi/dspine.py`, `kindi/spec.py`) remain default-off/unverified.

### 6) N-gram/lookup vs learned drafters — complementary
- Learned heads (MTP/EAGLE/DSpark-class) can achieve higher acceptance when trained/matched; n-gram/prompt-lookup excels on repetition/copy/edit loops with near-zero model cost but is corpus-sensitive. Production systems often gate/adapt by rolling acceptance.
- **Implication:** pursue **both tracks** behind flags: (a) strengthen n-gram/lookup + adaptive gating on on-policy agentic/coding corpora (low integration risk, measurable now with assets), (b) evaluate MTP/drafter feasibility per model only with compatible format/runtime and on-policy data.


### 7) Target-specific draft model example: Qwen2.5-Coder-0.5B-QwQ-draft (tugstugi)
- **URL:** https://huggingface.co/tugstugi/Qwen2.5-Coder-0.5B-QwQ-draft (GGUF variants e.g. `MaziyarPanahi/Qwen2.5-Coder-0.5B-QwQ-draft-GGUF`)
- **Observed role:** a small draft model (based on `Qwen/Qwen2.5-Coder-0.5B-Instruct`) intended for speculative decoding with **QwQ** (reasoning target family, e.g. QwQ-32B) — i.e. a **per-target/per-family drafter pairing** rather than a universal drafter.
- **Relevance:** concrete reference for the “speculative drafter per model” strategy: pair a cheap, compatible drafter with a specific target (tokenizer/vocab/chat-template/behavior alignment and runtime support required). Useful exemplar when planning Qwen-family experiments in this fork **if/when** compatible target packs, tokenizer/template parity, and token-identical verification harness are available.
- **Cautions:** compatibility and acceptance are not transferable across targets/runtimes/formats; must be validated on our engine (fork `spec`/MTP path or external runtime) with on-policy, paired gates. No assumption that this artifact loads or improves performance here.


## Hypotheses to test (gated)
- **H-S1:** On local agentic/coding/replay corpora, optimized n-gram/lookup + request-level gating yields statistically significant tok/s gains on high-acceptance subsets without token-identical regressions (paired 95% block-bootstrap CI).
- **H-S2:** Draft-depth and threshold tuning (e.g. `n-max`, `p-min`/gate floor) dominates quality-of-drafter gains on memory-bound CPU/AVX2 decode in repetitive domains.
- **H-S3:** On-policy prompt/continuation capture materially improves n-gram cache hit/acceptance vs off-policy seeds for the same target/template.
- **H-S4 (future, asset-dependent):** A compatible MTP/learned drafter integrated into fork runtime can exceed best n-gram acceptance on target workloads, but only after format/runtime parity and token-identical verification.

## Required gates (non-negotiable)
- Token-identical output vs plain greedy verifier path for correctness-neutral spec claims.
- Paired measurements: same model/weights/quant, prompts/tokens/order, template/sampler/seed, hardware/env recorded; 95% block-bootstrap CI over per-step or per-request deltas; report N, corpus/domain, and acceptance definition.
- No cross-corpus Δ comparisons; no 80%/speedup/lossless claims without supporting runs.
- External drafter artifacts: verify license, provenance, target match, and runtime compatibility before any experiment; treat as untrusted until loaded and validated.

## Planning actions
- [ ] Add `@@`-level/spec-contract review for `kindi/spec.py` and staged `mtp/dspine` wiring inventory (default-off, CPU-safe).
- [ ] Build on-policy specbench/eval protocol over `docs/dataset-manifests/*` + local agentic/coding sources; log acceptance/length/tok-s.
- [ ] Design adaptive gating experiments (rolling acceptance, gate_n/gate thresholds) on repetitive corpora.
- [ ] For Bonsai/ternary targets in-scope: audit pack/format/runtime support in this fork before considering DSpark/MTP artifact trials; document incompatibilities explicitly.
