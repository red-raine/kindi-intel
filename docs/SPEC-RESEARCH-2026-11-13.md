# Speculative decoding on Intel CPU — why slower on nyx, and how to make it win

Status: research/experiment plan started 2026-11-13. Continues the `fold_on` correctness fix
(commit ab45f9f). This doc records hypotheses, measured baselines, and A/B/C experiments; it
does **not** claim a speedup without a paired, token-identical measurement.

## 1. What is measured (correctness fixed, speed host-dependent)

- Bug (fixed): `kindi/cpu.py` built the two-token pass's second `Model` (`m2`) without copying
  `fold_on`, so on rotated packs token 1 ran unfolded against folded weights (token 0 exact, token 1
  and recurrent state wrong). `kindi spec-check` is now green on the fixture and
  `B:/models/packs/bonsai-2b-v2`; `suite:speccheck` added.
- Drafter: parameter-free dynamic context n-gram (`kindi/cpu.py` `Ngram`, k=1 draft, `kc_step2`
  verify in `kindi/kcpu.c` `rows8_b2` / `gemv2`). No distillation, no static spine.
- End-to-end (same corpus/prompts, `pycode.txt`, 64 new tokens × 4 prompts of 48, identical 4/4):

| Host | plain | spec | ratio | acceptance | step | step2 | step2/step | ceiling (p=1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| i9-9980HK, 16 threads (local) | 17.34 tok/s | 20.69 tok/s | **1.193x** | 0.715 (88/123) | 53.11 ms | 85.08 ms | **1.602x** | — |
| Core Ultra 9 285H `nyx`, 6 P-cores pinned | 63.34 tok/s | 40.72 tok/s | **0.643x** | 0.715 (88/123) | 13.34 ms | 41.75 ms | **3.131x** | 0.64x |

- Live microbench on `nyx` (2026-11-13, `~/kindi-intel`, 6 P-cores, ctx 512, 60-token prefix):
  one step **12.95 ms**, two sequential **26.26 ms** (2.027x), `step2` **28.33 ms**
  (**2.188x** of one step, **1.079x** of two sequential). So the fused weight pass saves almost
  nothing vs doing two tokens separately on Arrow Lake, while on the i9 it amortized well
  (1.602x of one step, well under 2× sequential).

**Implication (reframes the kill):** speculation loses on `nyx` at current acceptance because
(a) `step2` amortization collapses on this microarchitecture and (b) 71.5% acceptance is not
enough when an accepted pair saves ~0 ms vs sequential but a rejection costs ~+15 ms over a plain
step. It is *not* evidence that a two-token verify is theoretically too expensive — the i9 proves
the opposite — it is evidence the current kernel/orchestration is tuned for a different regime and
the drafter is underpowered for this cost profile.

## 2. Hypotheses — why `step2` ≈ 2 sequential on Arrow Lake

To test (paired, same host/state/build where possible):

1. **Compute/port pressure, not bandwidth.** `rows8_b2` (AVX2) streams weight codes once but does
   ~2× table loads (`T` and `T2`, 2 KB/group each, hot in L1) and ~2× permutes/FMAs with ~12 live
   ymm accumulators (16 architectural ymm total) per inner loop. Lion Cove port layout / permute
   throughput and register pressure may dominate once single-step GEMV is fast (13 ms) rather than
   bandwidth-bound (53 ms). Compare: `rows8_b2` vs 2×`rows8` cost ratio by microbench; inspect
   spills/asm (perf/objdump) on nyx.
2. **Per-token serial overhead in `kc_step2`.** Per layer: batched GEMVs (`gemv2`) but per-token
   `attn_mid`/`gdn_mid` run sequentially; 18 GDN layers snapshot recurrent state
   (`memcpy` of `M`+`conv`, size = `NV*HK*HK + 3*CONV_CH` floats per layer) under `#pragma omp single`
   inside the parallel region (barrier/idle risk); dense FFN does batched gate+up/down GEMVs but
   separate silu/fold passes per token. Overhead that was negligible at 53 ms/step is material at 13 ms.
3. **Less memory-bound regime.** 6 P-cores + large caches + ~80 GB/s stream: if decode shifts toward
   compute/latency, reading weights once gives little vs reading twice from cache — so batching the
   stream stops paying.
4. **Build/tuning.** Local `-march=native` targeted the build host; earlier `-march=alderlake`/
   `x86-64-v3 -mtune=alderlake` were worse in single runs (not conclusive). Arrow Lake supports
   `avx_vnni` (present on nyx) — irrelevant to float-permute GEMV but worth a controlled build test.

## 3. Hypotheses — raising acceptance (target ≥ ~0.80 effective, or more tokens/pass)

- **Longer matches:** suffix automaton / SAM-style online index over generated+prompt context finds
  arbitrarily long suffix matches (vs fixed n-gram window) and updates in real time — reported to
  lift n-gram/MTP acceptance materially on repetitive/structured workloads (code, editing).
- **Multi-candidate / tree drafts:** draft k>1 tokens or a small tree; verify in one pass where
  possible. Current path drafts exactly 1 token (T=2).
- **Static + dynamic:** merge a corpus/static spine (built at convert/import) with the dynamic
  context index for domain prompts (code/math/science).
- **p-gram / skip-gram / primitive-gram variants:** relax contiguity to catch templated patterns.
- **Embedding/lightweight drafters (research):** `model2vec`/static token embeddings for a cheap
  similarity-based proposer (distillation-free to create); small distilled drafter (needs training,
  unlike n-gram) — only if n-gram/SA ceiling is insufficient.
- **Activation-informed focus (research spike):** profile which heads/layers/vectors activate on
  coding, math, science prompts (PyTorch/hooks on a reference model) to bias or specialize a drafter
  — speculative, requires a separate instrumented run and must not be assumed to transfer.

Literature pointers (to validate, not to cite as proof here): PLD/REST/Lookahead/SAM/suffix-automaton
decoding; N-gram trie for ICL; DistillSpec/Medusa/EAGLE for trained drafters; model2vec static
embeddings (MinishLab). NPU-drafter-on-CPU-verify wins depend on draft being *much* cheaper than
verify (heterogeneous sync can erase gains).

## 4. Experiments (A/B/C) — each gated

**A — drafter acceptance (token-identical output required)**
- A0 baseline: current n-gram, k=1, corpora {pycode, prose, docs, goqa} + math/code prompts.
- A1: suffix-automaton / longest-suffix-match over context (online), measure acceptance delta.
- A2: draft depth/candidate count (k>1, tree) vs step2 cost scaling (needs N>2 pass measurement).
- A3: static spine (corpus-derived) ∪ dynamic index.
- A4: p-gram/skip-gram match variants.
Metric: acceptance rate, accepted tokens/pass, end-to-end tok/s; paired greedy equivalence.

**B — verify/pass cost on nyx (and portability)**
- B0: attribute cost = 2×sequential vs step2; measure with timers/counters around gemv2 vs mid/ffn.
- B1: snapshot/memcpy + per-token serial-stage overhead isolation.
- B2: rows8_b2 micro-variants (unroll/register schedule, separate 1×rows8×2 vs fused) on nyx.
- B3: controlled build flags (`-march=native` vs arrowlake/x86-64-v4 where valid) — paired runs.
- B4: thread count/bind/schedule sensitivity at 6 P-cores.
Metric: step ms, step2 ms, ratio, tok/s; report variance (single runs so far = limitation).

**C — placement / accelerator split (research, then measure)**
- C0: CPU-only optimized (A+B). 
- C1: drafter on CPU, verify on CPU (current) vs drafter on NPU/iGPU if OpenVINO/runtime present in
  a pre-seeded docker on nyx — only if draft compute is offloadable and sync < savings.
- C2: feasibility of a tiny embedding drafter (model2vec-style table) produced at convert time.
Note: iGPU shares DDR5 bandwidth (~79 vs ~80 GB/s measured) so iGPU verify is not a decode win.

## 5. Next concrete actions

1. Measure baseline acceptance and step/step2 on nyx across corpora (pycode, prose, docs) with
   fixed seeds/prompts; record per-run variance.
2. Attribute step2 overhead: count GEMV calls/batched bytes vs serial mid/snapshot work; add an
   opt-in timing breakdown if cheap.
3. Prototype A1 (suffix-automaton drafter) offline/on-context and compare acceptance vs n-gram.
4. Run B2 microbench: fused `rows8_b2` vs two `rows8` passes (same weights, same 2 inputs) on nyx.
5. Try lyre (n100) for a low-power contrast point (ssh/docker) — different memory/ISA regime.

## 6. Not run / limitations

- Pass cost at N=4/N=8 not measured (N=8 kill was arithmetic from N=2).
- Single-run timings above (except live spot checks); no median/IQR yet.
- No NPU/OpenVINO drafter prototype run; nyx containers have no egress.
- lyre (N100) reachable via ssh/docker but has no local model packs/corpora (no egress to fetch);
  contrast-point benchmark not yet run there.
- Activation/PyTorch head-probing not run; model2vec/p-gram/suffix-automaton drafters are research
  hypotheses only until prototyped and measured token-identically.

## 7. A0 baseline measurements (2026-11-13, single runs, token-identical 4/4)

| Host | Corpus | new tok × prompts | plain tok/s | spec tok/s | ratio | acceptance | reported break-even |
|---|---|---:|---:|---:|---:|---:|---:|
| nyx (6 P, avx2) | pycode | 32 × 4 | 45.63 | 52.77 | **1.156x** | 0.632 (36/57) | 0.35 |
| nyx (6 P, avx2) | pycode | 64 × 4 | 63.34 | 40.72 | **0.643x** | 0.715 (88/123) | — (earlier) |
| local i9, 16 thr | pycode | 64 × 4 | 17.34 | 20.69 | **1.193x** | 0.715 (88/123) | — (earlier) |
| local i9, 16 thr | prose  | 32 × 4 | 10.78 | 12.73 | **1.181x** | 0.625 (40/64) | 0.35 |

**Reconciliation needed:** the live microbench gives `t_step2/t_step ≈ 2.19` on nyx
(`step2` 28.33 ms vs 12.95 ms; ≈1.08× two sequential 26.26 ms). With 1 draft/pass,
`E[tok/pass]=1+p` so spec beats *plain single-step* only if `t_step2/t_step < 1+p` (needs <1.63 at
p=0.63), which contradicts a 1.156x win unless the benchmark’s plain baseline, timing window, or
run variance differs from raw step cost. The 64-tok nyx pycode run showed 0.643x at higher
acceptance. **Do not treat any single ratio as settled:** collect medians (≥3 runs), record exact
prompt slices and prefill accounting, and compare against both `1/p`-adjusted step cost and
two-sequential cost.

**Derived constraint (from microbench, nyx):** if `t_step2 ≈ 2.03·t_step` (≈ two sequential) then
spec can at best match plain at perfect acceptance; if `t_step2 > 2·t_step` (2.19x observed live)
spec loses vs plain even at p=1 for k=1. Therefore on nyx, **reducing `t_step2/t_step` below ~2 and
toward 1.6 is as important as raising acceptance** — matching the i9 regime where amortization paid.

## 8. Where to look next (actionable)

- **B0/B1 (nyx, highest leverage):** attribute `kc_step2` overhead — fused GEMV share vs serial
  `attn_mid`/`gdn_mid`, per-token silu/fold, and 18× GDN snapshot `memcpy` under `omp single`.
  Compare `2*kc_step` vs `kc_step2` on identical state; try a build/instrumented path that times
  `gemv2` vs the rest (stage timers `kc_times` exist in C — expose/read if easy).
- **B2:** microbench fused `rows8_b2` vs two `rows8` passes on the same weights/inputs (single-thread
  and 6-thread) to see if fusion helps or hurts on Lion Cove.
- **A1:** prototype longest-suffix / suffix-automaton context drafter to measure acceptance headroom
  on pycode vs current n-gram (token-identical verify). Target: materially >0.72 on code.
- **A2:** measure pass cost at N=4/N=8 before any deeper drafter (currently only arithmetic).
- **C1 (nyx):** inventory NPU/OpenVINO availability inside pre-seeded docker images (`openvino`,
  `level-zero`, `intel-npu*` devices) — drafter-only offload is plausible only if sync << verify;
  iGPU verify ruled out by bandwidth parity.
- **Lyre (N100, 4C Gracemont/Alder-N, avx_vnni):** contrasting low-power host (no pack locally;
  would need an image/pack staged without egress).


## 9. A1 probe — longer contiguous suffix match (nyx, 2026-11-13, one run)

Simulated on greedy continuations (3 prompts × 64 new tokens, `pycode`, `bonsai-2b-v2`, 63 draft
opportunities each) comparing the shipped `Ngram(nmax=4)` vs a longest-suffix-in-context proposer:

| drafter | accepted | drafted | rate |
|---|---:|---:|---:|
| `Ngram(nmax=4)` (current) | 96 | 189 | 0.508 |
| longest suffix `nmax=128` | 96 | 189 | 0.508 |
| longest suffix `nmax=4`  | 96 | 189 | 0.508 |

Per prompt: 0.857, 0.349, 0.317 (identical across all three). **In this sample, allowing longer
contiguous matches gave no acceptance gain** — correct next tokens were not following longer prior
identical suffixes in context. This is a small-N, single-corpus signal (not a gate result): it
suggests headroom is limited for “bigger n / suffix automaton over context alone” on low-repetition
stretches, and points A1 toward repetition-heavy workloads, static corpus spines, multi-token/tree
drafts, or non-exact (embedding) proposers rather than just larger n. Token-identical verify still
required for any real drafter change.

## 10. C1 inventory (nyx, 2026-11-13)

- Devices: `/dev/accel/accel0` (NPU), `/dev/dri/card0,card1,renderD128,renderD129` present.
- Pre-seeded images include `openvino/model_server:2026.4.1-gpu`, `llama-swap-ovms:fork`,
  `openvino-comfyui:latest`, `ghcr.io/ggml-org/llama.cpp:server-openvino` (no egress).
- Implication: OpenVINO/NPU drafter-only experiments are *environment-feasible* on nyx if a draft
  model is small and sync overhead is measured; iGPU decode/verify remains bandwidth-parity-bound
  (~79 vs ~80 GB/s, §1/ACCELERATORS).

## 11. B0 stage-timing probe on nyx (2026-11-13, one run, 6 P-cores, bonsai-2b-v2)

Using `kc_get_times/kc_reset_times` (thread-0, sync-point accounting; `step2` does not emit the
same per-stage `TS` transitions as `kc_step`, so non-GEMV work in `step2` is mis-bucketed — treat
category split as indicative, totals as measured):

| case | wall ms | gemv | embed | norm+fold | gdn-other | attn-other | ffn-other | head |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 step | 12.70 | **10.96** | 0.01 | 0.32 | 0.74 | 0.21 | 0.20 | 0.25 |
| 2 sequential | 25.47 | 21.94 | 0.03 | 0.64 | 1.48 | 0.42 | 0.41 | 0.51 |
| `step2` (2 tokens, 1 pass) | 32.75 | **15.95** | 14.20* | 2.24* | 0.00* | 0.00* | 0.00* | 0.26 |

\*mis-bucketed in `step2` (per-token mids/silu/fold/snapshot/barriers fall outside gemv bucket).

**Reading:** fused GEMVs cost **15.95 ms** for two tokens (~1.45× one step, saving ~6 ms vs 21.94 ms
for two separate GEMV passes) — fusion helps the matmuls. But `step2` wall is 32.75 ms, so **~16.8 ms
is non-GEMV/orchestration** vs ~3.5 ms non-GEMV in two sequential steps: ~13 ms excess. Dominant
suspects (to isolate, not yet timed separately): **20.2 MB GDN-state snapshot memcpy per pair**
(18 GDN layers × (NV·HK·HK + 3·CONV_CH) × 4 B = 18 × 1.122 MB, copied under `#pragma omp single`
each `step2` for rollback) plus duplicated per-token `attn_mid`/`gdn_mid`/silu/fold passes and
extra barriers. On the i9 (53 ms/step) this overhead was a small fraction; on nyx (13 ms/step) it
erases the GEMV fusion gain.

**Implication:** the fastest path to `t_step2/t_step < 2` on nyx is likely B1 (cut snapshot/serial
overhead: snapshot-on-demand or cheaper rollback, fuse/deduplicate per-token non-GEMV work, reduce
barriers) and B2 (test if fused `rows8_b2` beats 2×`rows8` on Lion Cove at 6T), before/alongside
micro-tuning the GEMV kernel. Microbench shows the matmul fusion is *not* the culprit.

## 12. Intel guidance mapped to measured reality (2026-11-13)

Source notes: Intel “AI inference acceleration on Intel CPUs”, and the pasted Kindi/Core Ultra /
OpenVINO GenAI plans. Mapped against evidence on this branch:

| Suggestion | Fit here | Evidence / caveat |
|---|---|---|
| CPU P-core drafter + iGPU/XMX verify, USM zero-copy, avoid NPU for autoregressive draft | **Partly fits (draft placement), verify placement contradicted for decode** | Drafter is cheap CPU work (keep on P-cores). But decode/verify is weight-stream BW-bound and nyx measured **79.12 GB/s iGPU vs 80.02 GB/s CPU** on same DDR5 — iGPU verify adds no BW (§1). XMX/DPAS/SLM FlashAttention/INT8 KV writes are **prefill/TTFT** wins (compute-bound) — relevant to prefill, not to the decode-step speculation loss measured here. |
| NPU for static prefill chunks, embeddings/rerank/aux in parallel | **Plausible, untested** | `/dev/accel/accel0` present; pre-seeded OpenVINO images available (C1). NPU drafter must beat P-core latency minus sync — not measured. |
| N-gram / suffix-automaton spine (dynamic + static at convert), prompt lookup | **Aligned, but headroom nuanced** | Dynamic n-gram exists; A1 sim showed **no gain** (0.508→0.508) from longer contiguous matches on a low-repetition pycode sample — longer matches help repetition-heavy/editing workloads and with a **static corpus spine** (A3), not guaranteed generally. Token-identical verify required. |
| `fast-head` / 2-tier hot-cold or HNSW over 248k vocab | **Aligned (prefill/decode head cost)** | `kindi fast-head` centroids (1,024) exist; HNSW/2-tier graph not built. Can cut head scan; must preserve/measure correctness of top-token selection. |
| Hot-weight / expert co-activation reordering (METIS/spectral) at convert | **Plausible, untested** | Targets cache/SLM locality; needs calibration traces and a paired decode/quality measurement. Expert-row permutation exists for prune/merge, not for locality. |
| Ternary micro-tile DAG / dictionary dedup | **Speculative** | LUT side (tmac) exists but no measured win over pair-coded GEMV; compression vs decode overhead must be measured. |
| AVX-VNNI / AMX on CPU | **Scoped, relevant to int8 paths** | nyx has `avx_vnni`; current hot GEMV is float-permute/ternary pair-code (not dpbusd int8). Useful if/when an int8/q8 bit-exact-fast path is viable. |
| Gated-DeltaNet state snapshot/ring buffer for speculative verify | **Directly relevant** | We already snapshot GDN state per `step2` (20.2 MB, B0 suspect). A cheaper ring-buffer/rollback scheme is a concrete B1 experiment. |

