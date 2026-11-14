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

**Correction (2026-11-14):** the nyx row does not reproduce — neither the 41.75 ms `step2` nor the 0.643x. Medians over
four runs on the same pack/corpus/prompt count give **1.09x**, with a pass at **1.52x** one step (§13, §14). The
plain arm alone moved 64↔77 tok/s between runs on that host, so a single row here is not a measurement.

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

**Reading (superseded by §13):** fused GEMVs cost **15.95 ms** for two tokens (~1.45× one step, saving ~6 ms vs
21.94 ms for two separate GEMV passes) — fusion helps the matmuls. The 32.75 ms `step2` wall in this single run is
**not reproducible**: the paired probe measures 20.2–20.5 ms on the same host, corpus and thread count, and the
no-snapshot arm (§13) shows the 20.2 MB GDN snapshot costs 0.14–1.64 ms, not ~13 ms. The suspected "~16.8 ms of
non-GEMV/orchestration" was an artefact of `step2` having no `TS` transitions of its own (its per-token work was
bucketed as `embed`). What is left of the sentence is what actually holds: on nyx the pass is 1.52x one step, and
~94% of it is the fused GEMV itself.

**Implication (resolved in §13):** `t_step2/t_step` is already **1.52**, well under 2, and the snapshot/rollback
scheme is cheap enough not to be worth changing further. B1's remaining item is worth ~0.04 step (folding the
duplicated per-token `norm+fold`/`gdn_mid`); B2 is answered — `rows8_b2` is the right shape, and "two sequential
steps" *is* the 2×`rows8` alternative it beats.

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


## 13. B1/B2 answered: the two-token pass is kernel-bound, and §11's attribution is withdrawn

**New probe:** `tools/specbench/probe.py` — one process, one state, four arms on the *same* tokens, medians over
`--reps` samples, every sample preceded by the same untimed prefill. It also checks the arms against each other:
`step2` must equal two sequential steps token for token, and the no-snapshot arm must equal the shipped one.

    python -m tools.specbench.probe --pack B:/models/packs/bonsai-2b-v2 \
        --corpus B:/models/corpora/scale-gate/pycode/pycode.txt --prefix 60 --reps 7 --times

`nyx` (Core Ultra 9 285H, 6 P-cores pinned, avx2 tier, `bonsai-2b-v2`, pycode token 60, 5–7 reps, 2026-11-14):

| arm | median ms | min ms | x step |
|---|---:|---:|---:|
| one step | 12.91–13.42 | 12.61 | 1.000 |
| `step2` (snapshot on, shipped) | 20.22–20.47 | 18.91 | **1.525–1.566** |
| `step2` (snap = NULL) | 19.21–20.34 | 17.98 | 1.488–1.515 |
| `rollback` (`kc_state_load`) | 1.56–1.65 | 1.51 | 0.120 |

**Per-stage counters** (same run, thread 0 between sync points; `kc_step2` now has its own `TS` transitions, so its
non-GEMV work is no longer bucketed as `embed`):

| stage | step | step2 | delta |
|---|---:|---:|---:|
| embed | 0.01 | 0.02 | +0.01 |
| norm+fold | 0.33 | 0.68 | +0.35 |
| **gemv** | **12.91** | **18.60** | **+5.69** |
| gdn-other | 0.78 | 1.48 | +0.70 |
| attn-other | 0.26 | 0.54 | +0.28 |
| ffn-other | 0.21 | 0.46 | +0.25 |
| head | 0.23 | 0.24 | +0.01 |

(The columns sum ~8–10% above the wall time because thread 0's spans overlap work the other threads are still
finishing; read the gemv column's ratio, not the sum.)

**What this retires.** §11 blamed ~13 ms of non-GEMV work per pass, with the 20.2 MB GDN snapshot as the prime
suspect. That does not survive the no-snapshot arm: an 18-layer snapshot of `M`+`conv` is **0.14–1.02 ms per pass**
with the copy spread across the six threads, and **1.64 ms** with the old single-thread `memcpy` under `omp single`
(measured by restoring that exact code and re-running the probe). The ~13 ms was never the snapshot, and the
28.33 ms / 2.19x `step2` from §3/§11 **did not reproduce** on this build at all: the same probe, corpus and thread
count give 20.2–20.5 ms for the shipped path. Treat §11's attribution as withdrawn; the single runs behind it were
taken on a host whose plain-step rate also moved 64↔77 tok/s between runs (§14).

**What the pass actually costs, and why it cannot go much lower with this kernel.** Two tokens stream the same
470 MB of pair codes once but do **two** table lookups, permutes and FMA chains per weight word. The measured split:
one step 12.91 ms of GEMV (≈ 36 GB/s of codes, against ~80 GB/s measured stream on this box), the second token adds
**5.69 ms** with no extra bytes read. So on this machine the ternary pair-code GEMV is **compute/latency-bound, not
bandwidth-bound** — which is the opposite of the branch's standing premise ("decode on that machine is
memory-bandwidth-bound, so bytes read a token is the currency"). The bytes-per-token argument still governs *which
code width* to ship; it does not explain, and cannot fix, `step2`.

Consequences:

- The rewrite of the snapshot copy (all threads copy a slice of `L->M`/`L->conv`, ordered by the worksharing loop's
  barrier instead of an `omp single` memcpy) is **kept**: it costs nothing and saves 0.5–1.5 ms a pass (1.64 → 0.14–1.02 ms).
- The `TS` transitions added to `kc_step2` are **kept**: they are the measurement that made this section possible.
- B2 is answered without a new kernel: fused `rows8_b2` is *already* the right shape — a `step2` pass is 1.52x one
  step for two tokens, against 2.00x for two separate passes, so fusion saves 0.48 of a step. There is no second
  `rows8` pass to compare it with; the alternative (two passes) is what "two sequential steps" measures.
- Remaining headroom on the pass is ~0.04 step (getting 20.34 → 19.5 by folding the duplicated per-token
  `norm+fold`/`gdn_mid` into single calls). At 1.52x a pass, that is a 2% change in a 1.09x win. **Not worth a kernel
  rewrite**; the honest next lever is acceptance (§15).

## 14. A0 measured properly on nyx: 1.09x, not 0.643x — and the host is noisy

Same pack, corpus, prompts (64 new tokens), 6 P-cores, `kindi bench-spec`, 2026-11-14. `bench-spec` now reports the
**per-prompt** ratio as well as the summed one, prints the host's 1-minute load, and takes `--offset` so a slice can
be named (acceptance differs between the halves of one corpus file: 0.715 on windows from token 0, 0.787 from token
8,445 — same model, same drafter).

| run | slice | plain tok/s | spec tok/s | summed | per-prompt median | acceptance |
|---|---|---:|---:|---:|---:|---:|
| 1 | offset 8445, 6 prompts | 67.53 | 69.86 | 1.035x | 1.074x | 144/195 = 0.738 |
| 2 | offset 0, 6 prompts | 60.85 | 66.82 | 1.098x | 1.093x | 148/188 = 0.787 |
| 3 | offset 8445, 6 prompts | 56.49 | 63.20 | 1.119x | 1.176x | 144/195 = 0.738 |
| 4 | offset 0, 6 prompts | 62.81 | 68.35 | 1.088x | 1.119x | 148/188 = 0.787 |
| — | offset 0, 4 prompts ×5 runs | 64.4–73.0 | 64.3–69.9 | 0.958 / 1.009 / 1.027 / 1.030 / 0.992 | — | 88/123 = 0.715 |

**Median: 1.09x summed, 1.11x per-prompt median**, at acceptance 0.74–0.79 and a 1.52x pass. That is within the
arithmetic — `(1 + p) / 1.52 = 1.15–1.18` — and it replaces the 0.643x in §1.

**Variance, stated so nobody re-derives it:** the same configuration, back to back, produced 0.913x and 1.706x while
the plain arm moved 76.8 → 39.5 tok/s (host load 1.3 → 3.7, another user's `opencode`/`firefox` on the same box). The
64↔77 tok/s swing in the *plain* arm is why §1's single-run table was wrong. On this host a single end-to-end ratio
means nothing; the stable numbers are the probe's pass ratio (§13) and the pooled acceptance (§15), and any end-to-end
claim needs ≥4 runs with the per-prompt median reported beside the sums.

## 15. A3 acceptance: what a static spine buys, and where the ceiling is

**New probe:** `tools/specbench/accept.py`. Greedy continuations come from the model once (`Engine.generate`), then
three drafters replay them offline: the shipped `Ngram(nmax=4)`, that same index falling back to a **static spine**
built from a *disjoint* half of the corpus, and the longest-contiguous-suffix proposer from §9. A proposal that
matches the greedy token is exactly a proposal `kc_step2` would have accepted, so token identity is automatic. The
walk is checked against the engine: on the same windows the shipped path's own counter read 79/92 = 0.859 where the
walk read 0.879 (i9-9980HK, `pycode`, 4 prompts of 48 + 48 generated, 2026-11-14):

| drafter | accepted / drafted | rate | accepted tokens / 192 generated |
|---|---:|---:|---:|
| shipped dynamic n-gram | 153/174 | 0.879 | 153 |
| spine ∪ dynamic | 157/183 | 0.858 | **157** |
| longest suffix in context | 157/174 | 0.902 | **157** |

Read the last column, not the rate: the spine *fires* where the context has no match, so it drafts 9 more times and
hits 4 of them — the rate falls while the token count rises. Nine extra drafts for four extra tokens is +2% tokens
per pass on a 1.52x pass, i.e. **+1% end-to-end**. Neither the spine nor a longer contiguous match (§9) is the lever
here: on this in-domain code text the context-matching drafters are already at ~0.86–0.88 per token, and both
alternatives land within 4 tokens of each other over 192.

**Where the headroom would have to come from.** `(1 + p) / 1.52` at p = 0.88 is 1.24x — that is the ceiling for a
one-token draft on this kernel, and it needs a workload where acceptance holds near 0.9 (repetition-heavy edits,
re-emitting a block with one line changed) rather than in-domain prose. Anything beyond 1.25x needs a cheaper pass
(N > 2 tokens per pass, which needs a 4-token `kc_step4` and a drafter whose 2nd and 3rd proposals also hold) or a
different kernel — and the int8/VLUT kernels are not token-exact, so they cannot serve as verify.

**Repetition probe (local, 2026-11-14):** a synthetic repeat of one 120-line pycode block (`tools/specbench/corpora/repeat_pycode.txt`, 3 prompts of 48 + 48, `--spine-frac 0`) measured **58/106 = 0.547** dynamic/spine/longest — barely above break-even, not the near-1.0 ceiling. The shipped drafter is a 4-token context n-gram, so repeating a *block* does not help unless the next token is determined by the last ≤4; longer-range repetition needs a longer context or a suffix structure. The hypothesis that "edits/re-emits" are an easy win is therefore **not established by naive repetition** and needs a corpus whose continuations actually re-use recent spans in a way the drafter can see. Still not run: a true edit trace (same prefix, small diff) and lyre (N100).

## 16. Acceptance is corpus-dependent, and free prose crosses the break-even the wrong way

The same walk (`tools/specbench/accept.py`, `bonsai-2b-v2`, 4 prompts of 48 + 48 per corpus, local i9) over the four
`scale-gate` corpora, then 8 prompts on the two extremes because the spread is larger than the effect:

| corpus | prompts | dynamic accepted / drafted | rate | projected `(1+p)/1.52` |
|---|---:|---:|---:|---:|
| docs | 4 | 158/183 | 0.863 | 1.23x |
| pycode | 8 | 262/341 | 0.768 | **1.16x** |
| goqa | 4 | 106/155 | 0.684 | 1.11x |
| prose | 8 | 128/281 | **0.456** | **0.96x — a loss** |

These are token counts, not timings, so they repeat exactly; only the tok/s side is noisy. The 4-prompt pycode row was
0.879 and the 8-prompt row is 0.768 — the smaller sample was optimistic, which is why the table above carries the
bigger one on both extremes. Note the drafted counts differ too (281 of 384 positions on prose, 341 on code): the
drafter fires less often on prose and misses more when it does.

The break-even for this kernel is **p > 0.52** (§13), and free prose sits at 0.456: on that corpus speculation costs
about 4% where code and docs save 9–16%. A single flag cannot be right for both, so the feature has to know its own
acceptance. `cache.Runner.spec_next` now gates on a running estimate (`KINDI_SPEC_GATE`, default 0.55 after `KINDI_SPEC_GATE_N`
drafts, default 32): a request below the floor finishes on plain steps. `kindi spec-check` covers it (a floor the
request cannot hold stops drafting after one pass and leaves a plain-run state). Whether it pays is **not yet
established as a timed win**: on nyx prose (4 prompts of 48 + 96 from token 0, 2026-11-14) prompt 3 tripped the gate
at 8/32 and the other three held 42–43/48–50, but the three-arm `tools/specbench/gate.py` comparison was dominated
by run-to-run variance (plain 65.8 tok/s, gated 48.1, ungated 68.7 summed — so "ungated" read as a small win and
"gated" as a loss on a slice whose first three prompts were above the floor). The mechanism is correct and
token-identical; a clean paired timing claim needs the same host-drift discipline as §14 (≥4 runs, per-prompt
medians) and is open.

The spine's one real gain is on `goqa` (106 → 115 accepted, +8%, the largest of the four) — question phrasing repeats
inside a corpus even when the answers do not. On the 8-prompt arm it still reads 269/366 vs 262/341, i.e. +7 tokens
for +25 drafts: positive, small, and not enough to move a 0.52 threshold from 0.456.
