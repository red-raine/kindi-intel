# Accelerators on this branch: K6000, Arc Pro B50, Core Ultra iGPU

**Status:** plan, nothing measured on any accelerator yet. Every number below is either a published
datasheet figure (cited) or a measurement already in this repo. No accelerator row below has a paired
gate run, so no row is a claim of speedup.

**The currency is bytes read per token.** Decode is memory-bandwidth-bound on this class of model, so
the only question an accelerator answers is *how many bytes per second can it stream*. Everything else
(nominal TOPS, tensor cores, cache size) is second-order here.

## 1. What the host does today (the number to beat)

From `docs/CPU-PERF-2026.md`:

| | value | where |
|---|---|---|
| host DRAM | dual-channel DDR4-2667, 42.7 GB/s peak, **26 GB/s measured achievable read** | `docs/CPU-PERF-2026.md` |
| GEMV at decode | **18–19 GB/s**, 12–13 GB/s of that real DRAM stream; issue-bound, not bandwidth-bound | same, §"Throughput does not depend on the working set" |
| weights per token | **~0.43–0.51 GB/token** | same |
| bandwidth ceiling | **~49 tok/s** at 25 GB/s / 0.506 GB | same |
| shipped 2B pack | **20.0–21.1 tok/s**, GEMV is 80–82% of a token | same, 2026-11-08 |

So the host is at ~40–80% of a ceiling it already cannot reach because the GEMV is issue-bound. An
accelerator helps only if it both *streams faster* and *issues the arithmetic wide enough* to use that
stream. That is the honest bar, and it is why section 4 rejects the iGPU outright.

## 2. What the fork already has (do not rebuild this)

This fork is **not** a CPU-only engine with a GPU path bolted on later; it carries upstream's GPU stack:

| piece | what it does |
|---|---|
| `kindi/engine.py` | `import cupy as cp`; `KINDI_DEVICE=cpu` or a missing CuPy falls back to `kindi.cpu.Engine`; otherwise launches GPU kernels, and `kindi/tp.py` for two-card tensor parallel |
| `kindi/gpudrv.py` | the **shim pattern**: launch plans/events/graphs call the CUDA *driver* API by name (`cuLaunchKernel`, `cuGraphLaunch`, …); on ROCm an object with the same names forwards each call to its HIP twin. Contexts are the only layout difference |
| `kindi/spec.py`, `spec.cu`, `speccheck.py` | kernel-graph replay and speculative machinery, CUDA-side |
| `kindi/*.cu` | `kindi.cu`, `chunk*.cu`, `gemma4*.cu`, `dsv41_gpu*.cu`, `lightning*.cu`, `nbq*.cu`, `f16p.cu`, `spec.cu` — the actual kernels, all CUDA C |

`kindi/gpudrv.py` arrives at `6ac903e Kindi 0.3.0`, so this backend shape has been in the tree since
0.3.0. **Any new vendor should be a third shim, not a rewrite.** That is the single most useful thing
the upstream read produced: HIP support cost a translation layer, not a kernel fork.

## 3. NVIDIA K6000 — upstream already supports it, officially

Upstream's README states **"NVIDIA, compute capability 3.0 (Kepler) or later"** and its tested list
includes the **Quadro K6000**; `CHANGELOG.md` records a "Docker image with the CUDA 10.2 / CuPy 9.6 stack
that Kepler needs" and "The installer runs the 27B on this 12 GB Kepler card." The kernels were tuned on
GK107 — same SMX ISA (compute 3.5) as the K6000's GK110.

| K6000 (GK110) | value |
|---|---|
| compute capability | 3.5 (SMX), no tensor cores, no DP4a-class path |
| memory | 12 GB GDDR5, **288 GB/s** (11× the host's 26 GB/s) |
| toolchain | CUDA **10.2** toolkit, driver **470** branch, CuPy **9.6** |
| ceiling if saturated | 288 / 0.506 ≈ **569 tok/s**; at the host's achieved fraction (~70%) ≈ **400 tok/s** |

**A1. Get the fork running on the K6000.** Reuse upstream's build path rather than inventing one:
`_cupy_arch_fix()` in `kindi/engine.py` must be told `sm_35`, and the CuPy/CUDA pins must be the 10.2 /
9.6 stack (a modern CuPy will not emit SMX code and CUDA 12 dropped Kepler entirely). Cost: one
toolchain install, no kernel edits expected — the kernels are upstream's own and upstream tested them on
Kepler. **Gate:** token-identity against the CPU engine on a fixed prompt (the `spec.py`/`cpu.py`
bit-exactness trick already used for AVX2 vs scalar), then tok/s on 40 tokens, then a paired NLL walk
to prove the GPU path is the *same model*, not a re-quantisation. **Kill:** if tokens are not identical
at matched pack, it is a numerical bug, not a speed result, and the row does not count.

**A2. Decide whether Kepler's 12 GB buys anything.** A 2B pack fits and a 27B pack does not (12 GB is
below the 27B's weight bytes), so on this card the interesting case is the small pack at ~11× bandwidth.
That is likely the largest real decode win in this whole document, and it costs the least.

## 4. Intel Arc Pro B50 — the one that could actually win

Published (Intel ARK / datasheet / quick-reference guide):

| Arc Pro B50 | value |
|---|---|
| silicon | Battlemage BMG-G21, 16 Xe2 cores, **128 XMX engines** |
| memory | **16 GB GDDR6, 224 GB/s**, 128-bit, ECC supported |
| compute | 10.65 TFLOPS FP32, **170 TOPS INT8** dense |
| board | **70 W from the slot**, dual-slot low-profile, **PCIe 5.0 x8 (x8 electrical)** |
| ceiling if saturated | 224 / 0.506 ≈ **442 tok/s**; at 40% ≈ **177 tok/s** — still ~8× today's 20–21 |

224 GB/s is **8.6× the host's 26 GB/s** and it is *dedicated* — it does not compete with the CPU for
DDR4 the way an iGPU does. That is the whole case for this card.

The obstacle is not bandwidth, it is that a B50 cannot run CUDA at all. Two routes:

- **Level Zero (`libze_loader`) as a third `gpudrv` shim.** Closest to the existing pattern:
  `zeModuleCreate`/`zeKernelCreate`/`zeCommandListAppendLaunchKernel`/`zeGraph*` mirror
  `cuModuleLoad`/`cuLaunchKernel`/`cuGraphLaunch`. But the *kernel source* is still CUDA C, and Level
  Zero takes SPIR-V — so the shim alone does not finish the job.
- **OpenCL C 3.0** (B50 lists OpenCL 3.0 support). No SPIR-V toolchain needed and it is the cheapest
  honest port: rewrite the one hot kernel, not the stack.

**A3. Port exactly one kernel, not the stack.** The decode token is 80–82% GEMV (`docs/CPU-PERF-2026.md`),
so the experiment is a ternary weight GEMV/GEMM in OpenCL C at 2-bit unpacked to int8, launched from a
`gpudrv`-style shim, with the rest of the model still CPU. **Gate:** (a) bit-exact or documented-tolerance
match against `kindi/cpu.py` on one matrix, (b) achieved GB/s from a device-timed loop against 224, (c)
end-to-end tok/s on the 2B pack with the same 40-token prompt the CPU numbers use. **Kill:** if achieved
bandwidth is under ~50 GB/s the card is issuing the unpack badly and there is no point porting further —
that outcome is expected if the 2-bit unpack is done in scalar ALU rather than with `dp4a`.

**A4. Register the hazard before building.** Upstream's kernels use warp-level primitives
(`__shfl_down_sync`, 32-wide warps). Xe2 executes at SIMD8/SIMD16/SIMD32 depending on kernel compile
options, so any kernel doing a warp reduction needs restating, not translating. Cost that in, and do not
discover it inside the GEMV rewrite.

## 5. Intel Core Ultra iGPU — measured verdict: **no**

Two different machines get called "i9 Ultra", so both are stated:

| part | iGPU | verdict |
|---|---|---|
| Core Ultra 9 285K (Arrow Lake-S) | Xe-LPG, **4 Xe cores / 64 EU / 512 shaders, no XMX**, DP4a only, 2.0 GHz, 8 INT8 TOPS, NPU3 13 TOPS | **not a decode accelerator** |
| 9th-gen i9 desktop in `AGENTS.md` | UHD 630-class, 24 EU, no matrix path | **not usable for this at all** |

The 285K's problem is structural, not a tuning matter: it has **no matrix engines** and it reads from
**the same DDR5 the CPU is already streaming at 26 GB/s**. There is no dedicated memory to add. Moving
weights to the iGPU does not add bandwidth; it moves the same bytes behind a different unit with a
narrower issue path. Published peak is 8 INT8 TOPS against the CPU path's already-achieved 18–19 GB/s of
GEMV, and decode needs bytes, not TOPS.

**A5. Only worth one experiment, and it is not decode:** offload *prefill* (the prompt pass, which is
compute-bound and embarrassingly parallel) to the iGPU while the CPU keeps the weights resident for
decode. Gate: prefill ms for a 1,000-token prompt against the CPU-only prefill on the same host; **kill
if the transfer of activations costs more than the prefill saves**, which it will for short prompts. If
the user's machine is the 9th-gen desktop, close this row without running it and say so — there is no
iGPU compute path there.

## 6. "Tons more tokens" for coding answers — the two real levers

Neither of these is a hardware purchase, and the first is measured today.

### 6a. A missing stop token silently eats the answer (measured 2026-11-13)

`tools/prepost/helpers.py` now derives stop ids from each pack's own `vocab.json` instead of a hardcoded
list. On `bonsai-2b-v2` (vocab 248,320) the ids are `<|endoftext|>`=**248044**, `<|im_start|>`=248045,
`<|im_end|>`=**248046**. A harness that does not stop on 248046 runs every item to `max_tokens`, and
those tokens are *lost from the answer*, not just slow:

| item | before the stop fix | after |
|---|---|---|
| `arith-0188` | passed **53394**, but hit `max_tokens` at 1024 | passed 4009, **934 tok, stop=eos** |
| `arith-0068` | — | passes, **1024 tok, stop=max_tokens, `` never closed, no answer block** |
| `arith-0023` | — | passes 758, **198 tok, stop=eos, think closed, answer started** |

`arith-0068` is the useful failure: it scores right while never leaving the think block. The harness now
records `stop_reason` / `hit_eos` / `think_closed` / `answer_started` / `think_close_token_index`, so
"passed" and "answered" are separable. All five probed items (`0188`, `0226`, `0040`, `0068`, `0023`)
pass; only the last two are re-probed under the final harness.

**The practical rule for coding answers: budget context for `prompt + n` and never treat `max_tokens` as
the end of an answer.** `ctx` must cover both (we hit `OverflowError: position 251 is past the context
(251)`), and a run that stops on `max_tokens` with `think_closed=False` is an unanswered prompt wearing a
score.

### 6b. Speculative decode — port upstream's `dspine` rather than writing a new one

Upstream ships a block drafter: `kindi/dspine.py` + `dspine.cu`, documented in `docs/DSPINE.md` with
**8-token verify, 3.10 tok/pass, 115.5 tok/s on an RTX 3080**. This fork has `kindi/spec.py` /
`spec.cu` / `speccheck.py` but **no `dspine`**. Speculative decode is acceptance-rate-gated and
output-identical when the verify is exact, which is why it is allowed where a re-quantisation is not.

**A6. Port `dspine` and gate it on acceptance.** Cost: the largest item here (it is a second model plus
a verify kernel). **Gate:** (a) output token-identical to greedy decode on the same prompt, (b) measured
acceptance rate and tok/pass on *our* 2B pack and *our* traffic, (c) end-to-end tok/s. **Kill:** if
acceptance on our traffic is low enough that tok/s does not move, it stays an unused import — the
existing P7 row already says n-gram drafting is flag-off by default, and this is the same discipline.

## 7. Order, cost, kill

| # | item | cost | gate | kill |
|---|---|---|---|---|
| **A1** | K6000: CUDA 10.2 + CuPy 9.6 + `sm_35` | one toolchain install, ~1 session | token-identity vs CPU, then tok/s, then paired NLL | not identical → numerical bug, no result |
| **A2** | K6000: 2B pack at 11× bandwidth | follows A1 | tok/s on 40 tokens, same prompt as CPU numbers | no gain → the GEMV is issue-bound there too |
| **A3** | B50: one ternary GEMV in OpenCL C behind a `gpudrv` shim | days; one kernel, not the stack | matrix match, achieved GB/s vs 224, e2e tok/s | under ~50 GB/s achieved → stop |
| **A4** | B50: warp-reduction restatement for Xe SIMD widths | folded into A3 | compiles and matches | — |
| **A5** | iGPU prefill offload | one experiment | prefill ms vs CPU prefill | transfer costs more than it saves |
| **A6** | `dspine` speculative decode port | largest single item | token-identical + acceptance + tok/s | acceptance too low → stays off |

Order: **A1/A2 first** (cheapest, upstream already validated the hardware, and it is the biggest
bandwidth jump on a card that is already in the box), then **A6** (helps on every device including CPU),
then **A3/A4** (real but expensive), and **A5** last or never.

## 8. What was not run

- No accelerator was present for this work: **A1–A6 are plans, not results.** No tok/s figure for the
  K6000, the B50, or any iGPU exists in this repo.
- No OpenCL / Level Zero / SYCL / oneAPI toolchain is installed on this machine, and no B50 or K6000 is
  enumerated here. Nothing in section 4 or 5 is observed execution.
- The tok/s ceilings in sections 3 and 4 are arithmetic from datasheet bandwidth against the
  measured 0.506 GB/token — **not measurements**. They assume saturation the host itself does not reach.
- `tools/funcscreen` (the P2 screen) was **not** run for any row here; per branch rules, a speed number
  without the functional screen is a speed number only, and no row in this document makes a lossless or
  quality claim.
- The gate that *is* evidence, run today: `tools.autoresearch_eval --baseline bonsai-2b-v1 --candidate
  bonsai-2b-v2 --corpus …/scale-gate/pycode --tokens 64` → **−0.00046 nats [−0.00156, +0.00027] over 64
  tokens**, verdict `open`, `not_run: funcscreen, prepost`. The restored CLI works end to end; the two
  packs are indistinguishable on that sample and that is not a pass.
