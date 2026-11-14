# Accelerators on this branch: K6000, Arc Pro B50, Core Ultra iGPU

**Status:** the CPU path, the iGPU's bandwidth and the gate cost are **measured on `nyx`** (§0, 2026-11-13). No
accelerator has produced a token yet on this branch, so no row is a claim of speedup; the datasheet rows below
are labelled as such.

## 0. Measured on `nyx` (2026-11-13) — the box this plan is for

Run on the hardware, not read from a datasheet: **Intel Core Ultra 9 285H** (6 P @5.4 GHz, 8 E @4.5, 2 LP-E @2.5;
`lscpu` reports 16 CPUs, one thread each), 58 GB DDR5, Linux Mint 22.3, kernel `7.1.5-finalboss-U1`,
Docker 29.1.3, Intel Arc iGPU on `xe` (`8086:7D51`), NPU at `/dev/accel/accel0`, Quadro K6000 on `nouveau`.

### 0a. Bandwidth — the only currency that matters here

512 MB working set on every row (past the 24 MB L3), best of 4:

| probe | read | copy | how |
|---|---|---|---|
| nyx CPU, 6 P-cores, contiguous block per thread | **80.02 GB/s** | 70.30 GB/s | `gcc -O3 -march=native -fopenmp`, `omp` block partition |
| nyx CPU, 1 thread | 25.28 GB/s | 47.56 GB/s | same |
| nyx **iGPU**, SYCL over Level Zero | **79.12 GB/s** | 64.05 GB/s | `icpx -fsycl -O3`, `gpu_selector_v`, `malloc_device` 512 MB |
| local 9th-gen, DDR4-2667 | not measured in C | **17.26 GB/s** | numpy `b[:]=a`, best of 5 |

The iGPU row is the answer to A5 in one line: **79.12 vs 80.02 GB/s — the iGPU adds no bandwidth**, because it
reads the same DDR5. A strided per-thread access pattern reports 17.67 GB/s on the CPU and 79 GB/s on the GPU
for the same code shape; that is a TLB artifact of the CPU probe, not a hardware difference, and it is why the
numbers above use a contiguous block per thread.

### 0b. Decode throughput, and the thread default that was costing 10.9x

Same pack (`bonsai-2b-v2`), same prompt, 32 tokens x3 per run, 4 runs, ctx 512:

| configuration | tok/s (4 runs) | note |
|---|---|---|
| default `nproc` = 16, unpinned | **5.83** (5.28, 6.89, 5.34, 6.26) | what shipped |
| 8 threads | 47.49 (47.50, 47.51, 47.43, 47.37) | 6 P + 2 E: every barrier waits for the E cores |
| 5 threads | 51.91 | |
| **6 threads = P-core count, `OMP_PROC_BIND=close`, pinned** | **63.57** (62.98, 63.71, 63.43, 63.90) | now the default, see 0d |
| inside Docker (`--device /dev/dri`) | **64.33** | same image, host numpy mounted |
| local 9th-gen, best of its own sweep (8 threads) | 22.07 | its default (16) was 18.96 |

**10.9x** from the thread default alone, and **2.88x** over the local box at each machine's own optimum. The
default is not a tuning preference: the forward pass is one parallel region with ~425 barriers per token, so one
LP-E core on a row band sets the pace for the whole token.

### 0c. What 63.6 tok/s means for the accelerator argument

0.506 GB/token x 63.6 = **~32 GB/s**, against a measured **80 GB/s** read ceiling. The engine is therefore
**not bandwidth-bound on this box** — it is instruction-bound, exactly as `docs/CPU-PERF-2026.md` found at 12–13
GB/s of a 25 GB/s stream on the DDR4 host. More bandwidth (K6000 288, B50 224) buys nothing until the kernel
issues fewer instructions per weight. That is the P5 / multi-token argument, and it is the opposite of what the
TOPS figures suggest.

### 0d. The fix that came out of this, and the gate cost it buys

`kindi/cpu.py` now derives the thread count from CPU topology (`topo_threads()`): on a hybrid part it takes the
**fastest tier's core count**, sets `OMP_PROC_BIND=close` / `OMP_PLACES=cores`, and pins the process to those
cores — before `libgomp` loads, because it reads `OMP_*` at load, not at the first parallel region. Homogeneous
parts return `None` and keep OpenMP's own default (verified: the local box still reports 16 threads, unchanged).
An explicit `OMP_NUM_THREADS` or `threads=` still wins.

Same gate command both machines (`tools.autoresearch_eval`, v1 vs v2, `pycode`, 64 tokens):

| host | wall | paired delta |
|---|---|---|
| local | 82.80 s | −0.00046 [−0.00156, +0.00027] |
| **nyx** | **22.37 s** | −0.00019 [−0.00145, +0.00060] |

3.70x faster, and the two deltas differ in the fourth decimal: the builds are not bit-identical across machines
(different gcc, and `-march=native` resolves to **`sierraforest` with `mtune=generic`** on this gcc, i.e. the
E-core server model, because gcc 13 does not know Arrow Lake). Both intervals cover zero and the verdict is
`open` on both, so no conclusion moves — but **a gate result belongs to the build and host that produced it.**
Never mix arms across hosts, and quote the host with the number.

### 0e. Docker on nyx: what works, and what cannot work

- **Containers have no egress here**: `docker pull python:3.12-slim`, `apt-get update` against
  archive.ubuntu.com / security.ubuntu.com, all fail with **"no route to host"**. A build step that pip-installs
  is impossible; images and packages must be pre-seeded. Do not plan a container from `python:3.x`.
- Working recipe: the on-box **`rsi/llamacpp-sycl`** image (python3.12 + gcc + oneAPI + `intel.icd`), repo and
  packs bind-mounted read-only, and the host's numpy mounted (`-v ~/.local/lib/python3.12/site-packages:/pylib
  -e PYTHONPATH=/pylib`) because the image ships no numpy. `kindi` builds `libkcpu.so` inside it with its own gcc.
- iGPU access needs the **numeric** render gid: `--device /dev/dri --group-add 992 --group-add 44`.
  `--group-add render` fails ("no matching entries in group file") because docker resolves the name from a group
  file that does not expose it.
- Inside the container the hybrid default fires and the rate is unchanged: `kindi-cpu ready: … 6 threads … hybrid:
  6 fast cores of 16, pinned` → **64.33 tok/s**.

### 0f. K6000 on nyx: blocked, and the blocker is one kernel version

`nvidia-driver-470 470.256.02-0ubuntu0.24.04.6` is **installed** (exactly what section 3 requires) and
`/etc/modprobe.d/nvidia-compute-only.conf` already blacklists nouveau — but `dkms status` reads
`nvidia/470.256.02, 7.0.14-43-finalboss, x86_64: installed` while the running kernel is **`7.1.5-finalboss-U1`**.
There is no `nvidia.ko` for the kernel that is up (`find /lib/modules/$(uname -r) -name 'nvidia*.ko*'` → empty), so
nouveau holds the card and `nvidia-smi` cannot talk to it. Unblocking is one of two commands, both needing sudo
or a reboot: boot `7.0.14-43-finalboss`, or `sudo dkms install nvidia/470.256.02 -k 7.1.5-finalboss-U1`. Until then
A1/A2 are **not run** — and "nouveau is bound" must not be recorded as "the K6000 cannot work".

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

### 2a. The two pasted plans, item by item (checked 2026-11-13)

Both pasted texts describe the fork partly as it already is. This is what exists, so the same work is not
started twice:

| pasted item | status | where / why |
|---|---|---|
| n-gram / prompt-lookup speculative drafting | **built, was broken, now exact** | `kindi/cpu.py` `Ngram` + `generate_spec`, `kindi bench-spec`. Diverged on rotated packs until 2026-11-13 (§6b) |
| two-token verify in one pass over one weight stream | **built** | `kc_step2` in `kindi/kcpu.c`, `rows8_b2` — 1.602x a step locally, **3.131x on `nyx`** (§6b) |
| `dspine` / `DSpark` neural drafters | **absent in this fork** (GPU-side upstream only) | `spec.py`/`spec.cu` exist; no `dspine`. Killed on `nyx` before porting (§6b) |
| static corpus n-gram spine built at `kindi convert` | **absent** | the shipped drafter is a *dynamic* suffix index over the live context; no static spine, no suffix automaton |
| static, frequency-aware hot-weight reordering (METIS/spectral) at convert | **absent** | expert row permutation exists in `tools/expert_merge/` for pruning, not for cache locality |
| ternary micro-tile DAG / dictionary dedup | **absent** | LUT side exists: `tools/bitnet_gemm/tmac.cpp`, bit-exact, **no measured win** over the pair-coded GEMV |
| output-head compression | **partly built** | `kindi fast-head` k-means centroids (1,024) already skip most of the 248,320-row head; **HNSW or 2-tier hot/cold graph is not built** |
| P-core vs E-core pinning | **built, measured** | `topo_threads()` in `kindi/cpu.py` — 5.83 → **63.57 tok/s** on `nyx` (10.9x), §0b |
| AVX-VNNI / AMX kernels | **scoped, not written** | `docs/CPU-PERF-2026.md` §"AVX-VNNI dispatch". `nyx` is the first host here that reports `avx_vnni`, so it is now testable |
| Intel iGPU backend (dpctl/SYCL or OpenCL C, new memory layer, ported kernels) | **absent, and not justified** | measured 79.12 GB/s iGPU vs 80.02 GB/s CPU on the same DDR5 (§0a, §5) |
| Intel container + device detection | **recipe, not a port** | §0e: the CPU engine runs in `rsi/llamacpp-sycl` with `--device /dev/dri`; no `docker/Dockerfile.intel`, and `kindi info` does not detect Intel graphics |
| distilling the target into a draft model | **not done, and not needed for n-gram** | n-gram drafting is parameter-free; 0.715 acceptance here needed no training. It *is* required for `dspine`/EAGLE-style drafters |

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
**the same DDR5 the CPU streams**. That is no longer an inference from a datasheet — §0a measured both on the
same 512 MB working set: **CPU (6 P-cores) 80.02 GB/s read, iGPU (SYCL/Level Zero) 79.12 GB/s**, and the CPUs
own 1-thread figure is 25.28, so the iGPU is just the full memory system seen through another unit. There is no
dedicated memory to add. Published peak is 8 INT8 TOPS against a CPU path already at 18–19 GB/s of GEMV, and
decode needs bytes, not TOPS. **A5 is answered: no, and not on tuning grounds.**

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

### 6b. Speculative decode — the CPU path was broken, is now exact, and still **loses** on `nyx`

Upstream ships a block drafter: `kindi/dspine.py` + `dspine.cu`, documented in `docs/DSPINE.md` with
**8-token verify, 3.10 tok/pass, 115.5 tok/s on an RTX 3080**. This fork has `kindi/spec.py` /
`spec.cu` / `speccheck.py` but **no `dspine`**. Speculative decode is acceptance-rate-gated and
output-identical when the verify is exact, which is why it is allowed where a re-quantisation is not.

**The zero-parameter path exists and was wrong.** `kindi.cpu.generate_spec` already drafts from an n-gram
(prompt-lookup) index and verifies two tokens per pass through `kc_step2`; `kindi bench-spec` is its
end-to-end harness. On a rotated pack it **diverged from plain greedy on 4/4 prompts** (at tokens 1, 2, 3,
10), which breaks the one invariant the path must hold. Cause: `cpu.py` builds the second token's `Model`
(`m2`) by copying `L, emb, head, out_norm, sD, sV, sA, sF, cos_t, sin_t` and **not** `fold_on`, so on a
pack written with the Hadamard rotation (`fold_on = 1`) the pair ran its second token through the whole
stack **unfolded** — `fold()` becomes the identity, the weights stay folded, and token 1 is garbage, along
with the recurrent state it leaves behind. Probe on `bonsai-2b-v2` (24 layers, 18 GDN, 6 attention),
24-token prefill, both kernel tiers identically wrong:

| | token 0 | token 1 | state after the pair |
|---|---|---|---|
| before (`m2.fold_on = 0`) | equal | **DIFF** | **DIFF** |
| after copying `fold_on` | equal | equal | equal |

It went unnoticed because the only other pack on the box (`bonsai-1.7b`, 28 dense attention layers) is
**unfolded**, so both Models agreed at 0 and its pair was exact — the bug needed a pack with `hadamard_block`
set, i.e. everything `kindi convert` writes today. `kindi spec-check`'s *"stop one token later"* case is
the first one that reads the second token, and it was not in the repo gate. It is now (`suite:speccheck`,
52.7 s, folded fixture by default), and it passes on the fixture **and** on the real pack.

**Exact is not fast.** With the divergence fixed, `bench-spec` on `pycode.txt` at 64 new tokens × 4
prompts of 48 tokens reads **identical to greedy 4/4** on both hosts — and opposite outcomes:

| host | threads | plain | spec | | acceptance | pass cost |
|---|---:|---:|---:|---:|---:|---:|
| local (i9-9980HK) | 16 | 17.34 tok/s | 20.69 tok/s | **1.193x** | 0.715 (88/123) | 1.602x a step |
| `nyx` (Ultra 9 285H) | 6 P, pinned | 63.34 tok/s | 40.72 tok/s | **0.643x** | 0.715 (88/123) | **3.131x a step** |

The pass cost is the whole story, and it is measured directly (`~/kk/pass_cost.py`, same process, 32-token
prefill, 24 steps / 12 passes):

| host | one `kc_step` | one `kc_step2` | per token in the pair | the pair's extra |
|---|---:|---:|---:|---:|
| local | 53.11 ms | 85.08 ms | 42.54 ms | 31.97 ms |
| `nyx` | **13.34 ms** | 41.75 ms | 20.88 ms | **28.41 ms** |

The step got **4x faster** on `nyx`; the pair's extra time barely moved (32.0 → 28.4 ms). That extra is the
part batching does not touch — the RMS folds, the GDN recurrence, the attention bodies, the embedding and
all the per-token state — and it is roughly host-independent, so the faster the plain step, the worse the
pair looks relative to it. With acceptance `a` the gain is `(1+a)/c` where `c` is the pass cost in steps:

- local: `c = 1.602` → break-even `a = 0.602`, ceiling `1.25x` — the 1.193x at 0.715 is at the ceiling.
- `nyx`: `c = 3.131` → **ceiling `2/3.131 = 0.64x`**, i.e. it cannot win even at **perfect** acceptance, and
  break-even would need `c < 1.715`, which no drafter can deliver.

**Consequences for the plan, and for the "combine it with TMAC" idea:**

- **A6 (`dspine`) is dead on `nyx` for the same reason.** It does not need distillation to be judged: a wider
  verify batch only pays if the per-token cost inside the batch falls, and here the pair's extra is ~28 ms
  **per extra token**, so at N=8 the pass costs ≈8.4 steps while break-even at a generous 0.5 acceptance is
  4.5. The drafter is not the problem; the non-batched half of the step is.
- **TMAC makes speculation *worse*, not better.** A LUT/ternary GEMV shortens exactly the part that batches.
  Speeding the plain step is what shrinks the ratio: `nyx` is already 4x the local step and already below 1.
- **A neural drafter still would need distillation** (`dspine`/EAGLE-style drafters are trained against the
target's hidden states); n-gram drafting is parameter-free by construction, which is why 0.715 acceptance
  above needed no training at all. That work is not worth starting while the pass loses on the target host.
- **What survives:** a cheaper *single* step (bytes per token, kernel work per token), not more tokens per
  step. On `nyx` the spec path is flag-off by default and should stay that way.

**A6. Port `dspine` and gate it on acceptance.** Cost: the largest item here (it is a second model plus
a verify kernel). **Gate:** (a) output token-identical to greedy decode on the same prompt, (b) measured
acceptance rate and tok/pass on *our* 2B pack and *our* traffic, (c) end-to-end tok/s. **Kill:** if
acceptance on our traffic is low enough that tok/s does not move, it stays an unused import — the
existing P7 row already says n-gram drafting is flag-off by default, and this is the same discipline.
**Status 2026-11-13: killed on `nyx` by (c) before the port is written** — the parameter-free drafter
scores 0.715 acceptance there and the arm is still 0.643x, so acceptance is not the binding constraint.

## 7. Order, cost, kill

| # | item | cost | gate | kill |
|---|---|---|---|---|
| **A1** | K6000: CUDA 10.2 + CuPy 9.6 + `sm_35` | one toolchain install, ~1 session | token-identity vs CPU, then tok/s, then paired NLL | not identical → numerical bug, no result |
| **A2** | K6000: 2B pack at 11× bandwidth | follows A1 | tok/s on 40 tokens, same prompt as CPU numbers | no gain → the GEMV is issue-bound there too |
| **A3** | B50: one ternary GEMV in OpenCL C behind a `gpudrv` shim | days; one kernel, not the stack | matrix match, achieved GB/s vs 224, e2e tok/s | under ~50 GB/s achieved → stop |
| **A4** | B50: warp-reduction restatement for Xe SIMD widths | folded into A3 | compiles and matches | — |
| **A5** | iGPU prefill offload | one experiment | prefill ms vs CPU prefill | transfer costs more than it saves |
| **A6** | `dspine` speculative decode port | largest single item | token-identical + acceptance + tok/s | acceptance too low → stays off. **Killed on `nyx` 2026-11-13 by the tok/s gate, before the port:** the shipped n-gram drafter is exact and reaches 0.715 acceptance and the arm is still **0.643x**, because the two-token pass costs 3.131x a step (ceiling 0.64x at *perfect* acceptance) |

Order: **A1/A2 first** (cheapest, upstream already validated the hardware, and it is the biggest
bandwidth jump on a card that is already in the box), then **A6** (helps on every device including CPU),
then **A3/A4** (real but expensive), and **A5** last or never.

## 8. What was not run

- **No accelerator has produced a token.** §0 measures the *CPU* path and the *iGPU's memory bandwidth*
  on `nyx`; nothing runs on the B50 (absent from this network) or the K6000 (blocked, §0f). A3/A4 remain
  plans. The iGPU has a measured bandwidth and no measured inference rate on this engine.
- No B50 is enumerated anywhere here, and no OpenCL C kernel for it has been written. The iGPU probe used
  SYCL over Level Zero (`icpx -fsycl`), which is a different path from the OpenCL C 3.0 port A3 proposes.
- The tok/s ceilings in sections 3 and 4 are arithmetic from datasheet bandwidth against the measured
  0.506 GB/token — **not measurements**. They assume saturation the host itself does not reach, and §0c
  shows why saturation is not where this engine's time goes.
- The local box's read bandwidth was measured with numpy only (copy 17.26 GB/s); the C/SYCL probes in §0a
  were run on `nyx` only, so the two machines' *read* ceilings are not directly comparable yet.
- No prune job was timed end to end on `nyx`: only the two module selftests (`tools.nll` 0.68 s vs 9.58 s
  local, `tools.expert_merge.prune` 0.52 s vs 8.73 s local), which are dominated by interpreter startup and
  are not a throughput measurement. The real prune speedup is **unmeasured**.
- **The pass cost at N=4 and N=8 was not measured.** §6b's verdict on a wider verify batch (`dspine`) is
  arithmetic from the measured N=2 pass cost, assuming the non-batched work grows linearly with tokens in the
  batch. That assumption is what the split in the table shows (32.0 → 28.4 ms for the second token on two
  hosts), not a measured N=8 pass.
- **`bench-spec` was run once per host, on one corpus** (`pycode.txt`, 64 new tokens, 4 prompts of 48) and the
  pass-cost probe once per host (24 steps / 12 passes). No medians, no second corpus, no 256-token prompt arm.
  The 1.193x vs 0.643x gap is far larger than the run-to-run spread, but the two numbers themselves are single
  runs.
- The `-march=native` / `-mtune` question is measured only in one direction: `-march=alderlake` and
  `-march=x86-64-v3 -mtune=alderlake` both came out **slower** than `-march=native` (sierraforest) at the
  same thread count, in one 32-token run each. Not enough repetitions to call a verdict; the native build
  stayed.
- The B50 and the K6000 both need a **paired** gate (same tokens, both arms) before any speed claim is
  made; §0d is the only paired-walk evidence in this document and it is CPU vs CPU.
- `tools/funcscreen` (the P2 screen) was **not** run for any row here; per branch rules, a speed number
  without the functional screen is a speed number only, and no row in this document makes a lossless or
  quality claim.
- The gate that *is* evidence, run today: `tools.autoresearch_eval --baseline bonsai-2b-v1 --candidate
  bonsai-2b-v2 --corpus …/scale-gate/pycode --tokens 64` → **−0.00046 nats [−0.00156, +0.00027] over 64
  tokens**, verdict `open`, `not_run: funcscreen, prepost`. The restored CLI works end to end; the two
  packs are indistinguishable on that sample and that is not a pass.
