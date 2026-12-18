# Intel audit: our fork vs upstream Kindi 1.1.4 (2026-12-18)

Scope: Intel CPU / iGPU / Arc dGPU / NPU support on `ahtx/kindi` **1.1.4** (`upstream/main`, commit `c5bc22d`)
compared with this fork (0.3.0 base) and its sibling branch `intel-npu-gpu-acceleration-7749e`.
Read the table as a map of where to look, not as a benchmark — nothing here was re-run on new hardware.

## 1. What upstream 1.1.4 already has

| Area | Files | Notes |
|---|---|---|
| CPU engine | `kindi/cpu.py`, `kindi/kcpu.c` (2,768 lines), `kindi/avx2_compat.h` | Six **ISA tiers** (avx2-fma-f16c, avx2-f16c-no-fma, avx2-fma, avx2, avx-only, sse2), built with explicit `-m` flags per tier and cached keyed by tier. Run-time CPUID picks the GEMV kernel (`avx2`+FMA / `sse41` / `scalar`; `KINDI_CPU_KERNEL` forces one). Windows build with clang + libomp (no shell). Affinity and physical-core count (`_affinity`, `_physical_cores`). |
| CPU GEMV variants | `kindi/kcpu.c` | `rows8_avx2`, `rows8_avx512`, `rows8_avx`, `rows8_sse41`, `rows8_neon`, `rows8_scalar`; int8-activation `q2`/`q5` paths (`rows8_q2_sdot`, `gemm_q2_sdot`, `gemm_q5_sdot`). |
| Intel Arc (dGPU) | `kindi/arc/*.cl` (OpenCL kernels incl. `ikattn_xmx.cl`, `gdn.cl`, `attn.cl`, `ikconv.cl`, `ikhead.cl`, `ink_nv*`), `kindi/arc/backend.py`, `bonsai*.py`, `gemmsweep.py`, `fitctx.py`, `fakedev.py`, `arcverify.py`; `tools/install_arc.sh`; `install.sh --gpu arc` | Native engine, **B-series (Xe2, device id `0xe2xx`) only**. `kindi arc pack`, `kindi serve` via `kindi_arc` backend; MTP draft on greedy (`KINDI_ARC_MTP`). Models: a3b, ornith, inkling, qwen38-27b, qwen4. |
| Intel iGPU | `kindi/intel.py` | Discovery + eligibility probe only (Linux `/dev/dri`+sysfs, Windows CIM + display-class registry + read-only Level Zero enumeration). Floor: 11th-gen UHD / Iris Xe / built-in Arc. **Pre-11th-gen (UHD 630, Gen9) is explicitly out.** `KINDI_DEVICE=intel` refuses clearly; no iGPU engine. |
| NPU | `kindi/npu.py`, `kindi/kcpu_npu.c` | **Rockchip RK3588** (AArch64) NPU for prompt reading. Not Intel NPU. Nothing for Lunar Lake / Arrow Lake NPU. |
| Kepler / K6000 | `install.sh` (cc 3.5 for GK110: K6000, K5200, K40, K20, GTX 780/ Titan), README 1.1.4 | Upstream documents Inkling on **dual Quadro K6000**: 191.2 read / 20.32 write tok/s. So Kepler is supported in 1.1.4 out of the box; no driver reverse-engineering needed for a first run. |
| Docs | `docs/CARDS.md`, `docs/SPEED-1.1.md`, `docs/MACHINES.md`, `docs/VULKAN.md`, `docs/WINDOWS.md` | |

## 2. What our fork has that 1.1.4 does not

| Feature | Where (ours) | In 1.1.4? | Action |
|---|---|---|---|
| Two-token verify pass (`rows8_b2`, `kc_step2`, `kc_state_load`, `KINDI_CPU_SPEC`, `generate_spec`, `kindi spec-check`) | `kindi/kcpu.c`, `kindi/cpu.py`, `kindi/server.py` | **Ported 2026-12-18** | Ported through `rows8_impl`; `tools.selftest` (12 ok) and `kindi spec-check --tokens 8` pass on the synthetic fixture. The 1.351x / +1.18x numbers are from the 0.3.0 measurements; real 2B pack verification is still open. |
| Vector-LUT measurement surface (`kc_vlut_gemv`, `kc_b2_gemv`, `tools/vlut/`) | `kindi/kcpu.c`, `tools/vlut/` | No | Port (measurement only; int8 activations are not exact). |
| MoE expert paging (`moe_fetch`, `kc_stage` follow-up, `--paircodes`) | `kindi/kcpu.c`, `kindi/moe.py` | Partly (1.1.4 has `kindi/moe_cpu.c`, `moe_cpu.py`, `moeaccel.c`) | Compare `moe_cpu.c` before porting — upstream may already cover it. |
| `cputune.py` — physical cores, P/E-core affinity, `OMP_*`/`KMP_AFFINITY` env, THP off, governor check | branch `intel-npu-gpu-acceleration-7749e` | Partly (`_affinity`, `_physical_cores` in `cpu.py`) | Merge the rest (THP off, governor check, P-core policy). |
| `intel.py` hardware qualification + shared-memory budget + OpenVINO probe | branch `intel-npu-gpu-acceleration-7749e` | Replaced by upstream's `intel.py` | **Do not port**; upstream's is more conservative and tested. |
| `ov_build.py` OpenVINO GenAI arm, `diskp2p.py` disk streaming / P2P | branch `intel-npu-gpu-acceleration-7749e` | No | Keep as a measured comparison arm (sol: OpenVINO 2026.4.1 CPU/GPU.0/GPU.1/NPU). Do **not** make it the default path: native Arc engine is faster on Xe2. |
| Lossless import gates + pruning (`tools/expert_merge`, `tools/nll.py`, `tools/funcscreen`, `tools/prepost`, `tools/autoresearch_eval.py`, `data/prepost/prepost_1k.jsonl`) | `research/`, `tools/` | No | Keep on this research branch; port only the CPU kernel pieces to 1.1.4. |

## 3. Where the two forks disagree, and who is right

- **NPU for ternary decode**: both agree it is not a decode path — ours by measurement (OpenVINO NPU static shapes,
  INT4 only, ~34 ms/token dispatch on a 0.6B), upstream by never building one for Intel. Fine.
- **UHD 630 / Gen9**: upstream excludes it (below oneAPI floor). Ours called it useless for LLMs too. The 9th-gen i9
  box is a **CPU-only** target, consistent with both.
- **iGPU**: ours has no native iGPU kernel; upstream has none either (only Arc dGPU). Same gap, nothing to steal.
- **Arc B50**: upstream's Arc engine is keyed to `0xe2xx` B-series ids; B50 (`0xe211`/`0xe223` variants) is in that
  range. Verify the exact device id on `sol` before claiming support (`install.sh` prints "not yet tested" for ids
  other than `0xe223`).

## 4. Concrete steal list, in order

1. **Done on `intel-1.1.4` (2026-12-18):** ported `rows8_b2` + `kc_step2` + `kc_state_load` + server
   spec loop into 1.1.4's `kcpu.c`/`cpu.py`/`server.py`, registered through `rows8_impl` with the scalar
   reference kept and checked by `tools/selftest` + `kindi spec-check` on the synthetic fixture.
2. Port `cputune.py` remainder into `kindi/cpu.py` (physical cores already there; add THP off and governor advice).
3. On `sol`, run upstream's `tools/install_arc.sh` path with the B50 id check; keep `ov_build.py` as the comparison arm.
4. On `nyx`, install 1.1.4 as-is (Kepler K6000 is supported); then check whether the 470.256.02 driver exposes
   the compute features 1.1.4 needs. No driver RE before that measurement.
5. Delete from our branch anything 1.1.4 supersedes (`intel.py`, parts of `diskp2p.py` if unused).

## 5. Not verified

- Did not run 1.1.4 on any Intel GPU, K6000 or NPU here.
- Did not read every `kindi/arc/*.cl` kernel; the Arc notes come from file names and module docstrings.
- Did not diff 1.1.4's `kindi/moe_cpu.c` against our `kindi/kcpu.c` MoE path.
