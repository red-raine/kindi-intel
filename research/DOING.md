# Doing (updated 2026-12-18)

Short-lived log of what is in flight right now. When an item is finished, move it to `research/TODO.md`
(done) or to the status board in `research/masterplan.md` and delete it here.

## Now

1. **Re-fork on the new release.** Upstream `ahtx/kindi` is at **1.1.4** (2026-12-17). Our fork's `main`
   (branch base 0.3.0) is stale by 421 files / ~229k lines. `origin/main` already equals `upstream/main`.
   New branch `intel-1.1.4` is cut from `upstream/main` for the port.
2. **CPU upgrades for the 9th-gen i9 → 1.1.4.** 1.1.4's `kcpu.c` has six ISA tiers and run-time CPUID
   dispatch (avx2-fma, avx512, avx, sse4.1, neon, scalar), `gemm_q2_sdot` / q5 paths and Windows
   clang/libomp builds. It does **not** have this fork's two-token verify pass (`rows8_b2`, `kc_step2`,
   `kc_state_load`, `KINDI_CPU_SPEC`, `generate_spec`) or the `kc_vlut_gemv` measurement surface.
   Those are the port list.
3. **Intel audit vs 1.1.4.** Compare `kindi/arc/` + `kindi/intel.py` + `tools/install_arc.sh` (upstream)
   with `kindi/intel.py`, `kindi/ov_build.py`, `kindi/cputune.py`, `kindi/diskp2p.py`
   (branch `intel-npu-gpu-acceleration-7749e`). Result in `research/INTEL-AUDIT.md`.
4. **Docs restructure.** Research and experiments now live under `research/` (see `AGENTS.md` map).

## Next (needs a machine or a root prompt)

- `nyx`: replace dockerd with kiri, join k3s, run kindi 1.1.4 on the Quadro K6000 (driver 470.256.02,
  Kepler, sm_35 — upstream 1.1.4 already lists K6000 / dual K6000 results, so use their path first).
- `tye` / `lyre`: k3s is installed and active but the kubeconfig is root-only; cluster join + DNS TBD.
- `crystal eyes`: install path via kiri TBD (host not in `~/.ssh/config`).
