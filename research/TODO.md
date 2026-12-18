# TODO (updated 2026-12-18)

What is open, in order. The evidence behind each item is in `research/masterplan.md` (§1 measured,
§3 plan/status, §6 board) and `research/PLAN-CONTINUATION-2026-11-12.md`. An item is only closed by a
paired walk with an interval (or a measured byte/token count), never by a sign or a mean.

## A. Re-fork and port to upstream 1.1.4

- [ ] **Branch `intel-1.1.4` from `upstream/main` (Kindi 1.1.4)** and keep `main` = upstream. The fork
      repo `red-raine/kindi-intel` is already public and its `main` already equals `upstream/main`.
- [ ] **Port this fork's CPU upgrades** into 1.1.4's `kindi/kcpu.c` + `kindi/cpu.py`:
      - [ ] `rows8_b2` + `kc_step2` (two tokens per weight pass, bit-exact to two `kc_step` calls)
      - [ ] `kc_state_load` (rollback after speculative accept) and `Runner.spec_*` in `server.py`
      - [ ] `KINDI_CPU_SPEC=1`, `generate_spec`, `kindi spec-check`
      - [ ] `kc_vlut_gemv` measurement surface (not wired into decode)
      - [ ] MoE `moe_fetch` paging / `kc_stage` follow-up (see `research/CPU-PERF-2026.md`)
      - [ ] `cputune.py` (physical-core threads, P-core affinity, THP off, OMP env) from the
            `intel-npu-gpu-acceleration-7749e` branch
  - Gate: `python -m tools.selftest`, `kindi spec-check`, token-exactness on the 2B pack (8 threads).
- [ ] **Intel audit** — write `research/INTEL-AUDIT.md`: upstream 1.1.4 Arc engine (`kindi/arc/*.cl`,
      `intel.py`, `tools/install_arc.sh`, `--gpu arc`) and its `kindi/npu.py` (Rockchip NPU, not Intel)
      vs our branch (`intel.py`, `ov_build.py`, `diskp2p.py`, `cputune.py`). List what to steal each way.
- [ ] **CUDA patches**: diff upstream 1.1.4 `kindi/*.cu` / `install.sh` against our 0.3.0 base for
      Kepler/Pascal fixes we had (maxwell/pascal unlock, sm_35 paths) and keep what 1.1.4 lacks.
- [ ] **Kepler K6000 on nyx**: 1.1.4 already runs K6000 (documented on dual K6000). Check driver
      470.256.02 + CUDA toolkit present on nyx; run their install path before any patch work.
- [ ] **Wiki from graphify** for 1.1.4 and for this fork (`research/wiki/`).

## B. Engine (from masterplan; evidence in research/masterplan.md)

- [ ] **P5** 2.0 → 1.667 bpw packing (byte cut). Unblocked: the kernel is issue-bound, not
      bandwidth-bound, so measure `stream_probe` first and only build if it pays.
- [ ] **P6** pin hot tensors / merged expert reads. Measured on `C:` NVMe 1.65-3.33 GB/s; packs on `B:`
      HDD are 0.23 GB/s (64 ms/expert) — move packs to `C:` or RAM first.
- [ ] **P7** exact n-gram speculative decode on the CPU engine: already wired for two tokens
      (`KINDI_CPU_SPEC=1`, +1.18x at 0.86 acceptance, break-even ~0.4-0.5); flag default still off
      until acceptance is measured on our traffic.
- [ ] **P9** verifier-gated selection (`tools/astvalid` + `--select k`) — after P2 harness (exists:
      `tools/funcscreen`, 40 fixed items).
- [ ] **P1** saliency / non-uniform pruning: measured, keep uniform mass (rule stands).

## C. Training / conversion pipeline (plan: `research/PIPELINE-PLAN.md`; background: `research/PLAN-CONTINUATION-2026-11-12.md` §8)

- [ ] Freeze one faithful, gated dense ternary baseline (bonsai-2b): paired NLL + funcscreen re-run
      with fresh intervals, single status table.
- [ ] Consolidate layerwise/progressive pruning into one reuseable loop (per-layer budgets, guards,
      gate after each stage) on that baseline.
- [ ] Make `qwen3moe` faithful: ternary re-quantisation is +7.38 nats (dead end); needs refit/distill
      + calibration corpus + mixed-precision budget. Gate control first.
- [ ] Scale to Qwen3-Coder-30B-A3B Q2_K only after the small oracle is validated.
- [ ] LFM3 / Qwen3.8-Flash-Next spikes; `IMP-*, catalog-only` stay research until kernels exist.
- [ ] Pre/post outcome harness ("1,000 question" spec) — define prompts/seeds/scoring, store outputs.
- [ ] Tests: every pipeline stage gets a paired gate; `tools/prepost`, `tools/funcscreen`,
      `tools/astvalid` wired into `tools/selftest.py`.

## D. Infrastructure

- [ ] `nyx`: remove dockerd, run kiri (container runtime + `kiri k8s` / k3s), join the cluster.
- [ ] `tye` + `lyre`: k3s active on both; kubeconfig is root-only (`/etc/rancher/k3s/k3s.yaml`).
      Needs a root step to join `lyre` to `tye` and to publish kubeconfig to `zcoder`.
- [ ] DNS: check which DNS serves the k3s services; fix names once nodes join.
- [ ] Install new kindi on `crystal eyes` and `nyx` via kiri (read kiri docs:
      https://github.com/libracoder/kiri — `kiri ps/exec/compose`, `kiri k8s start`, `kiri setup`).
- [ ] `sol` (Arc Pro B50 + OpenVINO 2026.4.1 CPU/GPU.0/GPU.1/NPU): OpenVINO GenAI arm measured on
      sol already; NPU is not a ternary decode path (static shapes, INT4 only).

## Closed / measured (do not reopen without a new interval)

- P0 super-expert guard — done (`prune --protect`), 0.07% of bytes, 96 identical to unguarded.
- P2 functional screen — built (`tools/funcscreen`), kill property measured.
- P3/P4 merge + ridge router — killed on the walk (prune wins 12x at equal bytes).
- P10 rotation before rounding — measured, parked.
- qwen3moe naive ternary re-quant — measured dead (+7.38 nats, 0/40).
