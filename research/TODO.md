# TODO (updated 2026-12-18)

What is open, in order. The evidence behind each item is in `research/masterplan.md` (§1 measured,
§3 plan/status, §6 board), `research/PIPELINE-PLAN.md` (pipeline + experiments E1-E12) and
`research/PLAN-CONTINUATION-2026-11-12.md`. An item is only closed by a paired walk with an interval
(or a measured byte/token count), never by a sign or a mean.

## A. Re-fork and port to upstream 1.1.4

- [x] **Branch `intel-1.1.4` from `upstream/main` (Kindi 1.1.4)** and keep `main` = upstream. The fork
      repo `red-raine/kindi-intel` is public and its `main` equals `upstream/main`.
- [ ] **Port this fork's CPU upgrades** into 1.1.4's `kindi/kcpu.c` + `kindi/cpu.py` (E1) — core done
      2026-12-18; remainder open:
      - [x] `rows8_b2` + `kc_step2` (two tokens per weight pass, bit-exact to two `kc_step` calls)
      - [x] `kc_state_load` (rollback after speculative accept) and `Runner.spec_*` in `server.py`
      - [x] `KINDI_CPU_SPEC=1`, `generate_spec`, `kindi spec-check`
      - [ ] `kc_vlut_gemv` measurement surface (not wired into decode) and `tools/vlut/`
      - [ ] MoE `moe_fetch` paging / `kc_stage` follow-up (see `research/CPU-PERF-2026.md`); diff 1.1.4 `moe_cpu.c` first
      - [ ] `cputune.py` remainder (physical-core threads, P-core affinity, THP off, OMP env) from the
            `intel-npu-gpu-acceleration-7749e` branch
  - Gate: `python -m tools.selftest` (12 ok: step2 default/avx/scalar, rollback, spec-check, CLI) and
    `kindi spec-check --tokens 8` pass on the synthetic fixture; token-exactness on the 2B pack
    (8 threads) has **not** been run yet.
- [x] **Intel audit** — `research/INTEL-AUDIT.md`: upstream 1.1.4 Arc engine (`kindi/arc/*.cl`,
      `intel.py`, `tools/install_arc.sh`, `--gpu arc`) and Rockchip NPU vs our branch (`intel.py`,
      `ov_build.py`, `diskp2p.py`, `cputune.py`). Steal list in §4.
- [x] **Research docs, wiki, scripts, infra and CPU epilogue tool on `intel-1.1.4`** — the full
      `research/` tree (docs, UTF-8 graphify wikis, `scripts/`, `infra/`), `tools/bitnet_gemm` and the
      CPU port are committed on `intel-1.1.4`; the 0.3.0-only experiment tools remain on the freebuff
      branch until ported.
- [ ] **CUDA patches**: diff upstream 1.1.4 `kindi/*.cu` / `install.sh` against our 0.3.0 base for
      Kepler/Pascal fixes we had (maxwell/pascal unlock, sm_35 paths) and keep what 1.1.4 lacks.
- [ ] **Kepler K6000 on nyx**: 1.1.4 already runs K6000 (documented on dual K6000). Check driver
      470.256.02 + CUDA toolkit present on nyx; run their install path before any patch work.
- [ ] **Arc B50 on sol**: verify device id against `0xe2xx`; run `tools/install_arc.sh`; keep `ov_build.py`
      as the comparison arm (E11 also runs the fp16 epilogue device check there).
- [x] **Wiki from graphify** for 1.1.4 and for this fork (`research/wiki/`), converted to UTF-8.

## B. Engine (from masterplan; evidence in research/masterplan.md)

- [ ] **P5** 2.0 → 1.667 bpw packing (byte cut). Unblocked: the kernel is issue-bound, not
      bandwidth-bound, so measure `stream_probe` first and only build if it pays.
- [ ] **P6** pin hot tensors / merged expert reads. Measured on `C:` NVMe 1.65-3.33 GB/s; packs on `B:` HDD
      are 0.23 GB/s (64 ms/expert) — move packs to `C:` or RAM first.
- [ ] **P7** exact n-gram speculative decode on the CPU engine: ported to 1.1.4 for two tokens
      (`KINDI_CPU_SPEC=1`, +1.18x at 0.86 acceptance, break-even ~0.4-0.5 on the 0.3.0 measurements);
      flag default off until acceptance is measured on our traffic.
- [ ] **P9** verifier-gated selection (`tools/astvalid` + `--select k`) — after P2 harness (exists:
      `tools/funcscreen`, 40 fixed items).
- [ ] **P1** saliency / non-uniform pruning: measured, keep uniform mass (rule stands).

## C. Training / conversion pipeline (plan: `research/PIPELINE-PLAN.md`; experiments E1-E12)

- [x] **fp16 epilogue at K=1024 simulated on host** (`tools/bitnet_gemm/reference.simulate_fp16_epilogue`,
      10 checks): kernel arm (a fp16, acc fp32, out fp16) max abs 0.0651, rel L2 2.94e-4, 0 argmax
      changes; fp32 out 2.08e-4; fp16 acc 7.14e-4. Decision: keep fp16 store for activations, fp32 only
      where bit-exact logits matter. Device run open (E11).
- [ ] **S1 freeze one faithful dense ternary baseline** (bonsai-2b): paired NLL + funcscreen + prepost
      re-run with fresh intervals, single status table (E2).
- [ ] **S2b RCO + GSQ converter** (`kindi/rco_gsq.py`, `kindi convert --mode rco-gsq --calibrate-data
      --rco-hadamard --gsq-fisher`; E3): block-Hadamard outlier rotation + SmoothQuant channel scaling,
      Fisher-weighted grid snapping, `weighted_mse`, no-rotation control. Gate: paired NLL CI,
      funcscreen ≥ baseline, delta < +0.05 nats unrefit as screen only.
- [ ] **S2c post-quant refit/distill** (E4): teacher→student KL (300–800 steps), tangential LoRA +
      NLM radial projection, fold deltas to scales/codes; gate `delta_nats < -0.005` with CI excluding 0
      + funcscreen/prepost. **Draft-head distillation** on post-quant student logits (E8), gate
      `draft_accept >= 0.85` on `kindi spec-check`.
- [ ] **Consolidate layerwise/progressive pruning** into one reusable loop (per-layer budgets, guards,
      gate after each stage) on the S1 baseline.
- [ ] **Make `qwen3moe` faithful**: ternary re-quantisation is +7.38 nats (dead end); needs refit/distill
      + calibration corpus + mixed-precision budget. Gate control first.
- [ ] **S4 datasets + SFT corpus** (E5): git diffs/logs/coding-agent errors + `B:/datasets` cleaned
      (`clean/eq_cleaned.jsonl`, `traces`, `zcode`, `distilling`, `wave26_pure`, ...) + HF APRIL Lean 4,
      Lean-Workbook, CLEVER/VeriSoftBench, tested Python; PII anonymizer, dedup, balanced fences,
      >100 dataset tests, contamination check vs funcscreen/prepost/eval sets, manifest with hash/
      licence/role.
- [ ] **S5 fine-tune + RSI** (only after S2): STE ternary QAT, distillation, sample-k + `astvalid`/tests
      selection; verifier-in-the-loop RLVR (`lake env lean`, `pytest` exit 0 → reward +1) (E10); keep a
      round only if the paired interval excludes 0.
- [ ] **S5b two-tier evals** (E6, E7): lighteval/lm-eval 6-domain suite (GSM8K/MATH-500/GSM-Symbolic,
      BBH/ZebraLogic, HumanEval+/MBPP+/LiveCodeBench, ARC-C/SciQ/GPQA-D, IFEval/TruthfulQA) + long
      token-matching prompts for pre/post training; Harbor (`harbor-index@1.3`, Terminal-Bench 2.0)
      blocked on Docker socket / gated checkpoints only; compose stub in `research/infra/`.
- [ ] **S7 `knowledge.klut` LUT experiment** (E9): `tools/build_klut.py` for suffix-trie/Markov +
      entity-tuple LUT from Graphify graph.json + datasets; feed `rows8_b2`/`generate_spec`; measure
      draft acceptance and write tok/s paired; lossless by construction (bit-exact verify).
- [ ] Scale to Qwen3-Coder-30B-A3B Q2_K only after the small oracle is validated.
- [ ] LFM3 / Qwen3.8-Flash-Next spikes; `IMP-*, catalog-only` stay research until kernels exist.
- [ ] Pre/post outcome harness ("1,000 question" spec) — run on a pack, store outputs.
- [ ] **S6 Tests**: every pipeline stage gets a paired gate; `suite:funcscreen`, `suite:prepost`,
      `suite:rco_gsq`, `suite:klut`, `suite:pipeline_gate`, `suite:epilogue` wired into `tools/selftest.py`.

## D. Infrastructure (runbook: `research/INFRA-RUNBOOK.md`)

- [ ] `nyx`: remove dockerd, run kiri, install k3s agent and join the cluster on `tye`/`lyre` (needs root
      on nyx for install; `kiri k8s start` is single-node only and has not been run: kiri reports "not created").
- [ ] `tye` + `lyre`: k3s v1.37.2 active on both (API 6443, peer 2380); kubeconfig `/etc/rancher/k3s/k3s.yaml`
      is root-only. Needs root to list nodes, join `lyre`/`nyx`, and publish kubeconfig to `zcoder`.
- [ ] **Gitea on k3s**: gitea 28.1.0 is up on `lyre:3000` (verified); old remote `192.168.8.217:3005` dead;
      `lair/kindi-intel` 404 on the new host. Put gitea on k3s with data on the USB `/mnt/media` (lyre),
      restore repo + update local `gitea` remote.
- [ ] **DNS**: check which DNS serves k3s services; fix names once nodes join; verify `dig`/`getent`.
- [ ] Install new kindi on `crystal eyes` and `nyx` via kiri (kiri docs: `kiri ps/exec/compose`,
      `kiri k8s start`, `kiri setup`). `crystal eyes` is not in `~/.ssh/config` — add it first.
- [ ] **Harbor + lighteval in kiri**: local kiri 0.3.2 doctor ok; compose stub
      `research/infra/docker-compose.eval.yml`; needs a model endpoint and Docker socket for Harbor.
- [ ] `sol` (Arc Pro B50 + OpenVINO 2026.4.1 CPU/GPU.0/GPU.1/NPU): OpenVINO GenAI arm measured on sol
      already; NPU is not a ternary decode path (static shapes, INT4 only).

## Closed / measured (do not reopen without a new interval)

- P0 super-expert guard — done (`prune --protect`), 0.07% of bytes, 96 identical to unguarded.
- P2 functional screen — built (`tools/funcscreen`), kill property measured.
- P3/P4 merge + ridge router — killed on the walk (prune wins 12x at equal bytes).
- P10 rotation before rounding — measured, parked (folded into E3 RCO+GSQ as an NLL-gated arm).
- qwen3moe naive ternary re-quant — measured dead (+7.38 nats, 0/40).
- fp16 epilogue host simulation at K=1024 — measured; keep fp16 store, fp32 only for bit-exact logits.
- Wiki UTF-8 conversion — 235 files converted to UTF-8, 0 invalid files.
