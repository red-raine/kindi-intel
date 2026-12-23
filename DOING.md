# DOING (2026-11-12)

- [~] Update todos/plans/master plan/doing/experiments to use lab + autoresearch skill (advanced phases added in `docs/ADVANCED-EXPERIMENTS-2026.md`; keep syncing as work lands)
- [x] SteerDistill (arXiv:2611.13410) + Draft-OPD reviewed; dataset request/handoff authored: `docs/DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md` (builder prompt for coding/math/science/tool + spec-draft/on-policy + redacted local-session mining; eval/decontam). Gitea pushed (4d3e8ca + follow-ups).
- [x] Spec B1/B2/A0 (nyx, 2026-11-14): `tools/specbench/probe.py` measures one step, `step2` with/without snapshot and `rollback` on the same state — **pass 1.52x a step** (20.3 vs 13.1 ms), snapshot **0.14–1.64 ms**, rollback 1.6 ms; stage counters now attribute `step2` (gemv 18.60 of 20.34 ms), and the snapshot copy runs across all threads. `step2` 28.33 ms / 2.19x from 2026-11-13 **did not reproduce**; §11's "13 ms orchestration" is withdrawn. End-to-end **1.09x** on nyx pycode (median of 4 runs, per-prompt median 1.11x) at acceptance 0.74–0.79, replacing 0.643x. Next: same walk on {docs,prose,goqa}; a repetition-heavy slice; `kc_step4` only if acceptance at k=3 holds.
- [ ] Spec A1/A3: repetition-heavy + static corpus-spine acceptance sim (A1 contiguous-suffix gave no gain on low-rep pycode 0.508->0.508), p-gram/skip candidates (token-identical verify); B4 pass cost at N=4/N=8 before deeper drafts.
- [ ] C1 (nyx, docker, pre-seeded, no egress): probe NPU/OpenVINO **toolkit/GenAI** (not OVMS) for drafter-only/static/aux — measure draft latency+sync vs verify; keep iGPU decode-verify off table (BW parity). Stage lyre (zcoder@lyre, N100) with pack/corpus via volume for contrast.
- [x] Stabilize bonsai-2b-v2 prepost baseline: stop ids now derived from each pack's vocab (`_pack_eos_ids`), selftest green, 5/5 probed items pass; `arith-0068` shows passed != answered (`think_closed=False`, 1024 tok)
- [ ] Baseline50/100 paired runs on the stabilized harness (template + thinking + eos stop)
- [ ] Unblock faithful ternary-MoE (routed calibration/refit/distill) for qwen3moe (H1)
- [ ] Audit RCO/GSQ/convert pipeline and prototype analyze-existing-then-improve plan synthesis (RCO/GSQ v2)
- [ ] Profile layerwise vs resident vs paged and importance-aware quant/residency opportunities (H6/H7) on nyx; plan sol/XPU when ready
- [ ] Time a real prune job end to end on nyx (only the selftests were timed; they measure interpreter startup)
- [ ] Run RE triage (learnrea) on llama.cpp/colibri/strata/airllm, extract actionable ideas, gate each
- [x] Upstream `ahtx/kindi` read: CUDA-first with a HIP shim in `kindi/gpudrv.py`, K6000 officially supported (driver 470 / CUDA 10.2 / Kepler); `bridge/`, `dspine`, `docs/{DSPINE,MTP,WINDOWS,CONTAINERS}.md` not yet ported
- [x] N-gram spec decode debugged (2026-11-13): `m2` was built without `fold_on`, so token 1 of every pass ran unfolded - diverged from greedy 4/4 on a rotated pack. Fixed, `suite:speccheck` added, `identical 4/4` on fixture + `bonsai-2b-v2` + local + nyx. Then measured: **1.193x local, 0.643x on nyx** at the same 0.715 acceptance (pass 1.602x vs **3.131x** a step)
- [ ] Port `dspine` (spec decode) + `bridge/` — **un-killed (2026-11-14)**: the premise of the kill (nyx pass 3.13x a step) was a single bad run; the measured pass is 1.52x and the parameter-free drafter wins **1.09x** on nyx pycode. Worth porting on its own merits now, still behind a paired A0 walk on the target traffic
- [x] nyx measured (2026-11-13): hybrid thread default fixed in `kindi/cpu.py` (`topo_threads`), **5.83 -> 63.57 tok/s (10.9x)**, 64.33 in Docker, 2.88x over the local box; gate wall 82.80 s -> 22.37 s
- [x] nyx iGPU measured: SYCL read **79.12 GB/s** vs CPU 6 P-cores **80.02 GB/s** - no bandwidth added, A5 confirmed
- [ ] A1/A2: run the fork on the K6000 - **blocked**: driver 470 installed but DKMS built for kernel 7.0.14-43, box runs 7.1.5-finalboss-U1 (boot the old kernel or `dkms install`)
- [ ] A3/A4: one ternary GEMV in OpenCL C behind a `gpudrv`-style shim for Arc Pro B50 (224 GB/s), reduce widths restated
- [ ] Infra: Colab CLI+OAuth bootstrap (preferred now), document Modal/Kaggle routing, keep Paperspace optional (Pro likely low ROI per `docs/ADVANCED-EXPERIMENTS-2026.md`)
- [ ] Survey KV-cache quantization/context expansion (QVAC TurboQuant/ICLR 2026) for capacity experiments, gated
- [ ] Extend `tools.autoresearch_eval`/gates as needed and run smallest falsifiers (H3/H4)


## 2026-11-15 session (merge-friendliness/wiki/env discovery)
- [x] Verified baseline: `python -m tools.selftest` → 133 ok, 1 skipped, 0 failed (RC 0). No new commits/push.
- [x] Probed `zcoder@lyre` (N100, 4C AVX2, Docker 29.6.2, docker smoke OK) and inventoried `B:\datasets` for on-policy/spec candidates; documented in `docs/env-and-dataset-findings-2026-11-15.md`.
- [x] Authored `docs/phase0-triage-and-experiment-plan-2026-11-15.md`, `docs/MERGE-AND-REFACTOR-STRATEGY.md`, and wiki (`docs/wiki/README.md`, `docs/wiki/codebase-inventory.md`) with file-by-file grouped inventory and C/Rust/Python triage (planning only; no mass rename, no whole-repo rewrite).
- [x] Cache hunk-intent signoff (provisional) documented in `docs/cache-hunk-signoff-2026-11-15.md` (fork spec_* retained; upstream turn-save/session intents adopted/adapted; runtime gates pending).
- [x] Initial core hunk matrices captured in `docs/phase0-core-hunk-matrices-2026-11-15.md` (spec/cpu/engine/convert/server/moe; spec/cpu @@-level done).
- [x] `@@`-level annotations produced for `kindi/spec.py` (41) and `kindi/cpu.py` (9): `docs/phase0-spec-cpu-hunk-annotations-2026-11-15.md`.
- [x] Continued research/planning: 2026 spec-decoding findings + convert/server `@@` annotations + staged-assets inventory + specbench/lyre-docker protocol docs.
- [x] Executed expanded CPU experiments: `spec-check` PASS + 7 `bench-spec` runs (bonsai-1.7b/2b-v2, multiple corpora/offsets) with token-identical outputs and domain/variance analysis; logged in `docs/experiments/spec-ngram-cpu-bonsai2b-2026-11-15.md`.
- [x] Intel iGPU/NPU track researched (ZLUDA vs SYCL/oneAPI vs OpenVINO GenAI) and captured in `docs/intel-gpu-openvino-zluda-research-2026.md`; planning-only dataset sample manifest added at `docs/dataset-manifests/onpolicy-candidates-sample-2026-11-15.json`.
- [x] Dataset/training-source research captured in `docs/dataset-and-training-sources-2026-11-15.md` (HF distillation/agentic/coding/rlreason collections + local tool-call/code findings; on-policy/gated plan).
- [x] ASTRA-SFT-1k added to dataset/training source plan (`docs/dataset-and-training-sources-2026-11-15.md`).
- [x] Added UltraData-SFT-2605 / Superior-Reasoning-SFT-gpt-oss-120b / KodCode-V1-SFT-R1 / opc-sft-stage2 to dataset plan and authored `docs/speculative-drafter-ecosystem-research-2026-11-15.md` (Bonsai DSpark/MTP findings, on-policy + gating implications).
- [x] Plans updated with Qwen/QwQ per-target draft example (`tugstugi/Qwen2.5-Coder-0.5B-QwQ-draft`) in `docs/speculative-drafter-ecosystem-research-2026-11-15.md`.

- [~] Phase 0 core reconcile remains per-hunk/capability-preserving: `cache.py` intent signoff pending; `spec.py`/`cpu.py`/`engine.py`/`convert.py`/`server.py` matrices+safe slices pending; staged mtp/dspine/moe_cpu/spm/CUDA assets unwired/default-off.
- [ ] "Fix running experiments": no active runs/logs/PIDs identified (need host/command/container/log/failure details).
- [ ] Asset/hardware-gated next: token-identical + specbench on-policy baselines (95% block-bootstrap CI), 80% n-gram spec iteration, lyre Docker harness, OpenVINO GenAI (Toolkit/GenAI) on i9 Ultra, TokenSkipping A/B, P2 functional screen.
- [ ] `@@`-level annotations for `kindi/convert.py`/`kindi/server.py`; identify low-risk guardable slices.

- [x] Built/executed `tools/specbench_cpu_harness.py` for deterministic paired-bootstrap CI measurements; added 2x12-window runs (spec.py, README) with token-identical outputs and documented results.
- [x] Lyre prep executed (sync/extract/pack/image cache); native venv numpy install timed out — benchmark run pending. Continued local harness experiments (RSI sample) and documentation.

- [x] Researched `paragontasx/ferro` (N100 iGPU/OpenCL GGUF engine) and wrote `docs/research-ferro-lyre-inference-2026-11-15.md` with applicability, Lyre profile, hypotheses (H-L1..H-L6), and next actions.
- [x] Executed Lyre docker harness run (bonsai-1.7b, spec.py, 8w, OMP=4): 62/107 acc 0.579, agg 0.987x, 8/8 identical. Added local harness runs (cache.py, 1.7b README) and lookup probe; patched harness with robust stats (median/trimmed).
- [ ] Pending: collect/complete Lyre OpenCL ICD probe (`clinfo`), resync patched harness to Lyre, run CPU pinning/thread matrix, evaluate ferro build/run on supported GGUF if CL available.
