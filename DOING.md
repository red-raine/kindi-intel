# DOING (2026-11-12)

- [~] Update todos/plans/master plan/doing/experiments to use lab + autoresearch skill (advanced phases added in `docs/ADVANCED-EXPERIMENTS-2026.md`; keep syncing as work lands)
- [x] Stabilize bonsai-2b-v2 prepost baseline: stop ids now derived from each pack's vocab (`_pack_eos_ids`), selftest green, 5/5 probed items pass; `arith-0068` shows passed != answered (`think_closed=False`, 1024 tok)
- [ ] Baseline50/100 paired runs on the stabilized harness (template + thinking + eos stop)
- [ ] Unblock faithful ternary-MoE (routed calibration/refit/distill) for qwen3moe (H1)
- [ ] Audit RCO/GSQ/convert pipeline and prototype analyze-existing-then-improve plan synthesis (RCO/GSQ v2)
- [ ] Profile layerwise vs resident vs paged and importance-aware quant/residency opportunities (H6/H7) on nyx; plan sol/XPU when ready
- [ ] Time a real prune job end to end on nyx (only the selftests were timed; they measure interpreter startup)
- [ ] Run RE triage (learnrea) on llama.cpp/colibri/strata/airllm, extract actionable ideas, gate each
- [x] Upstream `ahtx/kindi` read: CUDA-first with a HIP shim in `kindi/gpudrv.py`, K6000 officially supported (driver 470 / CUDA 10.2 / Kepler); `bridge/`, `dspine`, `docs/{DSPINE,MTP,WINDOWS,CONTAINERS}.md` not yet ported
- [x] N-gram spec decode debugged (2026-11-13): `m2` was built without `fold_on`, so token 1 of every pass ran unfolded - diverged from greedy 4/4 on a rotated pack. Fixed, `suite:speccheck` added, `identical 4/4` on fixture + `bonsai-2b-v2` + local + nyx. Then measured: **1.193x local, 0.643x on nyx** at the same 0.715 acceptance (pass 1.602x vs **3.131x** a step)
- [ ] Port `dspine` (spec decode) + `bridge/` - **killed on nyx**, the parameter-free drafter already loses there at 0.715 acceptance; only worth it on a host whose pass cost is under 1.7x a step (the local box is 1.602x)
- [x] nyx measured (2026-11-13): hybrid thread default fixed in `kindi/cpu.py` (`topo_threads`), **5.83 -> 63.57 tok/s (10.9x)**, 64.33 in Docker, 2.88x over the local box; gate wall 82.80 s -> 22.37 s
- [x] nyx iGPU measured: SYCL read **79.12 GB/s** vs CPU 6 P-cores **80.02 GB/s** - no bandwidth added, A5 confirmed
- [ ] A1/A2: run the fork on the K6000 - **blocked**: driver 470 installed but DKMS built for kernel 7.0.14-43, box runs 7.1.5-finalboss-U1 (boot the old kernel or `dkms install`)
- [ ] A3/A4: one ternary GEMV in OpenCL C behind a `gpudrv`-style shim for Arc Pro B50 (224 GB/s), reduce widths restated
- [ ] Infra: Colab CLI+OAuth bootstrap (preferred now), document Modal/Kaggle routing, keep Paperspace optional (Pro likely low ROI per `docs/ADVANCED-EXPERIMENTS-2026.md`)
- [ ] Survey KV-cache quantization/context expansion (QVAC TurboQuant/ICLR 2026) for capacity experiments, gated
- [ ] Extend `tools.autoresearch_eval`/gates as needed and run smallest falsifiers (H3/H4)
