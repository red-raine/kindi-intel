# DOING (2026-11-12)

- [~] Update todos/plans/master plan/doing/experiments to use lab + autoresearch skill (advanced phases added in `docs/ADVANCED-EXPERIMENTS-2026.md`; keep syncing as work lands)
- [x] Stabilize bonsai-2b-v2 prepost baseline: stop ids now derived from each pack's vocab (`_pack_eos_ids`), selftest green, 5/5 probed items pass; `arith-0068` shows passed != answered (`think_closed=False`, 1024 tok)
- [ ] Baseline50/100 paired runs on the stabilized harness (template + thinking + eos stop)
- [ ] Unblock faithful ternary-MoE (routed calibration/refit/distill) for qwen3moe (H1)
- [ ] Audit RCO/GSQ/convert pipeline and prototype analyze-existing-then-improve plan synthesis (RCO/GSQ v2)
- [ ] Profile layerwise vs resident vs paged and importance-aware quant/residency opportunities (H6/H7) on nyx; plan sol/XPU when ready
- [ ] Run RE triage (learnrea) on llama.cpp/colibri/strata/airllm, extract actionable ideas, gate each
- [x] Upstream `ahtx/kindi` read: CUDA-first with a HIP shim in `kindi/gpudrv.py`, K6000 officially supported (driver 470 / CUDA 10.2 / Kepler); `bridge/`, `dspine`, `docs/{DSPINE,MTP,WINDOWS,CONTAINERS}.md` not yet ported
- [ ] Port `dspine` (spec decode) + `bridge/`, then gate acceptance on our traffic
- [ ] A1/A2: run the fork on the K6000 (`sm_35`, CUDA 10.2, CuPy 9.6), gate token-identity then tok/s
- [ ] A3/A4: one ternary GEMV in OpenCL C behind a `gpudrv`-style shim for Arc Pro B50 (224 GB/s), reduce widths restated
- [ ] Infra: Colab CLI+OAuth bootstrap (preferred now), document Modal/Kaggle routing, keep Paperspace optional (Pro likely low ROI per `docs/ADVANCED-EXPERIMENTS-2026.md`)
- [ ] Survey KV-cache quantization/context expansion (QVAC TurboQuant/ICLR 2026) for capacity experiments, gated
- [ ] Extend `tools.autoresearch_eval`/gates as needed and run smallest falsifiers (H3/H4)
