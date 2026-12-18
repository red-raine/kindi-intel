# Research Log

## init
- Created research project for lossless/near-lossless conversion autoresearch.
- Wired `tools.autoresearch_eval.py` (paired NLL + optional funcscreen/prepost compare).
- Installed autoresearch-skill to /c/Users/myste/.claude/skills/autoresearch-skill (if not present).
- Next: establish stable paired bonsai pre/post baseline (chat-template/stop tuning), then H4/H3 dense experiments.

## 2026-11-12 (continued)
- Added `docs/ADVANCED-EXPERIMENTS-2026.md`: model2vec-rs/tokenlearn/ngram2vec/TMAC spine-head ideas, SemHash, DeepSpeed-MoE-NLG+Unsloth distill, Colab CLI+OAuth/Paperspace infra, nyx backend routing (CPU/NPU/iGPU/K6000), H6-H9 hypotheses, RCO/GSQ v2 analyze-existing-then-improve pipeline, upstream kindi sync + Strata patch phase.
- Updated `research/lossless-conversion/research.md`, `DOING.md`, `TODO.md`, `research/masterplan.md` status/next actions to reflect new phases.
- Baseline: `python -m tools.prepost --pack B:/models/packs/bonsai-2b-v2 --limit 20 --ntokens 128 --out B:/models/scratch/prepost-bonsai2b-v2-baseline20.json` => 4/20 (0.20), 126s. Dominant failures: think/format leakage and answer extraction (reasoning_outcome/action_json/arithmetic), not clean capability signal. Need template/stop stabilization and larger paired baseline.
- Gates: `python -m tools.prepost --selftest` ok; `python -m tools.moe_requant.probe --selftest` 6/6 ok.
- Next: stabilize prepost prompt/template/stop for bonsai; run baseline50/100; start RCO/GSQ pipeline audit (`kindi/rco.py`, `kindi/gsq.py`, `kindi/convert.py`); plan H1 routed-calibration for qwen3moe; begin learnrea/RE triage spikes.

## 2026-11-12 (continued, infra/QVAC/Paperspace)
- Added QVAC SDK 0.12.0 / TurboQuant (ICLR 2026, per public snippets) as KV-cache quantization/context-capacity research input in `docs/ADVANCED-EXPERIMENTS-2026.md` and `research/lossless-conversion/research.md`; gate required (quality/memory/compat). Distinct from P8 eviction-for-latency.
- Paperspace research (DigitalOcean docs verified 2026-07-13): Free C4 CPU + M4000 GPU notebook machines on Free/Pro/Growth; Pro $8/mo adds free P4000/P5000/RTX4000/RTX5000/A4000 notebook machine classes and 15GB storage. Assessment: low ROI now vs preferred Colab + existing Modal/Kaggle; treat Paperspace Pro optional pending concrete measured need.
- Infra preference clarified: Google Colab (CLI+OAuth) primary now; Modal/Kaggle available; nyx backend routing matrix needed (CPU/NPU/iGPU/K6000). K6000 legacy/limited.
- Updated `DOING.md`, `TODO.md`, `research/masterplan.md` continuation/status notes to include H6/H7, RCO/GSQ v2, P-sync, KV-cache context experiments, and cloud routing.
