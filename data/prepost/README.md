# data/prepost/prepost_1k.jsonl

Deterministic 1,000-item **pre/post importing + outcome/action** evaluation set (v1, seed 1337). Used by `tools.prepost` to compare a baseline/reference arm against a converted/imported/quantized/pruned/ternarized pack on identical prompts with paired, intervalled scoring.

- **Categories (balanced):** `arithmetic`, `code` (`python_exec`), `action_json` (`json_eq`), `reasoning_outcome` (multi-step chain labels, verifiable final outcome).
- **Regenerate:** `python -m tools.prepost --build-dataset --dataset data/prepost/prepost_1k.jsonl --n 1000 --seed 1337`
- **Hash:** recorded in every run/compare (`dataset_sha256`); runs on different datasets are not comparable.

Extend with domain/trace-derived items (B: `traces/`, `distilling/`, `data-miner/`, `exodus/factory/forge`, `model-zoo/`; cleaned/decontaminated HF trace corpora) converted to verifiable outcomes/actions. Keep train/eval separation. See `tools/prepost/README.md`.
