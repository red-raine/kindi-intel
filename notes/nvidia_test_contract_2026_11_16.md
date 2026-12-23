# NVIDIA path test contract

This host cannot run the NVIDIA path:
- Python 3.12.10, no `cupy` importable here
- no `nvidia-smi`, no `nvcc` on PATH
- no GPU context reachable from this shell

So the NVIDIA test is a remote/inter-arch gate, not a local compile test.
The point of this note is that when a CUDA card exists, the test is already defined
by the code in `kindi/engine.py`, `kindi/spec.py`, and `kindi/gpudrv.py`.

## What the NVIDIA path actually is, in this repo

- One-card CUDA engine:
  - `kindi/engine.py:Engine` builds off `kindi.cu` and the `KERNELS` tuple
  - loads `kindi_pack.json`, `index.json`, `bcodes_index.json`
  - repacks ternary kernels on the host and uploads them to the card
  - device probe uses `cp.cuda.runtime.getDeviceProperties`
- Tensor-core + speculative path:
  - `kindi/spec.py` is the sm_80+ tensor-core decode and speculative decode path
  - CUDA-graph replay, plan-per-T, verify-commit semantics
  - drafter hooks: ngram, draft2b, both, MTP, dspine
- Driver layer:
  - `kindi/gpudrv.py` is libcuda on NVIDIA, HIP shim on ROCm

So “enable the NVIDIA path” is mostly already in the code; the test is whether it
loads, decodes, and stays token-exact on a real card.

## Minimal NVIDIA test, once a card is available

Prerequisites:
- a CUDA-capable NVIDIA card and driver on the test machine
- CuPy importable there
- a converted kindi pack present, e.g. from `kindi convert` on a qwen35/qwen3 GGUF

Step 1 — load + decode:
- start `kindi serve` or a direct engine load on the card
- decode a fixed short prompt greedily
- capture the emitted token ids

Step 2 — token identity vs a reference:
- same prompt through the reference path available for that model on that machine
- compare emitted token ids; the spec is token-exact greedy output

Step 3 — speed, not claimed as a win yet:
- tok/s on the NVIDIA card
- record context, model, pack, driver, CUDA arch
- no speedup claim unless measured and repeatable

Step 4 — inter-arch comparison, only after Step 2 passes:
- same model, same pack format, same prompt
- one arm on NVIDIA, one arm on the Intel or CPU path
- paired, same tokens, same order, per-token delta
- report token count and corpus; do not compare across corpora
- do not say “lossless” until the functional screen and the paired walk agree

## Inter-arch split: do not start this until the boundary is defined

If the goal is “split across NVIDIA + Intel in one step,” that is not the same as
“run the NVIDIA path and run the Intel path.” The code does not yet have one coherent
two-device step boundary for this model class; before any split code is written, the
split must be defined explicitly as one of:

- model split across two devices with a step boundary inside the model
- prompt/generation offload between devices
- drafter/verify split
- MoE expert placement split

Until that is written down and the copy tax is priced, inter-arch split is a
documented design option, not an implemented path.

## Honest limitation to report

On this Windows host:
- the NVIDIA path can be read and prepared, but not exercised
- any claim that the NVIDIA path “works” here would be false
- the NVIDIA test must be reported as “not run here,” with the exact prerequisite missing
