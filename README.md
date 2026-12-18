<p align="center"><img src="assets/kindi-banner.svg" alt="Kindi Intel fork: ternary language models on 9th-gen Intel CPUs (AVX2, no AVX-512) and low-cost GPUs" width="100%"></p>

# Kindi — Intel fork

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Commercial licenses available](https://img.shields.io/badge/commercial%20licenses-available-green.svg)](COMMERCIAL-LICENSE.md)
[![Base: Kindi 0.3.0](https://img.shields.io/badge/base-Kindi%200.3.0-lightgrey.svg)](https://github.com/ahtx/kindi)

A fork of **[ahtx/kindi](https://github.com/ahtx/kindi)**, the inference engine for Prism ML's ternary
**Ternary-Bonsai-2** models, focused on making it run fast on **Intel CPUs** and on writing down what was
measured so the next person does not have to guess.

This branch is the 0.3.0-based research fork (CPU engine, lossless import, MoE pruning). The port to the new
upstream release (Kindi 1.1.4, which added Intel Arc as well) is on branch `intel-1.1.4`.

## What is different in this fork

### CPU engine for a 9th-gen Intel desktop (AVX2, no AVX-512, DDR4)

The target machine is an Intel i9-9980HK (Coffee Lake): 8 cores, AVX2 + FMA3 + F16C + BMI2, no AVX-512,
no VNNI, no AMX. That is the same instruction set as a 9th-gen i9 desktop.

- **Pair-code LUT GEMV** (`kindi/kcpu.c`): 8 rows x 2 columns per `vpermps`, one `vk` table per token.
- **Two-token verify pass** (`rows8_b2`, `kc_step2`): two tokens through one weight stream, **bit-exact** to two
  single steps. A two-token pass costs 1.351x one token; end to end +1.18x at 0.86 draft acceptance.
- **n-gram speculative decode on the CPU** (`KINDI_CPU_SPEC=1`, `generate_spec`, `kindi spec-check`).
- **ISA tiers and run-time CPUID dispatch**: avx2/avx/sse4.1/scalar (the scalar and sse4.1 tiers give the same
  tokens), plus a native Windows build.
- **MoE FFN** in the CPU engine with a NumPy-validated reference, router softmax, top-k, and pair-code
  expert paging (`kindi convert --paircodes`).
- **What was measured and rejected** is in `research/CPU-PERF-2026.md`: hugepages (~0%), `MADV_WILLNEED` (0%),
  mirror consolidation (0.55x), `vpshufb` table (0.49x), int16 LUT (3.4-4.0x slower), int8 activations (not exact).
  The kernel is **issue-bound, not bandwidth-bound** at 8 threads: 0.17-0.19 `vpermps`/cycle against a cap of 1.0.

### Lossless import and MoE compression with gates, not vibes

- Every claim is a **paired NLL walk** over the same tokens with a 95% block-bootstrap interval. A sign is not
  a result; an interval covering zero leaves the item open.
- **Prune 112/128 experts**: +0.0045 nats [−0.0082..+0.0174] on 1,785 held-out tokens — lossless within 0.02,
  for 82.9% of expert bytes. 96 is not established (+0.0164).
- **Merge 128 → 64 pairs**: +1.077 nats; routing ≤ +0.17, arithmetic ≥ +1.08. Pruning beats merging at equal
  bytes (see `research/EXPERT-MERGE.md`, `research/EXPERT-PRUNE.md`).
- **Functional screen** (`tools/funcscreen`, 40 fixed prompts, `tools/astvalid`) beside the likelihood gate.
- **qwen3moe re-quantisation is a dead end**: +7.38 nats, 0/40. Faithful ternary MoE needs refit/distill.
- **Pre/post outcome harness** (`tools/prepost`, 1,000 fixed prompts) and autoresearch lab under `tools/`.

### Research layout

All plans, measurements and experiments live under **`research/`**:

| file | what |
|---|---|
| `research/masterplan.md` | plan, measured state, status board (P0-P10) |
| `research/DOING.md` | what is in flight now |
| `research/TODO.md` | ordered open list |
| `research/appendix.md` | the research behind the plan, with links |
| `research/CPU-PERF-2026.md` | the CPU kernel measurements and triage (20 techniques) |
| `research/EXPERT-PRUNE.md`, `research/EXPERT-MERGE.md` | pruning and merging gates |
| `research/PLAN-CONTINUATION-2026-11-12.md` | audit of pipelines and the training/conversion track |
| `research/wiki/` | graphify wiki of the code |

## Measured speed

CPU engine, read of a ~2,000-token prompt / write of 256 tokens, best thread count
(full table in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| CPU | Model | Kindi read | llama.cpp read | Kindi write | llama.cpp write |
|---|---|---:|---:|---:|---:|
| AMD Ryzen 9 7940HS (8 cores) | 2B | 90.4 | 60.5 | 64.8 | 23.6 |
| Intel Core i7-8700 (6 cores) | 2B | 42.5 | 33.45 | 28.92 | 18.12 |
| Intel Core i7-8700 | 4B | 17.02 | 12.97 | 12.61 | 7.75 |

On the i9-9980HK (8 threads, AVX2): 23-29 tokens/s on the 2B, bit-exact with the single-token path.

## Quick start

```sh
# CPU-only (no GPU needed): builds libkcpu.so on first use
KINDI_DEVICE=cpu OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores \
  python -m kindi serve ~/.kindi/packs/bonsai-2b

# speculative CPU decode (greedy)
KINDI_DEVICE=cpu KINDI_CPU_SPEC=1 python -m kindi serve ~/.kindi/packs/bonsai-2b
```

The upstream installer handles NVIDIA (Kepler and newer), AMD Radeon and CPU setups:
`./install.sh` (see [docs/INSTALL.md](docs/INSTALL.md), [docs/CARDS.md](docs/CARDS.md)).

## Contributing

Read `AGENTS.md` (how this branch is worked), then `research/DOING.md` and `research/TODO.md`.
The repo gate is `python -m tools.selftest`. Commit messages state the finding, not the file list.
A CLA is required for upstream contributions ([CLA.md](CLA.md)).

## License

AGPL-3.0-only ([LICENSE](LICENSE)) with commercial licenses available ([COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)).
Kindi is Copyright (c) 2026 Amir Husain. This fork keeps the same license and the upstream notices ([NOTICE](NOTICE)).
