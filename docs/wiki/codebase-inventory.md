# Codebase inventory & C/Rust/Python triage (file-by-file oriented)

Generated/curated 2026-11-15 for merge-friendly planning. **This is a planning/wiki document, not a rewrite mandate.** Keep `kindi` package/module names and fork contracts stable for upstream merges (see `docs/MERGE-AND-REFACTOR-STRATEGY.md`).

## Criteria

| Choice | Use when | Avoid when |
|---|---|---|
| **Keep Python** | Orchestration, CLI, conversion/pack tooling, gates/selftests, research/analysis, server glue, configs, rapid iteration; behavior coupled to NumPy/PyTorch/CuPy ecosystems | Proven hot inner loop with measured bottleneck and stable interface |
| **C (or C/CUDA)** | Tight CPU kernels, SIMD/GEMV/GEMM inner loops, memory-layout/paging hot paths, CUDA kernels, ABI-stable perf-critical code with measurable wins; already used (`kcpu.c`, `*.cu`, `moe_cpu.c`) | Complex stateful orchestration, fast-changing logic, where Python overhead is not the limiter |
| **Rust** | Narrow, safety-critical or parser/IO utilities with clean FFI boundary, standalone tooling/services if team/toolchain supports it; only with interface spec + correctness/perf gates | Big-bang rewrites of engine/toolchain, components tightly coupled to Python/CuPy/GGUF/NumPy workflows, or anything needed for upstream diff compatibility |

**Rule:** propose language changes only per-component with (a) measured bottleneck or maintenance/safety benefit, (b) preserved behavior/format/API, (c) build/CI plan, (d) rollback path. Never as a whole-repo rewrite.

## Summary counts
- `kindi/`: 142 files
- `tools/`: 249 files
- `docs/`: 344 files

## kindi/ (runtime, kernels, convert, serving)
### C kernels/sources (.c) (2)
- `kindi/kcpu.c`
- `kindi/moe_cpu.c`

### CPU engine/runtime (3)
- `kindi/cpu.py`
- `kindi/hostram.py`
- `kindi/moe_cpu.py`

### CUDA kernels (.cu) (15)
- `kindi/chunk.cu`
- `kindi/chunk1.cu`
- `kindi/dspine.cu`
- `kindi/f16p.cu`
- `kindi/gemma4.cu`
- `kindi/gemma4_tc.cu`
- `kindi/kindi.cu`
- `kindi/nbq_mtp.cu`
- `kindi/spec.cu`
- `kindi/tc.cu`
- `kindi/tc_hip.cu`
- `kindi/tca.cu`
- `kindi/tcf.cu`
- `kindi/tcl.cu`
- `kindi/tcp.cu`

### Convert/pack/quant (13)
- `kindi/archs.py`
- `kindi/catalog.py`
- `kindi/convert.py`
- `kindi/gguf.py`
- `kindi/gsq.py`
- `kindi/layout.py`
- `kindi/packio.py`
- `kindi/ptload.py`
- `kindi/quant.py`
- `kindi/rco.py`
- `kindi/recipes.py`
- `kindi/refit.py`
- `kindi/rope.py`

### Data/manifests/docs-in-package (6)
- `kindi/mtp_heads.json`
- `kindi/reference-27b.json`
- `kindi/reference-4b.json`
- `kindi/reference-9b.json`
- `kindi/reference-nemotron-bolt-e4b.json`
- `kindi/reference.json`

### GPU engine/kernels (6)
- `kindi/chunk.py`
- `kindi/chunk1.py`
- `kindi/engine.py`
- `kindi/gpudrv.py`
- `kindi/tc.py`
- `kindi/tp.py`

### Gemma4 backend (12)
- `kindi/__pycache__/gemma4.cpython-312.pyc`
- `kindi/__pycache__/gemma4_cache.cpython-312.pyc`
- `kindi/__pycache__/gemma4_chat.cpython-312.pyc`
- `kindi/__pycache__/gemma4_tokenizer.cpython-312.pyc`
- `kindi/__pycache__/gemma4_tools.cpython-312.pyc`
- `kindi/__pycache__/gemma4_tp.cpython-312.pyc`
- `kindi/gemma4.py`
- `kindi/gemma4_cache.py`
- `kindi/gemma4_chat.py`
- `kindi/gemma4_tokenizer.py`
- `kindi/gemma4_tools.py`
- `kindi/gemma4_tp.py`

### Lightning backend (4)
- `kindi/__pycache__/lightning_chat.cpython-312.pyc`
- `kindi/__pycache__/lightning_tokenizer.cpython-312.pyc`
- `kindi/lightning_chat.py`
- `kindi/lightning_tokenizer.py`

### MoE (3)
- `kindi/moe.py`
- `kindi/moeconv.py`
- `kindi/moeplan.py`

### Nanbeige backend (2)
- `kindi/__pycache__/nanbeige_chat.cpython-312.pyc`
- `kindi/nanbeige_chat.py`

### Other Python (51)
- `kindi/__pycache__/__init__.cpython-312.pyc`
- `kindi/__pycache__/__main__.cpython-312.pyc`
- `kindi/__pycache__/archs.cpython-312.pyc`
- `kindi/__pycache__/autotune.cpython-312.pyc`
- `kindi/__pycache__/bench.cpython-312.pyc`
- `kindi/__pycache__/benchspec.cpython-312.pyc`
- `kindi/__pycache__/cache.cpython-312.pyc`
- `kindi/__pycache__/catalog.cpython-312.pyc`
- `kindi/__pycache__/cbuild.cpython-312.pyc`
- `kindi/__pycache__/chat.cpython-312.pyc`
- `kindi/__pycache__/chunk.cpython-312.pyc`
- `kindi/__pycache__/chunk1.cpython-312.pyc`
- `kindi/__pycache__/cluster.cpython-312.pyc`
- `kindi/__pycache__/config.cpython-312.pyc`
- `kindi/__pycache__/container.cpython-312.pyc`
- `kindi/__pycache__/convert.cpython-312.pyc`
- `kindi/__pycache__/cpu.cpython-312.pyc`
- `kindi/__pycache__/drift.cpython-312.pyc`
- `kindi/__pycache__/dspine.cpython-312.pyc`
- `kindi/__pycache__/engine.cpython-312.pyc`
- `kindi/__pycache__/gguf.cpython-312.pyc`
- `kindi/__pycache__/gpudrv.cpython-312.pyc`
- `kindi/__pycache__/gsq.cpython-312.pyc`
- `kindi/__pycache__/hostram.cpython-312.pyc`
- `kindi/__pycache__/layout.cpython-312.pyc`
- `kindi/__pycache__/lookup.cpython-312.pyc`
- `kindi/__pycache__/moe.cpython-312.pyc`
- `kindi/__pycache__/moe_cpu.cpython-312.pyc`
- `kindi/__pycache__/moeconv.cpython-312.pyc`
- `kindi/__pycache__/moeplan.cpython-312.pyc`
- `kindi/__pycache__/mtp.cpython-312.pyc`
- `kindi/__pycache__/packio.cpython-312.pyc`
- `kindi/__pycache__/ptload.cpython-312.pyc`
- `kindi/__pycache__/quant.cpython-312.pyc`
- `kindi/__pycache__/rco.cpython-312.pyc`
- `kindi/__pycache__/recipes.cpython-312.pyc`
- `kindi/__pycache__/refit.cpython-312.pyc`
- `kindi/__pycache__/rope.cpython-312.pyc`
- `kindi/__pycache__/sampling.cpython-312.pyc`
- `kindi/__pycache__/sched.cpython-312.pyc`
- `kindi/__pycache__/server.cpython-312.pyc`
- `kindi/__pycache__/spec.cpython-312.pyc`
- `kindi/__pycache__/speccheck.cpython-312.pyc`
- `kindi/__pycache__/spm.cpython-312.pyc`
- `kindi/__pycache__/synthpack.cpython-312.pyc`
- `kindi/__pycache__/tc.cpython-312.pyc`
- `kindi/__pycache__/tiers.cpython-312.pyc`
- `kindi/__pycache__/tokenizer.cpython-312.pyc`
- `kindi/__pycache__/tp.cpython-312.pyc`
- `kindi/__pycache__/verify.cpython-312.pyc`
- `kindi/COMMIT`

### Package/entry (2)
- `kindi/__init__.py`
- `kindi/__main__.py`

### Serving/runtime/support (16)
- `kindi/autotune.py`
- `kindi/bench.py`
- `kindi/cache.py`
- `kindi/cbuild.py`
- `kindi/chat.py`
- `kindi/cluster.py`
- `kindi/config.py`
- `kindi/container.py`
- `kindi/drift.py`
- `kindi/sampling.py`
- `kindi/sched.py`
- `kindi/server.py`
- `kindi/synthpack.py`
- `kindi/tiers.py`
- `kindi/tokenizer.py`
- `kindi/verify.py`

### Speculative/decoding (7)
- `kindi/benchspec.py`
- `kindi/dspine.py`
- `kindi/lookup.py`
- `kindi/mtp.py`
- `kindi/spec.py`
- `kindi/speccheck.py`
- `kindi/spm.py`

## Component notes (merge/optimization)
- **kindi/cpu.py, kindi/kcpu.c, kindi/moe_cpu.***: CPU decode/paging/MoE CPU paths; primary Intel AVX2 perf surface. Keep Python orchestration + C kernels; optimize kernels in C (SIMD, paging, memcpy/layout) behind measured gates. Rust only for isolated helpers with C ABI, not a replacement.
- **kindi/spec.py, kindi/cache.py, kindi/lookup.py, kindi/mtp.py, kindi/dspine.py, kindi/benchspec.py, tools/specbench/***: Speculative decode & cache — correctness-critical (token-identical). Prefer incremental Python/CUDA changes behind flags; do not rewrite wholesale. C/CUDA for kernel hot spots only when measured.
- **kindi/engine.py, kindi/tp.py, kindi/chunk*.py/cu, kindi/tc*.py/cu, kindi/gpudrv.py**: GPU engine & tensor-core/chunk paths — upstream-divergent and fork-sensitive; KEEP/ADAPT per-hunk. Kernels stay CUDA/C++; Python control flow stays Python unless isolated.
- **kindi/convert.py, kindi/gguf.py, kindi/packio.py, kindi/quant.py, kindi/refit.py, kindi/gsq.py, kindi/rco.py, kindi/moeconv.py**: Conversion/pack/quant pipeline — fork correctness & research-critical. Keep Python; hot loops may move to C extensions only with byte-for-byte/paired-gate parity.
- **kindi/server.py, kindi/chat.py, kindi/sampling.py, kindi/tokenizer.py, kindi/config.py**: API/serving/tokenization/sampling — integration-heavy, upstream-coupled. Keep Python; refactor for clarity/mergeability, not language rewrite.
- **kindi/moe.py, kindi/moeplan.py, tools/expert_merge/***: MoE check vs planner vs prune/merge research. Preserve fork `moe-check` semantics; keep planner additive; tools remain Python for reproducible gates.
- **tools/selftest.py, tools/prepost/*, tools/funcscreen/*, tools/astvalid/*, tools/nll.py, tools/kl.py**: Gates and measurement — must remain reproducible and easy to audit; keep Python.
- **tools/autoresearch_status/*, tools/phase0_***: Planning/triage automation — Python/scripts fine; no C/Rust value.
- **docs/*, root *.md, AGENTS.md, masterplan.md, TODO.md, DOING.md**: Knowledge, contracts, plans — keep markdown; update to reflect reality and merge strategy.

## tools/ (full list)
### tools/(root) (13)
- `tools/__init__.py` — Python — default keep; see component notes
- `tools/autoresearch_eval.py` — Python — default keep; see component notes
- `tools/bench.py` — Python — default keep; see component notes
- `tools/DONE.md` — Docs — keep markdown
- `tools/kl.py` — Python — default keep; see component notes
- `tools/lookup_probe.py` — Python — default keep; see component notes
- `tools/nll.py` — Python — default keep; see component notes
- `tools/paged_cost.py` — Python — default keep; see component notes
- `tools/phase0_capture.py` — Python — default keep; see component notes
- `tools/phase0_hunk_inventory.py` — Python — default keep; see component notes
- `tools/progressive_prune.py` — Python — default keep; see component notes
- `tools/qwen_layer0_pack.py` — Python — default keep; see component notes
- `tools/selftest.py` — Test/gate — keep Python

### tools/__pycache__ (12)
- `tools/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/autoresearch_eval.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/bench.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/kl.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/lookup_probe.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/nll.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/paged_cost.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/phase0_capture.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/phase0_hunk_inventory.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/progressive_prune.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/qwen_layer0_pack.cpython-312.pyc` — Python — default keep; see component notes
- `tools/__pycache__/selftest.cpython-312.pyc` — Test/gate — keep Python

### tools/astvalid (44)
- `tools/astvalid/__init__.py` — Python — default keep; see component notes
- `tools/astvalid/__main__.py` — Python — default keep; see component notes
- `tools/astvalid/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/astvalid/__pycache__/__main__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/astvalid/__pycache__/facts.cpython-312.pyc` — Python — default keep; see component notes
- `tools/astvalid/__pycache__/graph.cpython-312.pyc` — Python — default keep; see component notes
- `tools/astvalid/__pycache__/pyright.cpython-312.pyc` — Python — default keep; see component notes
- `tools/astvalid/__pycache__/score.cpython-312.pyc` — Python — default keep; see component notes
- `tools/astvalid/__pycache__/tri.cpython-312.pyc` — Python — default keep; see component notes
- `tools/astvalid/__pycache__/unionfind.cpython-312.pyc` — Python — default keep; see component notes
- `tools/astvalid/__pycache__/validity.cpython-312.pyc` — Python — default keep; see component notes
- `tools/astvalid/cases/c01_rebind_literal.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c02_alias_chain.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c03_annotation_vs_literal.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c04_same_type_rebind.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c05_param_then_int.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c06_attribute_alias.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c07_tuple_unpack.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c08_clean_tuple.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c09_isinstance_agree.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c10_isinstance_conflict.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c11_pyright_only.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c12_for_loop_clean.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c13_conditional_int.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c14_subscript_conflict.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c15_optional_none.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c16_method_chain.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c17_bool_then_int.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c18_int_then_float.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c19_same_name_two_scopes.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c20_unrelated_pyright_error.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c21_alias_annotation.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c22_pyright_through_alias.py` — Python — default keep; see component notes
- `tools/astvalid/cases/c23_normalise_after_guard.py` — Python — default keep; see component notes
- `tools/astvalid/cases/labels.json` — Python — default keep; see component notes
- `tools/astvalid/cases/pyright-report.json` — Python — default keep; see component notes
- `tools/astvalid/facts.py` — Python — default keep; see component notes
- `tools/astvalid/graph.py` — Python — default keep; see component notes
- `tools/astvalid/pyright.py` — Python — default keep; see component notes
- `tools/astvalid/README.md` — Docs — keep markdown
- `tools/astvalid/score.py` — Python — default keep; see component notes
- `tools/astvalid/tri.py` — Python — default keep; see component notes
- `tools/astvalid/unionfind.py` — Python — default keep; see component notes
- `tools/astvalid/validity.py` — Python — default keep; see component notes

### tools/autoresearch_status (4)
- `tools/autoresearch_status/EXP-001-gateway-smoke.json` — Python — default keep; see component notes
- `tools/autoresearch_status/experiments/EXP-001-gateway-smoke/contract.json` — Python — default keep; see component notes
- `tools/autoresearch_status/experiments/EXP-001-gateway-smoke/research.md` — Docs — keep markdown
- `tools/autoresearch_status/workspace-gateway-smoke.json` — Python — default keep; see component notes

### tools/awp_ridge (3)
- `tools/awp_ridge/__pycache__/probe.cpython-312.pyc` — Python — default keep; see component notes
- `tools/awp_ridge/catq_probe.py` — Python — default keep; see component notes
- `tools/awp_ridge/probe.py` — Python — default keep; see component notes

### tools/bitnet_gemm (24)
- `tools/bitnet_gemm/__init__.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_gemm/__pycache__/cluster_budget.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_gemm/__pycache__/kernel.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_gemm/__pycache__/libcompare.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_gemm/__pycache__/packing.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_gemm/__pycache__/prefetch_budget.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_gemm/__pycache__/reference.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_gemm/__pycache__/stream_probe.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_gemm/__pycache__/test_bitnet.cpython-312.pyc` — Test/gate — keep Python
- `tools/bitnet_gemm/__pycache__/tmac.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_gemm/batch_stream.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/cluster_budget.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/copytest.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/kernel.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/libcompare.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/packing.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/prefetch_budget.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/README.md` — Docs — keep markdown
- `tools/bitnet_gemm/reference.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/stream_probe.py` — Python — default keep; see component notes
- `tools/bitnet_gemm/test_bitnet.py` — Test/gate — keep Python
- `tools/bitnet_gemm/tmac.cpp` — Python — default keep; see component notes
- `tools/bitnet_gemm/tmac.py` — Python — default keep; see component notes

### tools/bitnet_qat (3)
- `tools/bitnet_qat/__pycache__/model.cpython-312.pyc` — Python — default keep; see component notes
- `tools/bitnet_qat/model.py` — Python — default keep; see component notes
- `tools/bitnet_qat/smoke.py` — Python — default keep; see component notes

### tools/datahub (15)
- `tools/datahub/__init__.py` — Python — default keep; see component notes
- `tools/datahub/__main__.py` — Python — default keep; see component notes
- `tools/datahub/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/datahub/__pycache__/__main__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/datahub/__pycache__/coverage.cpython-312.pyc` — Python — default keep; see component notes
- `tools/datahub/__pycache__/gate.cpython-312.pyc` — Python — default keep; see component notes
- `tools/datahub/__pycache__/selftest.cpython-312.pyc` — Test/gate — keep Python
- `tools/datahub/__pycache__/shard.cpython-312.pyc` — Python — default keep; see component notes
- `tools/datahub/__pycache__/text.cpython-312.pyc` — Python — default keep; see component notes
- `tools/datahub/coverage.py` — Python — default keep; see component notes
- `tools/datahub/gate.py` — Python — default keep; see component notes
- `tools/datahub/README.md` — Docs — keep markdown
- `tools/datahub/selftest.py` — Test/gate — keep Python
- `tools/datahub/shard.py` — Python — default keep; see component notes
- `tools/datahub/text.py` — Python — default keep; see component notes

### tools/exodus (11)
- `tools/exodus/__init__.py` — Python — default keep; see component notes
- `tools/exodus/__main__.py` — Python — default keep; see component notes
- `tools/exodus/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/exodus/__pycache__/__main__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/exodus/__pycache__/heads.cpython-312.pyc` — Python — default keep; see component notes
- `tools/exodus/__pycache__/rotate.cpython-312.pyc` — Python — default keep; see component notes
- `tools/exodus/__pycache__/router.cpython-312.pyc` — Python — default keep; see component notes
- `tools/exodus/heads.py` — Python — default keep; see component notes
- `tools/exodus/README.md` — Docs — keep markdown
- `tools/exodus/rotate.py` — Python — default keep; see component notes
- `tools/exodus/router.py` — Python — default keep; see component notes

### tools/expert_merge (28)
- `tools/expert_merge/__pycache__/docbatch.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/fetch.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/ggufmoe.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/merge.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/mergepack.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/moe.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/permtest.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/prune.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/prunegate.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/residual.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/routerfit.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/routes.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/__pycache__/superex.cpython-312.pyc` — Python — default keep; see component notes
- `tools/expert_merge/docbatch.py` — Python — default keep; see component notes
- `tools/expert_merge/fetch.py` — Python — default keep; see component notes
- `tools/expert_merge/ggufmoe.py` — Python — default keep; see component notes
- `tools/expert_merge/merge.py` — Python — default keep; see component notes
- `tools/expert_merge/mergepack.py` — Python — default keep; see component notes
- `tools/expert_merge/moe.py` — Python — default keep; see component notes
- `tools/expert_merge/permtest.py` — Python — default keep; see component notes
- `tools/expert_merge/prune.py` — Python — default keep; see component notes
- `tools/expert_merge/prunegate.py` — Python — default keep; see component notes
- `tools/expert_merge/README.md` — Docs — keep markdown
- `tools/expert_merge/real.py` — Python — default keep; see component notes
- `tools/expert_merge/residual.py` — Python — default keep; see component notes
- `tools/expert_merge/routerfit.py` — Python — default keep; see component notes
- `tools/expert_merge/routes.py` — Python — default keep; see component notes
- `tools/expert_merge/superex.py` — Python — default keep; see component notes

### tools/fingerprint (11)
- `tools/fingerprint/__init__.py` — Python — default keep; see component notes
- `tools/fingerprint/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/fingerprint/__pycache__/cell.cpython-312.pyc` — Python — default keep; see component notes
- `tools/fingerprint/__pycache__/index.cpython-312.pyc` — Python — default keep; see component notes
- `tools/fingerprint/__pycache__/probe.cpython-312.pyc` — Python — default keep; see component notes
- `tools/fingerprint/__pycache__/router.cpython-312.pyc` — Python — default keep; see component notes
- `tools/fingerprint/cell.py` — Python — default keep; see component notes
- `tools/fingerprint/index.py` — Python — default keep; see component notes
- `tools/fingerprint/probe.py` — Python — default keep; see component notes
- `tools/fingerprint/README.md` — Docs — keep markdown
- `tools/fingerprint/router.py` — Python — default keep; see component notes

### tools/funcscreen (9)
- `tools/funcscreen/__init__.py` — Python — default keep; see component notes
- `tools/funcscreen/__main__.py` — Python — default keep; see component notes
- `tools/funcscreen/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/funcscreen/__pycache__/__main__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/funcscreen/__pycache__/prompts.cpython-312.pyc` — Python — default keep; see component notes
- `tools/funcscreen/__pycache__/score.cpython-312.pyc` — Python — default keep; see component notes
- `tools/funcscreen/prompts.py` — Python — default keep; see component notes
- `tools/funcscreen/README.md` — Docs — keep markdown
- `tools/funcscreen/score.py` — Python — default keep; see component notes

### tools/kvq (10)
- `tools/kvq/__init__.py` — Python — default keep; see component notes
- `tools/kvq/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/kvq/__pycache__/capture.cpython-312.pyc` — Python — default keep; see component notes
- `tools/kvq/__pycache__/measure.cpython-312.pyc` — Python — default keep; see component notes
- `tools/kvq/__pycache__/prompts.cpython-312.pyc` — Python — default keep; see component notes
- `tools/kvq/__pycache__/sweep.cpython-312.pyc` — Python — default keep; see component notes
- `tools/kvq/capture.py` — Python — default keep; see component notes
- `tools/kvq/measure.py` — Python — default keep; see component notes
- `tools/kvq/prompts.py` — Python — default keep; see component notes
- `tools/kvq/sweep.py` — Python — default keep; see component notes

### tools/minion_lab (4)
- `tools/minion_lab/__init__.py` — Python — default keep; see component notes
- `tools/minion_lab/__main__.py` — Python — default keep; see component notes
- `tools/minion_lab/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/minion_lab/__pycache__/__main__.cpython-312.pyc` — Python — default keep; see component notes

### tools/moe_loop (10)
- `tools/moe_loop/__init__.py` — Python — default keep; see component notes
- `tools/moe_loop/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/moe_loop/__pycache__/halt.cpython-312.pyc` — Python — default keep; see component notes
- `tools/moe_loop/__pycache__/layers.cpython-312.pyc` — Python — default keep; see component notes
- `tools/moe_loop/__pycache__/test_moe_loop.cpython-312.pyc` — Test/gate — keep Python
- `tools/moe_loop/halt.py` — Python — default keep; see component notes
- `tools/moe_loop/layers.py` — Python — default keep; see component notes
- `tools/moe_loop/probe.py` — Python — default keep; see component notes
- `tools/moe_loop/README.md` — Docs — keep markdown
- `tools/moe_loop/test_moe_loop.py` — Test/gate — keep Python

### tools/moe_requant (4)
- `tools/moe_requant/__init__.py` — Python — default keep; see component notes
- `tools/moe_requant/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/moe_requant/__pycache__/probe.cpython-312.pyc` — Python — default keep; see component notes
- `tools/moe_requant/probe.py` — Python — default keep; see component notes

### tools/prepost (23)
- `tools/prepost/__init__.py` — Python — default keep; see component notes
- `tools/prepost/__main__.py` — Python — default keep; see component notes
- `tools/prepost/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/prepost/__pycache__/__main__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/prepost/__pycache__/bonsai_preamble.cpython-312.pyc` — Python — default keep; see component notes
- `tools/prepost/__pycache__/dataset.cpython-312.pyc` — Python — default keep; see component notes
- `tools/prepost/__pycache__/helpers.cpython-312.pyc` — Python — default keep; see component notes
- `tools/prepost/__pycache__/import_chatml.cpython-312.pyc` — Python — default keep; see component notes
- `tools/prepost/__pycache__/run.cpython-312.pyc` — Python — default keep; see component notes
- `tools/prepost/__pycache__/run_impl.cpython-312.pyc` — Python — default keep; see component notes
- `tools/prepost/__pycache__/score.cpython-312.pyc` — Python — default keep; see component notes
- `tools/prepost/_scratch_score_probe.py` — Python — default keep; see component notes
- `tools/prepost/bonsai_preamble.py` — Python — default keep; see component notes
- `tools/prepost/dataset.py` — Python — default keep; see component notes
- `tools/prepost/helpers.py` — Python — default keep; see component notes
- `tools/prepost/import_chatml.py` — Python — default keep; see component notes
- `tools/prepost/README.md` — Docs — keep markdown
- `tools/prepost/run.py` — Python — default keep; see component notes
- `tools/prepost/run_impl.py` — Python — default keep; see component notes
- `tools/prepost/score.py` — Python — default keep; see component notes
- `tools/prepost/score_check.py` — Python — default keep; see component notes
- `tools/prepost/score_check_arm.py` — Python — default keep; see component notes
- `tools/prepost/score_check_extract.py` — Python — default keep; see component notes

### tools/rotq (4)
- `tools/rotq/__init__.py` — Python — default keep; see component notes
- `tools/rotq/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/rotq/__pycache__/probe.cpython-312.pyc` — Python — default keep; see component notes
- `tools/rotq/probe.py` — Python — default keep; see component notes

### tools/specbench (13)
- `tools/specbench/__init__.py` — Python — default keep; see component notes
- `tools/specbench/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/specbench/__pycache__/accept.cpython-312.pyc` — Python — default keep; see component notes
- `tools/specbench/__pycache__/gate.cpython-312.pyc` — Python — default keep; see component notes
- `tools/specbench/__pycache__/probe.cpython-312.pyc` — Python — default keep; see component notes
- `tools/specbench/accept.py` — Python — default keep; see component notes
- `tools/specbench/corpora/edit_pycode.txt` — Python — default keep; see component notes
- `tools/specbench/corpora/edit_reemit_pycode.txt` — Python — default keep; see component notes
- `tools/specbench/corpora/edit_trace_pycode.txt` — Python — default keep; see component notes
- `tools/specbench/corpora/repeat_pycode.txt` — Python — default keep; see component notes
- `tools/specbench/gate.py` — Python — default keep; see component notes
- `tools/specbench/mine.py` — Python — default keep; see component notes
- `tools/specbench/probe.py` — Python — default keep; see component notes

### tools/vlut (4)
- `tools/vlut/__init__.py` — Python — default keep; see component notes
- `tools/vlut/__pycache__/__init__.cpython-312.pyc` — Python — default keep; see component notes
- `tools/vlut/__pycache__/measure.cpython-312.pyc` — Python — default keep; see component notes
- `tools/vlut/measure.py` — Python — default keep; see component notes

## docs/ (full list, grouped)
### docs/(root) (47)
- `docs/ACCELERATORS-2026.md`
- `docs/ADVANCED-EXPERIMENTS-2026.md`
- `docs/AGENTS.md`
- `docs/AMD.md`
- `docs/AUTORESEARCH-LAB-2026.md`
- `docs/BENCHMARKS.md`
- `docs/CARDS.md`
- `docs/CONFIGURATION.md`
- `docs/CPU-PERF-2026.md`
- `docs/DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md`
- `docs/DOCKER.md`
- `docs/env-and-dataset-findings-2026-11-15.md`
- `docs/EXPERT-MERGE.md`
- `docs/EXPERT-PRUNE.md`
- `docs/HOW-IT-WORKS.md`
- `docs/IMPORT-CATALOG.md`
- `docs/INSTALL.md`
- `docs/INT4-MARLIN.md`
- `docs/MERGE-AND-REFACTOR-STRATEGY.md`
- `docs/ONPOLICY-DATASETS-2026-11-14.md`
- `docs/PACK-ZOO.md`
- `docs/phase0-execution-status-2026-11-15.md`
- `docs/phase0-execution-status.md`
- `docs/phase0-triage-and-experiment-plan-2026-11-15.md`
- `docs/phase0-upstream-diff.txt`
- `docs/PLAN-CONTINUATION-2026-11-12.md`
- `docs/PROMPT-CACHE.md`
- `docs/QAT-CONVERSION.md`
- `docs/RECIPES.md`
- `docs/REVERSE-ENGINEERING-RUNNERS.md`
- `docs/ROUTING-FINGERPRINT.md`
- `docs/SPEC-COMPRESSION-CE-2026-11-14.md`
- `docs/SPEC-RESEARCH-2026-11-13.md`
- `docs/TERNARY-LUT-AND-PAGING-2026.md`
- `docs/TERNARY-OPTIMIZATION-MATRIX.md`
- `docs/TESTING.md`
- `docs/TROUBLESHOOTING.md`
- `docs/upstream-0.6-core-reconcile-plan.md`
- `docs/upstream-0.6-hunk-findings-batch1.md`
- `docs/upstream-0.6-hunk-inventory.md`
- `docs/UPSTREAM-0.6-INTEGRATION-PLAN.md`
- `docs/upstream-0.6-name-status.txt`
- `docs/upstream-0.6-progress-2026-11-14-continued.md`
- `docs/upstream-0.6-progress-2026-11-15-continued.md`
- `docs/upstream-0.6-stat.txt`
- `docs/upstream-0.6-triage-filelevel.md`
- `docs/upstream-0.6-triage.md`

### docs/cla (1)
- `docs/cla/1.0.md`

### docs/upstream-hunks (296)
- `docs/upstream-hunks/all/AGENTS.md.diff`
- `docs/upstream-hunks/all/CHANGELOG.md.diff`
- `docs/upstream-hunks/all/docker_Dockerfile.diff`
- `docs/upstream-hunks/all/docker_Dockerfile.rocm.diff`
- `docs/upstream-hunks/all/docker_Dockerfile.rocm7.diff`
- `docs/upstream-hunks/all/docs_ACCELERATORS-2026.md.diff`
- `docs/upstream-hunks/all/docs_AMD.md.diff`
- `docs/upstream-hunks/all/docs_BENCHMARKS.md.diff`
- `docs/upstream-hunks/all/docs_CARDS.md.diff`
- `docs/upstream-hunks/all/docs_CONFIGURATION.md.diff`
- `docs/upstream-hunks/all/docs_CONTAINERS.md.diff`
- `docs/upstream-hunks/all/docs_CPU-PERF-2026.md.diff`
- `docs/upstream-hunks/all/docs_DATASET-REQUEST-SPEC-STEERDISTILL-2026-11-14.md.diff`
- `docs/upstream-hunks/all/docs_DEEPSEEK.md.diff`
- `docs/upstream-hunks/all/docs_dev_LIGHTNING-CLEANROOM.md.diff`
- `docs/upstream-hunks/all/docs_DOCKER.md.diff`
- `docs/upstream-hunks/all/docs_DSPINE.md.diff`
- `docs/upstream-hunks/all/docs_EXPERT-MERGE.md.diff`
- `docs/upstream-hunks/all/docs_EXPERT-PRUNE.md.diff`
- `docs/upstream-hunks/all/docs_IMPORT-CATALOG.md.diff`
- `docs/upstream-hunks/all/docs_INSTALL.md.diff`
- `docs/upstream-hunks/all/docs_INT4-MARLIN.md.diff`
- `docs/upstream-hunks/all/docs_MTP.md.diff`
- `docs/upstream-hunks/all/docs_ONPOLICY-DATASETS-2026-11-14.md.diff`
- `docs/upstream-hunks/all/docs_PACK-ZOO.md.diff`
- `docs/upstream-hunks/all/docs_PLAN-CONTINUATION-2026-11-12.md.diff`
- `docs/upstream-hunks/all/docs_QAT-CONVERSION.md.diff`
- `docs/upstream-hunks/all/docs_RECIPES.md.diff`
- `docs/upstream-hunks/all/docs_ROUTING-FINGERPRINT.md.diff`
- `docs/upstream-hunks/all/docs_SPEC-RESEARCH-2026-11-13.md.diff`
- `docs/upstream-hunks/all/docs_TERNARY-LUT-AND-PAGING-2026.md.diff`
- `docs/upstream-hunks/all/docs_TERNARY-OPTIMIZATION-MATRIX.md.diff`
- `docs/upstream-hunks/all/docs_TESTING.md.diff`
- `docs/upstream-hunks/all/docs_TROUBLESHOOTING.md.diff`
- `docs/upstream-hunks/all/docs_WINDOWS.md.diff`
- `docs/upstream-hunks/all/install.sh.diff`
- `docs/upstream-hunks/all/kindi___init__.py.diff`
- `docs/upstream-hunks/all/kindi___main__.py.diff`
- `docs/upstream-hunks/all/kindi_archs.py.diff`
- `docs/upstream-hunks/all/kindi_autotune.py.diff`
- `docs/upstream-hunks/all/kindi_bench.py.diff`
- `docs/upstream-hunks/all/kindi_benchspec.py.diff`
- `docs/upstream-hunks/all/kindi_cache.py.diff`
- `docs/upstream-hunks/all/kindi_catalog.py.diff`
- `docs/upstream-hunks/all/kindi_cbuild.py.diff`
- `docs/upstream-hunks/all/kindi_chunk.py.diff`
- `docs/upstream-hunks/all/kindi_chunk1.py.diff`
- `docs/upstream-hunks/all/kindi_cluster.py.diff`
- `docs/upstream-hunks/all/kindi_config.py.diff`
- `docs/upstream-hunks/all/kindi_container.py.diff`
- `docs/upstream-hunks/all/kindi_convert.py.diff`
- `docs/upstream-hunks/all/kindi_cpu.py.diff`
- `docs/upstream-hunks/all/kindi_drift.py.diff`
- `docs/upstream-hunks/all/kindi_dspine.cu.diff`
- `docs/upstream-hunks/all/kindi_dspine.py.diff`
- `docs/upstream-hunks/all/kindi_dsv41.py.diff`
- `docs/upstream-hunks/all/kindi_dsv41_cpu.c.diff`
- `docs/upstream-hunks/all/kindi_dsv41_dspark.py.diff`
- `docs/upstream-hunks/all/kindi_dsv41_gpu.cu.diff`
- `docs/upstream-hunks/all/kindi_dsv41_gpu2.cu.diff`
- `docs/upstream-hunks/all/kindi_dsv41_gpu_fwd.cuh.diff`
- `docs/upstream-hunks/all/kindi_dsv41_server.py.diff`
- `docs/upstream-hunks/all/kindi_dsv41_tokenizer.py.diff`
- `docs/upstream-hunks/all/kindi_engine.py.diff`
- `docs/upstream-hunks/all/kindi_f16p.cu.diff`
- `docs/upstream-hunks/all/kindi_gemma4.cu.diff`
- `docs/upstream-hunks/all/kindi_gemma4_chat.py.diff`
- `docs/upstream-hunks/all/kindi_gguf.py.diff`
- `docs/upstream-hunks/all/kindi_gsq.py.diff`
- `docs/upstream-hunks/all/kindi_hostram.py.diff`
- `docs/upstream-hunks/all/kindi_kcpu.c.diff`
- `docs/upstream-hunks/all/kindi_kindi.cu.diff`
- `docs/upstream-hunks/all/kindi_layout.py.diff`
- `docs/upstream-hunks/all/kindi_lightning-experts.json.diff`
- `docs/upstream-hunks/all/kindi_lightning.cu.diff`
- `docs/upstream-hunks/all/kindi_lightning.py.diff`
- `docs/upstream-hunks/all/kindi_lightning_chat.py.diff`
- `docs/upstream-hunks/all/kindi_lightning_cli.py.diff`
- `docs/upstream-hunks/all/kindi_lightning_gen.py.diff`
- `docs/upstream-hunks/all/kindi_lightning_k35.cu.diff`
- `docs/upstream-hunks/all/kindi_lightning_tc.cu.diff`
- `docs/upstream-hunks/all/kindi_lightning_tokenizer.py.diff`
- `docs/upstream-hunks/all/kindi_lookup.py.diff`
- `docs/upstream-hunks/all/kindi_moe.py.diff`
- `docs/upstream-hunks/all/kindi_moe_cpu.c.diff`
- `docs/upstream-hunks/all/kindi_moe_cpu.py.diff`
- `docs/upstream-hunks/all/kindi_moeconv.py.diff`
- `docs/upstream-hunks/all/kindi_mtp.py.diff`
- `docs/upstream-hunks/all/kindi_mtp_heads.json.diff`
- `docs/upstream-hunks/all/kindi_nanbeige.py.diff`
- `docs/upstream-hunks/all/kindi_nanbeige_chat.py.diff`
- `docs/upstream-hunks/all/kindi_nanbeige_cli.py.diff`
- `docs/upstream-hunks/all/kindi_nanbeige_cpu.py.diff`
- `docs/upstream-hunks/all/kindi_nanbeige_gen.py.diff`
- `docs/upstream-hunks/all/kindi_nbq.cu.diff`
- `docs/upstream-hunks/all/kindi_nbq_cpu.c.diff`
- `docs/upstream-hunks/all/kindi_nbq_fa.cu.diff`
- `docs/upstream-hunks/all/kindi_nbq_grids.h.diff`
- `docs/upstream-hunks/all/kindi_nbq_k35.cu.diff`
- `docs/upstream-hunks/all/kindi_nbq_mm.cu.diff`
- `docs/upstream-hunks/all/kindi_nbq_mtp.cu.diff`
- `docs/upstream-hunks/all/kindi_nbq_mvn.cu.diff`
- `docs/upstream-hunks/all/kindi_nbq_q8kv.cu.diff`
- `docs/upstream-hunks/all/kindi_nbq_tcv.cu.diff`
- `docs/upstream-hunks/all/kindi_packio.py.diff`
- `docs/upstream-hunks/all/kindi_ptload.py.diff`
- `docs/upstream-hunks/all/kindi_quant.py.diff`
- `docs/upstream-hunks/all/kindi_rco.py.diff`
- `docs/upstream-hunks/all/kindi_recipes.py.diff`
- `docs/upstream-hunks/all/kindi_reference-27b.json.diff`
- `docs/upstream-hunks/all/kindi_reference-4b.json.diff`
- `docs/upstream-hunks/all/kindi_reference-nanbeige-33b-9d4f18e8-q8_0.json.diff`
- `docs/upstream-hunks/all/kindi_reference-nanbeige-33b.json.diff`
- `docs/upstream-hunks/all/kindi_reference-nemotron-lightning-30b.json.diff`
- `docs/upstream-hunks/all/kindi_refit.py.diff`
- `docs/upstream-hunks/all/kindi_rope.py.diff`
- `docs/upstream-hunks/all/kindi_sampling.py.diff`
- `docs/upstream-hunks/all/kindi_sched.py.diff`
- `docs/upstream-hunks/all/kindi_server.py.diff`
- `docs/upstream-hunks/all/kindi_spec.cu.diff`
- `docs/upstream-hunks/all/kindi_spec.py.diff`
- `docs/upstream-hunks/all/kindi_speccheck.py.diff`
- `docs/upstream-hunks/all/kindi_spm.py.diff`
- `docs/upstream-hunks/all/kindi_synthpack.py.diff`
- `docs/upstream-hunks/all/kindi_tc.cu.diff`
- `docs/upstream-hunks/all/kindi_tc.py.diff`
- `docs/upstream-hunks/all/kindi_tcf.cu.diff`
- `docs/upstream-hunks/all/kindi_tcl.cu.diff`
- `docs/upstream-hunks/all/kindi_tcp.cu.diff`
- `docs/upstream-hunks/all/kindi_tiers.py.diff`
- `docs/upstream-hunks/all/kindi_tokenizer.py.diff`
- `docs/upstream-hunks/all/kindi_tp.py.diff`
- `docs/upstream-hunks/all/kindi_verify.py.diff`
- `docs/upstream-hunks/all/masterplan.md.diff`
- `docs/upstream-hunks/all/README.md.diff`
- `docs/upstream-hunks/all/scripts_ingot-measure.sh.diff`
- `docs/upstream-hunks/all/scripts_ingot-watch.sh.diff`
- `docs/upstream-hunks/all/scripts_kl-27b.sh.diff`
- `docs/upstream-hunks/all/scripts_rope-longctx.py.diff`
- `docs/upstream-hunks/all/scripts_scale-profile.py.diff`
- `docs/upstream-hunks/all/tools___init__.py.diff`
- `docs/upstream-hunks/all/tools_astvalid___init__.py.diff`
- `docs/upstream-hunks/all/tools_astvalid___main__.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c01_rebind_literal.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c02_alias_chain.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c03_annotation_vs_literal.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c04_same_type_rebind.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c05_param_then_int.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c06_attribute_alias.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c07_tuple_unpack.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c08_clean_tuple.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c09_isinstance_agree.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c10_isinstance_conflict.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c11_pyright_only.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c12_for_loop_clean.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c13_conditional_int.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c14_subscript_conflict.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c15_optional_none.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c16_method_chain.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c17_bool_then_int.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c18_int_then_float.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c19_same_name_two_scopes.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c20_unrelated_pyright_error.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c21_alias_annotation.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c22_pyright_through_alias.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_c23_normalise_after_guard.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_labels.json.diff`
- `docs/upstream-hunks/all/tools_astvalid_cases_pyright-report.json.diff`
- `docs/upstream-hunks/all/tools_astvalid_facts.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_graph.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_pyright.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_README.md.diff`
- `docs/upstream-hunks/all/tools_astvalid_score.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_tri.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_unionfind.py.diff`
- `docs/upstream-hunks/all/tools_astvalid_validity.py.diff`
- `docs/upstream-hunks/all/tools_autoresearch_eval.py.diff`
- `docs/upstream-hunks/all/tools_awp_ridge_catq_probe.py.diff`
- `docs/upstream-hunks/all/tools_awp_ridge_probe.py.diff`
- `docs/upstream-hunks/all/tools_bench.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm___init__.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_batch_stream.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_cluster_budget.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_copytest.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_kernel.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_libcompare.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_packing.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_prefetch_budget.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_README.md.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_reference.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_stream_probe.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_test_bitnet.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_tmac.cpp.diff`
- `docs/upstream-hunks/all/tools_bitnet_gemm_tmac.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_qat_model.py.diff`
- `docs/upstream-hunks/all/tools_bitnet_qat_smoke.py.diff`
- `docs/upstream-hunks/all/tools_bonsai_gaps.py.diff`
- `docs/upstream-hunks/all/tools_datahub___init__.py.diff`
- `docs/upstream-hunks/all/tools_datahub___main__.py.diff`
- `docs/upstream-hunks/all/tools_datahub_coverage.py.diff`
- `docs/upstream-hunks/all/tools_datahub_gate.py.diff`
- `docs/upstream-hunks/all/tools_datahub_README.md.diff`
- `docs/upstream-hunks/all/tools_datahub_selftest.py.diff`
- `docs/upstream-hunks/all/tools_datahub_shard.py.diff`
- `docs/upstream-hunks/all/tools_datahub_text.py.diff`
- `docs/upstream-hunks/all/tools_dsv41_hotplan.py.diff`
- `docs/upstream-hunks/all/tools_exodus___init__.py.diff`
- `docs/upstream-hunks/all/tools_exodus___main__.py.diff`
- `docs/upstream-hunks/all/tools_exodus_heads.py.diff`
- `docs/upstream-hunks/all/tools_exodus_README.md.diff`
- `docs/upstream-hunks/all/tools_exodus_rotate.py.diff`
- `docs/upstream-hunks/all/tools_exodus_router.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_docbatch.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_fetch.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_ggufmoe.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_merge.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_mergepack.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_moe.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_permtest.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_prune.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_prunegate.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_README.md.diff`
- `docs/upstream-hunks/all/tools_expert_merge_real.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_residual.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_routerfit.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_routes.py.diff`
- `docs/upstream-hunks/all/tools_expert_merge_superex.py.diff`
- `docs/upstream-hunks/all/tools_fingerprint___init__.py.diff`
- `docs/upstream-hunks/all/tools_fingerprint_cell.py.diff`
- `docs/upstream-hunks/all/tools_fingerprint_index.py.diff`
- `docs/upstream-hunks/all/tools_fingerprint_probe.py.diff`
- `docs/upstream-hunks/all/tools_fingerprint_README.md.diff`
- `docs/upstream-hunks/all/tools_fingerprint_router.py.diff`
- `docs/upstream-hunks/all/tools_funcscreen___init__.py.diff`
- `docs/upstream-hunks/all/tools_funcscreen___main__.py.diff`
- `docs/upstream-hunks/all/tools_funcscreen_prompts.py.diff`
- `docs/upstream-hunks/all/tools_funcscreen_README.md.diff`
- `docs/upstream-hunks/all/tools_funcscreen_score.py.diff`
- `docs/upstream-hunks/all/tools_install_dsv41.sh.diff`
- `docs/upstream-hunks/all/tools_kl.py.diff`
- `docs/upstream-hunks/all/tools_kvq___init__.py.diff`
- `docs/upstream-hunks/all/tools_kvq_capture.py.diff`
- `docs/upstream-hunks/all/tools_kvq_measure.py.diff`
- `docs/upstream-hunks/all/tools_kvq_prompts.py.diff`
- `docs/upstream-hunks/all/tools_kvq_sweep.py.diff`
- `docs/upstream-hunks/all/tools_moe_loop___init__.py.diff`
- `docs/upstream-hunks/all/tools_moe_loop_halt.py.diff`
- `docs/upstream-hunks/all/tools_moe_loop_layers.py.diff`
- `docs/upstream-hunks/all/tools_moe_loop_probe.py.diff`
- `docs/upstream-hunks/all/tools_moe_loop_README.md.diff`
- `docs/upstream-hunks/all/tools_moe_loop_test_moe_loop.py.diff`
- `docs/upstream-hunks/all/tools_moe_requant___init__.py.diff`
- `docs/upstream-hunks/all/tools_moe_requant_probe.py.diff`
- `docs/upstream-hunks/all/tools_nll.py.diff`
- `docs/upstream-hunks/all/tools_paged_cost.py.diff`
- `docs/upstream-hunks/all/tools_prepost___init__.py.diff`
- `docs/upstream-hunks/all/tools_prepost___main__.py.diff`
- `docs/upstream-hunks/all/tools_prepost_dataset.py.diff`
- `docs/upstream-hunks/all/tools_prepost_helpers.py.diff`
- `docs/upstream-hunks/all/tools_prepost_import_chatml.py.diff`
- `docs/upstream-hunks/all/tools_prepost_README.md.diff`
- `docs/upstream-hunks/all/tools_prepost_run.py.diff`
- `docs/upstream-hunks/all/tools_prepost_run_impl.py.diff`
- `docs/upstream-hunks/all/tools_prepost_score.py.diff`
- `docs/upstream-hunks/all/tools_progressive_prune.py.diff`
- `docs/upstream-hunks/all/tools_qwen_layer0_pack.py.diff`
- `docs/upstream-hunks/all/tools_rotq___init__.py.diff`
- `docs/upstream-hunks/all/tools_rotq_probe.py.diff`
- `docs/upstream-hunks/all/tools_selftest.py.diff`
- `docs/upstream-hunks/all/tools_specbench___init__.py.diff`
- `docs/upstream-hunks/all/tools_specbench_accept.py.diff`
- `docs/upstream-hunks/all/tools_specbench_corpora_edit_pycode.txt.diff`
- `docs/upstream-hunks/all/tools_specbench_corpora_edit_reemit_pycode.txt.diff`
- `docs/upstream-hunks/all/tools_specbench_corpora_repeat_pycode.txt.diff`
- `docs/upstream-hunks/all/tools_specbench_gate.py.diff`
- `docs/upstream-hunks/all/tools_specbench_mine.py.diff`
- `docs/upstream-hunks/all/tools_specbench_probe.py.diff`
- `docs/upstream-hunks/all/tools_vlut___init__.py.diff`
- `docs/upstream-hunks/all/tools_vlut_measure.py.diff`
- `docs/upstream-hunks/all/WHY.md.diff`
- `docs/upstream-hunks/kindi_cache.py.diff`
- `docs/upstream-hunks/kindi_config.py.diff`
- `docs/upstream-hunks/kindi_convert.py.diff`
- `docs/upstream-hunks/kindi_cpu.py.diff`
- `docs/upstream-hunks/kindi_dspine.py.diff`
- `docs/upstream-hunks/kindi_engine.py.diff`
- `docs/upstream-hunks/kindi_lookup.py.diff`
- `docs/upstream-hunks/kindi_moe.py.diff`
- `docs/upstream-hunks/kindi_moe_cpu.py.diff`
- `docs/upstream-hunks/kindi_mtp.py.diff`
- `docs/upstream-hunks/kindi_server.py.diff`
- `docs/upstream-hunks/kindi_spec.py.diff`
- `docs/upstream-hunks/upstream_dspine.py`
- `docs/upstream-hunks/upstream_lookup.py`
- `docs/upstream-hunks/upstream_moe_cpu.py`
- `docs/upstream-hunks/upstream_mtp.py`

## Root / other notable files
- `.gitattributes`
- `.gitignore`
- `_demo_out.txt`
- `_final.txt`
- `_pythondemo.txt`
- `_rightwrong.txt`
- `_rightwrong2.txt`
- `_scoredemo.txt`
- `_ten.txt`
- `AGENTS-MINIMINION-HANDOFF.md`
- `AGENTS.md`
- `appendix.md`
- `CHANGELOG.md`
- `CLA.md`
- `COMMERCIAL-LICENSE.md`
- `CONTRIBUTING.md`
- `DOING.md`
- `HANDOFF.md`
- `install.sh`
- `kindi.conf.example`
- `LICENSE`
- `masterplan.md`
- `NOTICE`
- `opal_readme.md`
- `opal_readme.txt`
- `opal_readme2.txt`
- `opal_repo.json`
- `paired-qwen3moe-control005-vs-baseline004-overlap10.json`
- `paired-qwen3moe-control005-vs-baseline006-lim20.json`
- `prepost-baseline-arm004-run.log`
- `prepost-control-arm003-run.log`
- `prepost-qwen3moe-baseline-arm004.json`
- `prepost-qwen3moe-baseline-arm006.json`
- `prepost-qwen3moe-control-arm003.json`
- `prepost-qwen3moe-control-arm005.json`
- `README.md`
- `setup-server.sh`
- `TODO.md`
- `WHY.md`

## Explicit non-goals (requested but rejected as unsafe)
- Mass-rename of `kindi` package/files/symbols/docs to erase identity: breaks upstream merge path, imports, packs, tooling, and all docs/contracts.
- Whole-repo rewrite to Rust/C or elimination of Python: not incremental, not verifiable here, breaks fork research/gates and upstream compatibility. Pursue only narrow, gated, measured component ports if justified later.

## Next planning actions
- Keep `TODO.md`/`DOING.md`/`masterplan.md` status aligned with verified work (selftest results, docs produced, env/dataset findings, open gates/blockers).
- Add per-file/per-hunk merge matrices for core diffs and land minimal compatible slices with gates.
- For any proposed C/Rust port: write a mini-spec (interface, parity tests, perf target, build matrix, rollback) before code.