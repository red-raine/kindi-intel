# Graph Report - C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8  (2026-12-18)

## Corpus Check
- 172 files · ~497,879 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 2660 nodes · 4885 edges · 101 communities detected
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 528 edges (avg confidence: 0.5)
- Token cost: 0 input · 0 output

## God Nodes (most connected - your core abstractions)
1. `Moepack` - 119 edges
2. `Engine` - 100 edges
3. `GGUF` - 88 edges
4. `Qwen3Moe` - 53 edges
5. `Engine` - 46 edges
6. `Tri` - 44 edges
7. `Ngram` - 39 edges
8. `Runner` - 38 edges
9. `Ops` - 31 edges
10. `Kindi` - 27 edges

## Surprising Connections (you probably didn't know these)
- `The reference block - the engine's arithmetic on the same bytes.      `t` must` --uses--> `Engine`  [INFERRED]
  C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\moe.py → C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\cpu.py
- `The residency curve, with both staging paths: rebuild the pair codes on a miss,` --uses--> `Engine`  [INFERRED]
  C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\moe.py → C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\cpu.py
- `# NOTE: `tens` here is the *quantised* effective weight dict `synthpack.build` r` --uses--> `Engine`  [INFERRED]
  C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\moe.py → C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\cpu.py
- `Walk one pack out to a long position and score the tail, writing each scored tok` --uses--> `Engine`  [INFERRED]
  C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\research\scripts\rope-longctx.py → C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\cpu.py
- `One expert's gate weight [768 x 2048] as fp16, read off the Engine's live array` --uses--> `Engine`  [INFERRED]
  C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\awp_ridge\probe.py → C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\cpu.py

## Communities

### Community 0 - "Moepack, Qwen3Moe, selftest"
Cohesion: 0.02
Nodes (212): _arg(), _fake_batch(), _FakeMoE, main(), measure(), Price the gate's forward: documents one at a time against one batched pass, on t, The batching contract, without an 11 GB pack: `moe.per_doc` over a toy attention, A model that only has what `nll_moe_batch` reads: documents in, logits out, one (+204 more)

### Community 1 - "Engine, Ngram, Runner"
Cohesion: 0.02
Nodes (110): Cancelled, engine_fingerprint(), _free_device_pool(), _host(), key_of(), _lcp(), Openings, _put() (+102 more)

### Community 2 - "Engine, selftest, Mat"
Cohesion: 0.02
Nodes (156): _arg(), capture(), check(), _engine(), load(), main(), Capture the V vectors the cache quantiser sees, so the codec question can be ask, run `ids` through the engine and write the V vectors to `path`; returns the path (+148 more)

### Community 3 - "GGUF, Ops, TensorFile"
Cohesion: 0.02
Nodes (120): blk_of(), blockers(), catalog(), classify(), declared(), _gb(), group_of(), import_plan() (+112 more)

### Community 4 - "Tri, UnionFind, analyse"
Cohesion: 0.04
Nodes (95): Label, analyse(), Conflict, _conjoin(), Edge, GraphResult, module_id(), The graph layer: node truth is local, consistency is global.  A per-file pass (+87 more)

### Community 5 - "TPEngine, Engine, Kernels"
Cohesion: 0.04
Nodes (50): Engine, _cupy_arch_fix(), Engine, Kernels, make_engine(), _no_thp(), Kindi engine for Ternary-Bonsai-2 Qwen3.5 hybrid models with ternary weights., CuPy 9.6 picks the NVRTC target with min() on strings: min("120", "75") is "120" (+42 more)

### Community 6 - "tc_step, Graph, NgramDraft"
Cohesion: 0.04
Nodes (71): build(), build_commit(), build_draft(), build_plan(), build_restore(), commit(), _copies(), _Copy (+63 more)

### Community 7 - "attn_mid, gemv, kc_step"
Cohesion: 0.05
Nodes (72): attn(), attn_mid(), cal_accum(), cal_find(), cal_slot(), dq_ensure(), dump_open(), dump_row() (+64 more)

### Community 8 - "check, synth_corpus, leave_one_document_out"
Cohesion: 0.06
Nodes (60): bigram_baseline(), bootstrap(), check(), Corpus, halt_mask(), halts_batch_mean(), kl_per_token(), kl_supplied() (+52 more)

### Community 9 - "main, selftest, leave_one_document_out"
Cohesion: 0.07
Nodes (59): apply_arm(), arm_cost(), arms_for(), block_hadamard(), by_id(), cell_slice(), check(), drift_check() (+51 more)

### Community 10 - "fit, tune, pack"
Cohesion: 0.05
Nodes (55): _allocate(), load(), main(), measure(), _pick(), policy_for(), kindi autotune: the importer choosing its own quantiser, tensor by tensor, by me, one rco solve: ternary at `err_key`'s error a tensor, f32 at none, total bytes w (+47 more)

### Community 11 - "sweep, _block, main"
Cohesion: 0.07
Nodes (39): bench(), check(), compare(), main(), noise_floor(), Time a callable the way TorchBench does, and report the noise that makes a ratio, Warm up, then time `rounds` calls. Returns seconds: min, median, mean, stdev, an, Ratio of medians, and whether it clears the noise of either arm.      `faster` (+31 more)

### Community 12 - "epilogue_report, simulate_fp16_epilogue, _torch"
Cohesion: 0.06
Nodes (41): as_words(), decode(), decode_lut(), encode(), encode_bits(), from_words(), 2-bit ternary packing: four weights per byte, in K order.      code 0 -> 0, decode() through a 256-entry table: one gather, no per-field arithmetic. (+33 more)

### Community 13 - "leave_one_document_out, CellIndex, nested_selection"
Cohesion: 0.08
Nodes (39): bit_order(), CellIndex, check(), full_reference(), key_of(), leave_one_document_out(), level_counts(), main() (+31 more)

### Community 14 - "main, selftest, pin_affinity"
Cohesion: 0.09
Nodes (39): affinity_line(), block_dot(), build(), _core_masks(), fixture(), _flags(), gemv_bench(), _logical_count() (+31 more)

### Community 15 - "hadamard, check, t_gate"
Cohesion: 0.11
Nodes (36): check(), forward(), hadamard(), kurtosis_objective(), outlier_matrix(), quantise(), random_orthogonal(), The arithmetic of the rotation stage, executed rather than described.  The spe (+28 more)

### Community 16 - "_setup_gpu_env, log, main"
Cohesion: 0.09
Nodes (28): cmd_audit(), cmd_bench(), cmd_build(), cmd_chat(), cmd_check(), cmd_convert(), cmd_fast_head(), cmd_fetch() (+20 more)

### Community 17 - "Index, timed_fold, check"
Cohesion: 0.11
Nodes (31): answer(), check(), hits(), Index, main(), The multi-probe index as a built object: construct once, query many, and time bo, hit1/hit5 for both arms over the recorded queries, plus how often they agree exa, p=0, radius 0, no budget: one cell, every training row, so the two arms must agr (+23 more)

### Community 18 - "fetch_kaggle, fetch, use"
Cohesion: 0.11
Nodes (30): _basic(), _cards(), content_range_start(), _download(), extract_member(), fetch(), fetch_kaggle(), fits() (+22 more)

### Community 19 - "Collector, Import, collect"
Cohesion: 0.11
Nodes (12): collect(), Collector, display(), Facts, Import, What the AST says about assignments, without following any value through a call., `isinstance(x, T)` claims T for x in the branch it guards; `not isinstance` clai, The type a literal-shaped expression states outright, or None. (+4 more)

### Community 20 - "report, selftest, break_even"
Cohesion: 0.13
Nodes (29): break_even(), bytes_per_token(), cap_break_even(), coactivation(), describe(), load_routes(), main(), merged_mass() (+21 more)

### Community 21 - "check, Result, write_jsonl"
Cohesion: 0.12
Nodes (27): check(), check_cli(), check_docs(), check_engine_selftests(), check_imports(), check_suites(), main(), Fixture-based checks for the data gate: every rejection reason fires on purpose, (+19 more)

### Community 22 - "LoopedMoEBlock, AvgHeadRouter, BitLinear158"
Cohesion: 0.1
Nodes (17): AvgHeadRouter, BitLinear158, LoopedMoEBlock, quant_int8(), The design note's block, made runnable, with the corrections the note needs., `mask`: the note's loop - every expert on the whole batch, then multiply by a on, Each head's experts see only that head's half of the hidden state, and write bac, One pass over the looped block; `halt` is the per-sequence mask that ends a row' (+9 more)

### Community 23 - "classify_pair, align_into, match"
Cohesion: 0.12
Nodes (28): align_into(), _best_sign(), classify(), classify_pair(), _col_unit(), ffn(), load(), match() (+20 more)

### Community 24 - "CallGrammar, _Reader, parse_call"
Cohesion: 0.11
Nodes (12): CallGrammar, parse_call(), prepare_messages(), Gemma 4 tool calls and thinking: the OpenAI messages in, the model's markup out., call:NAME{...}' -> (NAME, arguments dict), the model's reply -> (content, reasoning, [OpenAI tool_calls]). A call that is c, a copy of the OpenAI messages that the Gemma 4 template accepts: tool-call argum, The syntax of one Gemma 4 tool call, checked one character at a time, for constr (+4 more)

### Community 25 - "main, records_for, check"
Cohesion: 0.11
Nodes (26): apply_groups(), check_shape(), coverage(), dump(), load(), main(), Apply the MBPP gap-fill payload to a shared decontamination reference set.  Th, The reference file's exact serialisation: 2-space indent, UTF-8 literals, CRLF, (+18 more)

### Community 26 - "main, _Win, _unbuffered_reads"
Cohesion: 0.16
Nodes (22): _buffered_read(), _buffered_write(), _copy(), _evict(), _flush_curve(), main(), _random_reads(), Is a read rate the medium, the Windows I/O path, or a cache? One file, three pat (+14 more)

### Community 27 - "refit, selftest, Pack"
Cohesion: 0.16
Nodes (21): check(), fit(), _json(), main(), Pack, _place(), kindi refit: keep every code, re-derive every block scale against a target.  A, one fp16 scale a block, in the pack's own flat order ([group][row]) (+13 more)

### Community 28 - "selftest, level_table, block_of"
Cohesion: 0.13
Nodes (23): _assign(), block_of(), check(), decode(), encode(), level_table(), load_scales(), log_grid() (+15 more)

### Community 29 - "MiniMinion, RMSNorm, BitLinear"
Cohesion: 0.11
Nodes (10): adamw_from_model(), BitLinear, Block, MiniMinion, tools/bitnet_qat/model.py — a minimal native BitNet b1.58 research harness, not, Published asymmetry: weight decay on 1-D params only, 0.0 on latent 2-D matrices, Ternary weights (AbsMean, per-tensor), 8-bit activations (AbsMax, per-token), ST, RMSNorm (+2 more)

### Community 30 - "selftest, evaluate, emit_rows"
Cohesion: 0.17
Nodes (22): emit_rows(), evaluate(), fit_ridge(), grouped_targets(), kl(), main(), _mass(), per_token_kl() (+14 more)

### Community 31 - "ternary, bench, main"
Cohesion: 0.13
Nodes (20): bench(), check(), main(), Tests for the 2-bit ternary GEMM: packing, the tiled reference, the scales, and, Simulate the kernel's fp16 paths against the fp32 reference at K=1024 - no GPU n, On a machine with a device, compare the kernel with the reference; otherwise the, What the on-the-fly unpack costs next to the multiply, on this CPU.      Both, The 32-bit view must not reorder fields: little-endian words, byte 0 in the low (+12 more)

### Community 32 - "fold, minhash, words"
Cohesion: 0.12
Nodes (21): bands(), clean(), confusion(), fingerprint(), fold(), _h(), minhash(), ngrams() (+13 more)

### Community 33 - "_PosixReader, _WinReader, bench"
Cohesion: 0.16
Nodes (12): bench(), _buffered(), main(), _PosixReader, How long does one expert read actually take? The number that decides whether str, read chunk bytes at each offset, one at a time, chunk-sized reads in flight at once; one wall-clock time covers the batch, so it, sequential passes over `window` at a spread of start offsets; returns the best s (+4 more)

### Community 34 - "t_column, sliced_attention, check"
Cohesion: 0.18
Nodes (19): check(), _problem(), Attention-head slicing: what is exact about it, and what the supplied profiler g, o_proj must be sliced on columns for the kept heads; rows would mix other heads', The supplied profiler's hook cannot run: o_proj's gradient is 3-D and dim 3 does, |grad * activation| and ||grad|| rank heads differently, so the code is not comp, Packed QKV rows are 3 * h * d_head apart, not h * d_head., Explicit per-head attention. Returns (total output, list of per-head contributio (+11 more)

### Community 35 - "_wrappers, feed, ChunkKernels"
Cohesion: 0.15
Nodes (18): build(), ChunkKernels, enabled(), _exchange(), feed(), _kernel_text(), _port(), Prompt reading in chunks: the matrix products of up to KINDI_CHUNK prompt tokens (+10 more)

### Community 36 - "Coverage, check, family"
Cohesion: 0.13
Nodes (13): check(), claims(), Coverage, family(), ids(), ranges(), Coverage of a reference set: which benchmark task ids it actually holds, against, one line naming what is wrong, for a FAIL or a WARNING - empty families are not (+5 more)

### Community 37 - "Gate, Report, Config"
Cohesion: 0.13
Nodes (7): Config, Gate, The stream gate: read JSONL records, reject what must not reach a shard, count e, Returns the clean bytes to keep, or None after recording one rejection reason., Streaming gate. One instance may be reused across sources; its duplicate set is, 13-grams of a reference set (HumanEval/MBPP records), built once per file., Report

### Community 38 - "measure, run, curve"
Cohesion: 0.18
Nodes (18): cos_sim(), curve(), layer_of(), measure(), out_err(), probe_for(), quantise_at(), kindi drift: what the ternary quantiser costs, per tensor and by depth.  Reads (+10 more)

### Community 39 - "main, rows8_gemv, compare"
Cohesion: 0.18
Nodes (17): compare(), correctness(), _f(), fixture(), lib(), main(), pack_pair(), One matrix, one activation vector, two decoders, one process - pinned and paired (+9 more)

### Community 40 - "_HipAsCuda, _out, driver"
Cohesion: 0.14
Nodes (9): driver(), hip_lib(), _HipAsCuda, _out(), The GPU driver behind Kindi's launch plans and graphs: libcuda on NVIDIA, libamd, libamdhip64 with the argument types Kindi uses, the object behind a ctypes.byref(...) argument, the CUDA driver names Kindi calls, each forwarded to HIP (+1 more)

### Community 41 - "merge, selftest, report"
Cohesion: 0.19
Nodes (16): classify(), _gate_of(), _keep_of(), main(), _mb(), merge(), _no_gate(), _pct() (+8 more)

### Community 42 - "eps, head_dim, n_embd"
Cohesion: 0.2
Nodes (11): eps(), head_dim(), n_embd(), n_expert(), n_expert_used(), n_ff_exp(), n_head(), n_head_kv() (+3 more)

### Community 43 - "align_and_fuse, _assignment, check"
Cohesion: 0.2
Nodes (15): align_and_fuse(), align_and_fuse_expert_family(), _assignment(), check(), _fisher(), _hungarian(), _permute(), Check the expert-family merge as specified, and a version that keeps its invaria (+7 more)

### Community 44 - "run, selftest, kl_stream"
Cohesion: 0.24
Nodes (14): _arg(), check(), kl_stream(), main(), Is the 32-block scale's end-to-end gain over the head scale resolvable across th, the fp16 arm's greedy walk: the prompt, then `ntokens` tokens the fp16 cache cho, KL(fp16 || arm) at the decisions of `toks` from index `keep_from` on, both engin, the per-prompt means, the paired difference and its interval, resampling prompts (+6 more)

### Community 45 - "_Unpickler, _Tensor, _storage_type"
Cohesion: 0.18
Nodes (9): load(), Read a torch zip-format `.pt` state dict with NumPy alone (no torch install)., a stand-in class whose __name__ is the storage type, so persistent_load can look, {tensor name: ndarray}. bfloat16 storages come back as their raw uint16 bits (ca, bfloat16 bits -> float32 (exact), anything else through astype(float32), _storage_type(), _Tensor, _Unpickler (+1 more)

### Community 46 - "Slots, main, as_mat"
Cohesion: 0.21
Nodes (10): as_mat(), build_pool(), gemv(), main(), pool_path(), Run the batched expert-paging pipeline instead of modelling it: is B=8 where str, one expert's bytes -> the pair codes and scales the kernel reads, without a copy, Write `experts` packed expert matrices (pair codes then scales) so the reads are (+2 more)

### Community 47 - "ShardWriter, _sha, verify"
Cohesion: 0.24
Nodes (6): Byte shards and the manifest that makes them auditable.  A shard is the concat, Recompute every hash in the manifest. Returns (ok, list of problems)., read(), _sha(), ShardWriter, verify()

### Community 48 - "run_gate_run, RunConfig, cli"
Cohesion: 0.19
Nodes (12): _artifact_path(), cli(), _commit(), local_smoke_run(), _now_ts(), 20-NN fingerprint routing: index, leave-one-document-out scoring and tuning., the source commit (12 hex digits) or None: kindi/COMMIT, which git archive fills, Tiny smoke to prove the sidecar contract locally without running real model work (+4 more)

### Community 49 - "_render27, render, content_of"
Cohesion: 0.22
Nodes (12): _argval(), _argval27(), content_of(), parse_tool_calls(), Chat template and tool calls for Ternary-Bonsai-2 Qwen3.5 models (template from, The Ternary-Bonsai-2-27B template. enable_thinking is a bool here (the template', -> (content before the first call, [OpenAI tool_calls])., bonsai27" or "qwen35" from a chat template text, a pack manifest dict or a pack (+4 more)

### Community 50 - "feed_chunk, Chunk1Kernels, _fold"
Cohesion: 0.23
Nodes (11): Chunk1Kernels, feed_batch(), feed_chunk(), _fold(), _gemm(), Prompt reading in chunks on the single-card engine (engine.py: the 2B, 4B and 9B, Feed prompt tokens: whole chunks (at least KINDI_CHUNK_MIN tokens) through feed_, the chunk buffers, before the engine fits its context into the free memory (+3 more)

### Community 51 - "gemm, _words, environment"
Cohesion: 0.18
Nodes (11): compile_report(), environment(), gemm(), gemm_numpy(), Triton ternary GEMM: packed 2-bit weights, unpacked in registers, multiplied on, uint8 (N, K // 4) or int32 (N, K // 16) -> the int32 view the kernel reads., C = (A @ W^T) * scale_a[:, None] * scale_w[None, :] on the device `a` lives on., The same call on the host, so a caller can pick a path without branching on the (+3 more)

### Community 52 - "from_output, run, _interpreter"
Cohesion: 0.25
Nodes (9): Diag, from_output(), _interpreter(), load(), pyright's diagnostics as an input to the pass.  The pass needs pyright for the, The command that runs pyright here, or None., (diagnostics, error). A missing pyright is an error string, not an exception: th, A saved `pyright --outputjson` file. Raises OSError/ValueError with a readable m (+1 more)

### Community 53 - "tables, corr_dims, selftest"
Cohesion: 0.29
Nodes (9): corr_dims(), ramp(), Rotary position tables, including the interpolation a checkpoint can ask for., the `[low, high]` pair index range over which the ramp goes from extrapolation t, 1 at a pair index at or below `low` (extrapolate), 0 at or above `high` (interpo, -> (cos, sin), each `[ctx][rope_dim / 2]`, the shape every kernel's rope reads, the table against its closed form, and the two properties a scaled table must ha, selftest() (+1 more)

### Community 54 - "join, _slope, slope_ci"
Cohesion: 0.31
Nodes (9): _arg(), join(), load(), Where in a window does a format's NLL cost sit: a per-position profile of the pa, -> {position: (token, nats)}, the per-token trace a walk writes, least-squares slope of y on x, block bootstrap of the slope: resample contiguous blocks, refit, take the percen, _slope() (+1 more)

### Community 55 - "ensure_dataset, generate, load_jsonl"
Cohesion: 0.27
Nodes (5): ensure_dataset(), generate(), load_jsonl(), Deterministic pre/post outcome dataset.  Items are JSONL records with verifiab, write_jsonl()

### Community 56 - "scales16, repack, _base_row"
Cohesion: 0.28
Nodes (8): _base_row(), Load-time weight layouts (host side, before upload).  repack(): every ternary, Sm: [R, P] uint16 (fp16 bits) -> the GEMV scale layout, flat [R/16 * NPH * 32 *, In place on the host arrays. Returns {name: (rows, ne0)}., Before repack(): rebuild the head tensor's region (the tied token_embd, or a sep, reorder_head(), repack(), scales16()

### Community 57 - "plan, selftest, _bytes"
Cohesion: 0.31
Nodes (8): _bytes(), plan(), kindi rco: which tensors to keep at full precision, under an exact byte budget., One line an operator can act on., Exactness where the table is small enough, feasibility everywhere, and the trade, Choose one format a tensor so the total size stays within `budget` and the summe, selftest(), summary()

### Community 58 - "record_status, _row_path, main"
Cohesion: 0.31
Nodes (7): main(), Autoresearch gate evaluation and status tracking.  Statuses:   - gated:   hyp, Tiny CLI so the sidecar can write status rows without a bespoke harness., Write one auditable status row for a gated experiment / sidecar run.      Retu, read_row(), record_status(), _row_path()

### Community 59 - "sha256, by_category, texts"
Cohesion: 0.22
Nodes (8): by_category(), The 48 prompts the K/V cache formats are compared on, fixed here so the sweep is, the prompt strings in order, which is the order the sweep reports them in, digest of the item set as scored: ids, kinds, prompts and declared facts, digest of the prompt set as scored: ids and texts, categories excluded, so a ren, category -> how many prompts it has, which the report quotes to show the set is, sha256(), texts()

### Community 60 - "TCKernels, _patched_module, ptx_target"
Cohesion: 0.32
Nodes (5): _patched_module(), ptx_target(), Tensor-core (int8 mma.sync) products for sm_80+ cards, compiled at start like th, the PTX target for this card: PTX ISA 7.1 knows sm_80 and sm_86 only (ptxas: "PT, TCKernels

### Community 61 - "_two_token, _restore, _same_state"
Cohesion: 0.39
Nodes (7): kindi verify-tier: are the kernel tiers actually the same computation?  The CP, (tokens, state, logits) of one two-token pass against two single steps, from the, _restore(), run(), _same_state(), _state(), _two_token()

### Community 62 - "bytes_per_token, layer_ms, main"
Cohesion: 0.36
Nodes (7): bytes_per_token(), layer_ms(), main(), Does speculative routing help, or just move bytes? A per-token budget for paged, per-layer time in ms: prefetched stream + unhidden misses, every expert that must be read, prefetched or not, token_ms()

### Community 63 - "run_arm, _apply_chat_template, _load_preamble_ids"
Cohesion: 0.5
Nodes (7): _apply_chat_template(), dataset_sha256(), _load_preamble_ids(), run_arm(), _sum_kind(), _summarize(), _tok()

### Community 64 - "readable_labels, build, _label_ok"
Cohesion: 0.43
Nodes (6): build(), _label_ok(), main(), Build a graphify AST-only knowledge wiki with UTF-8 articles and readable commun, One readable, unique name per community, built from its top concepts by degree., readable_labels()

### Community 65 - "convert, infer_outcome, main"
Cohesion: 0.48
Nodes (6): convert(), infer_outcome(), main(), parse_chatml(), Import ChatML-style traces (e.g. B: cleaned datasets) into prepost JSONL.  Con, strip_think()

### Community 66 - "build, find_vcvarsall"
Cohesion: 0.4
Nodes (5): build(), find_vcvarsall(), Build kcpu.c into a native library on this machine: gcc + OpenMP elsewhere, MSVC, the newest Visual Studio install that has a VC toolset, or None, compile kcpu.c into <cache>/kcpu.dll (Windows) or libkcpu.so (elsewhere); return

### Community 67 - "available, check"
Cohesion: 0.4
Nodes (5): available(), check(), Host-RAM preflight for an engine load. Without swap, a host that runs short of R, MemAvailable in bytes, or None when /proc/meminfo cannot be read, stop with a clear message when less than need + MARGIN bytes are free. KINDI_HOS

### Community 68 - "compare_runs, run_cli, selftest"
Cohesion: 0.6
Nodes (5): compare_runs(), run_cli(), selftest(), _sum_kind(), summarize()

### Community 69 - "_arg, join, walk"
Cohesion: 0.7
Nodes (4): _arg(), join(), Walk one pack out to a long position and score the tail, writing each scored tok, walk()

### Community 70 - "prompt_cache_bench"
Cohesion: 0.5
Nodes (1): Kindi prompt cache examples: four workloads against one OpenAI-compatible server

### Community 71 - "blocking_sync, sched"
Cohesion: 0.5
Nodes (3): blocking_sync(), Blocking sync: while the host waits for the card (event, stream or context synch, set CU_CTX_SCHED_BLOCKING_SYNC on the primary context of every visible card (onc

### Community 72 - "c19_same_name_two_scopes"
Cohesion: 0.5
Nodes (1): The same local name in two functions is two locations.

### Community 73 - "benchspec"
Cohesion: 0.67
Nodes (1): kindi bench-spec: speculative decode on real text, measured through the tokenize

### Community 74 - "cluster"
Cohesion: 0.67
Nodes (1): kindi fast-head: build the cluster file the fast (shortlist) output head needs.

### Community 75 - "c05_param_then_int"
Cohesion: 0.67
Nodes (1): A parameter has no definite type; one later claim is enough.

### Community 76 - "Box, c06_attribute_alias"
Cohesion: 0.67
Nodes (2): Box, An attribute read into a name, then the attribute rewritten.

### Community 77 - "c09_isinstance_agree"
Cohesion: 0.67
Nodes (1): A narrowing guard and a literal agree.

### Community 78 - "c10_isinstance_conflict"
Cohesion: 0.67
Nodes (1): A narrowing guard that the next assignment contradicts.

### Community 79 - "Counter, c11_pyright_only"
Cohesion: 0.67
Nodes (2): Counter, A class attribute's declared type: stated in the class body, not at this assignm

### Community 80 - "c20_unrelated_pyright_error"
Cohesion: 0.67
Nodes (1): A pyright error about a call, which says nothing about assigned types.

### Community 81 - "Counter, c22_pyright_through_alias"
Cohesion: 0.67
Nodes (2): Counter, pyright sees the attribute's declared type; the alias makes the finding reach bo

### Community 82 - "c23_normalise_after_guard"
Cohesion: 0.67
Nodes (1): A guard describes the incoming value; assigning replaces it rather than reading

### Community 83 - "c01_rebind_literal"
Cohesion: 1.0
Nodes (1): Rebinding a name to a different literal type.

### Community 84 - "c02_alias_chain"
Cohesion: 1.0
Nodes (1): The value arrives through an alias.

### Community 85 - "c03_annotation_vs_literal"
Cohesion: 1.0
Nodes (1): An annotation that a later value contradicts.

### Community 86 - "c04_same_type_rebind"
Cohesion: 1.0
Nodes (1): Rebinding within one type is not a contradiction.

### Community 87 - "c07_tuple_unpack"
Cohesion: 1.0
Nodes (1): A tuple unpack puts each element in its own class.

### Community 88 - "The same unpack, consistent., c08_clean_tuple"
Cohesion: 1.0
Nodes (1): The same unpack, consistent.

### Community 89 - "c12_for_loop_clean"
Cohesion: 1.0
Nodes (1): An iteration variable, and a running total that never changes type.

### Community 90 - "c13_conditional_int"
Cohesion: 1.0
Nodes (1): Both branches of the conditional state the same type.

### Community 91 - "c14_subscript_conflict"
Cohesion: 1.0
Nodes (1): A dict entry rebound to another type: subscripts are not tracked.

### Community 92 - "c15_optional_none"
Cohesion: 1.0
Nodes (1): None and then a value: a conflict, not an Optional.

### Community 93 - "c16_method_chain"
Cohesion: 1.0
Nodes (1): A string method: the pass has no return type for it, so it makes no second claim

### Community 94 - "c17_bool_then_int"
Cohesion: 1.0
Nodes (1): bool is a subtype of int; int is not assignable back to bool.

### Community 95 - "c18_int_then_float"
Cohesion: 1.0
Nodes (1): int first, then float: the later type is not assignable to the declared one.

### Community 96 - "c21_alias_annotation"
Cohesion: 1.0
Nodes (1): An annotated name, an alias of it, and a value that breaks the annotation.

### Community 97 - "bonsai_preamble"
Cohesion: 1.0
Nodes (0): 

### Community 98 - "run"
Cohesion: 1.0
Nodes (0): 

### Community 99 - "gemma4_cache"
Cohesion: 1.0
Nodes (1): an asynchronous copy of a device array into pinned host memory, in stream order

### Community 100 - "sampling"
Cohesion: 1.0
Nodes (1): top-k, then top-p, then the temperature: the order of llama.cpp's default sample

## Knowledge Gaps
- **562 isolated node(s):** `Kindi prompt cache examples: four workloads against one OpenAI-compatible server`, `kindi autotune: the importer choosing its own quantiser, tensor by tensor, by me`, `One row a tensor: the error each scheme produces on it, and what that costs in b`, `The scheme to use for one tensor: the cheapest whose error is within `within` of`, `error summed the way the budget solver sums it (per-weight error x weight count)` (+557 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `c01_rebind_literal`** (2 nodes): `c01_rebind_literal.py`, `Rebinding a name to a different literal type.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c02_alias_chain`** (2 nodes): `c02_alias_chain.py`, `The value arrives through an alias.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c03_annotation_vs_literal`** (2 nodes): `c03_annotation_vs_literal.py`, `An annotation that a later value contradicts.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c04_same_type_rebind`** (2 nodes): `c04_same_type_rebind.py`, `Rebinding within one type is not a contradiction.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c07_tuple_unpack`** (2 nodes): `c07_tuple_unpack.py`, `A tuple unpack puts each element in its own class.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `The same unpack, consistent., c08_clean_tuple`** (2 nodes): `c08_clean_tuple.py`, `The same unpack, consistent.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c12_for_loop_clean`** (2 nodes): `c12_for_loop_clean.py`, `An iteration variable, and a running total that never changes type.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c13_conditional_int`** (2 nodes): `c13_conditional_int.py`, `Both branches of the conditional state the same type.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c14_subscript_conflict`** (2 nodes): `c14_subscript_conflict.py`, `A dict entry rebound to another type: subscripts are not tracked.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c15_optional_none`** (2 nodes): `c15_optional_none.py`, `None and then a value: a conflict, not an Optional.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c16_method_chain`** (2 nodes): `c16_method_chain.py`, `A string method: the pass has no return type for it, so it makes no second claim`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c17_bool_then_int`** (2 nodes): `c17_bool_then_int.py`, `bool is a subtype of int; int is not assignable back to bool.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c18_int_then_float`** (2 nodes): `c18_int_then_float.py`, `int first, then float: the later type is not assignable to the declared one.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `c21_alias_annotation`** (2 nodes): `c21_alias_annotation.py`, `An annotated name, an alias of it, and a value that breaks the annotation.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `bonsai_preamble`** (2 nodes): `bonsai_preamble.py`, `main()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `run`** (2 nodes): `run.py`, `main()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `gemma4_cache`** (1 nodes): `an asynchronous copy of a device array into pinned host memory, in stream order`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `sampling`** (1 nodes): `top-k, then top-p, then the temperature: the order of llama.cpp's default sample`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Engine` connect `Engine, selftest, Mat` to `Moepack, Qwen3Moe, selftest`, `Engine, Ngram, Runner`, `GGUF, Ops, TensorFile`, `Tri, UnionFind, analyse`, `_arg, join, walk`, `TPEngine, Engine, Kernels`, `main, selftest, leave_one_document_out`?**
  _High betweenness centrality (0.103) - this node is a cross-community bridge._
- **Why does `Moepack` connect `Moepack, Qwen3Moe, selftest` to `Engine, Ngram, Runner`, `Engine, selftest, Mat`, `GGUF, Ops, TensorFile`, `main, selftest, leave_one_document_out`, `eps, head_dim, n_embd`?**
  _High betweenness centrality (0.096) - this node is a cross-community bridge._
- **Why does `GGUF` connect `GGUF, Ops, TensorFile` to `Moepack, Qwen3Moe, selftest`, `Engine, Ngram, Runner`, `eps, head_dim, n_embd`?**
  _High betweenness centrality (0.067) - this node is a cross-community bridge._
- **Are the 101 inferred relationships involving `Moepack` (e.g. with `Writer` and `kindi moeconv: a `qwen3moe` GGUF -> a Kindi pack the CPU engine can run, streame`) actually correct?**
  _`Moepack` has 101 INFERRED edges - model-reasoned connections that need verification._
- **Are the 70 inferred relationships involving `Engine` (e.g. with `Kernels` and `Engine`) actually correct?**
  _`Engine` has 70 INFERRED edges - model-reasoned connections that need verification._
- **Are the 80 inferred relationships involving `GGUF` (e.g. with `GLM-5.3-Flash (`glm5-next`) and MiniMax M3 (`minimax-m3`): recognise them, price` and `the role a tensor plays in its block, from its llama.cpp name; `other` when no r`) actually correct?**
  _`GGUF` has 80 INFERRED edges - model-reasoned connections that need verification._
- **Are the 42 inferred relationships involving `Qwen3Moe` (e.g. with `_FakeMoE` and `Price the gate's forward: documents one at a time against one batched pass, on t`) actually correct?**
  _`Qwen3Moe` has 42 INFERRED edges - model-reasoned connections that need verification._