# Graph Report - .  (2026-11-16)

## Corpus Check
- Large corpus: 318 files · ~577,803 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder, or use --no-semantic to run AST-only.

## Summary
- 3068 nodes · 5633 edges · 115 communities detected
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 618 edges (avg confidence: 0.5)
- Token cost: 0 input · 0 output

## God Nodes (most connected - your core abstractions)
1. **Moepack** - 121 edges
2. **Engine** - 119 edges
3. **GGUF** - 99 edges
4. **Ngram** - 60 edges
5. **Qwen3Moe** - 60 edges
6. **Runner** - 48 edges
7. **Engine** - 47 edges
8. **Tri** - 44 edges
9. **Ops** - 31 edges
10. **Kindi** - 29 edges

## Surprising Connections (you probably didn't know these)
- `Kernel caches under state_dir, set before CUDA starts: CuPy's (CUDA C -> PTX) an` --uses--> `Kindi`  [inferred]
  kindi\__main__.py → kindi\server.py
- `Checkpoints are dozens of 2 MB host arrays per state copy. glibc raises its mmap` --uses--> `Kindi`  [inferred]
  kindi\__main__.py → kindi\server.py
- `The reference block - the engine's arithmetic on the same bytes.      `t` must` --uses--> `Engine`  [inferred]
  kindi\moe.py → kindi\cpu.py
- `The residency curve, with both staging paths: rebuild the pair codes on a miss,` --uses--> `Engine`  [inferred]
  kindi\moe.py → kindi\cpu.py
- `# NOTE: `tens` here is the *quantised* effective weight dict `synthpack.build` r` --uses--> `Engine`  [inferred]
  kindi\moe.py → kindi\cpu.py

## Communities

### Community 0 - "Community 0"
Cohesion: 0.02
Nodes (224): _arg(), _fake_batch(), _FakeMoE, main(), measure(), Price the gate's forward: documents one at a time against one batched pass, on t, The batching contract, without an 11 GB pack: `moe.per_doc` over a toy attention, A model that only has what `nll_moe_batch` reads: documents in, logits out, one (+216 more)

### Community 1 - "Community 1"
Cohesion: 0.02
Nodes (179): Dynamic, Longest, main(), How often is a free drafter right, and does a static corpus spine buy anything?, pattern -> position of its most recent occurrence, over a fixed token stream (a, the shipped drafter, seeded with the prompt and fed the greedy token after every, the same dynamic index, then the static spine when the context has no match, the longest contiguous suffix match anywhere earlier in the sequence (+171 more)

### Community 2 - "Community 2"
Cohesion: 0.02
Nodes (122): Cancelled, _dir_bytes(), engine_fingerprint(), _free_device_pool(), _host(), _host_ckpt(), _host_rows(), key_of() (+114 more)

### Community 3 - "Community 3"
Cohesion: 0.02
Nodes (130): blk_of(), blockers(), catalog(), classify(), declared(), _gb(), group_of(), import_plan() (+122 more)

### Community 4 - "Community 4"
Cohesion: 0.02
Nodes (108): _direct(), DSpine, feat_kernel(), fits(), _Fk, kernels(), Lin4, _mapped() (+100 more)

### Community 5 - "Community 5"
Cohesion: 0.03
Nodes (108): collect(), Collector, display(), Facts, Import, Label, What the AST says about assignments, without following any value through a call., `isinstance(x, T)` claims T for x in the branch it guards; `not isinstance` clai (+100 more)

### Community 6 - "Community 6"
Cohesion: 0.04
Nodes (50): Engine, _cupy_arch_fix(), Engine, Kernels, make_engine(), _no_thp(), Kindi engine for Ternary-Bonsai-2 Qwen3.5 hybrid models with ternary weights., CuPy 9.6 picks the NVRTC target with min() on strings: min("120", "75") is "120" (+42 more)

### Community 7 - "Community 7"
Cohesion: 0.05
Nodes (72): attn(), attn_mid(), cal_accum(), cal_find(), cal_slot(), dq_ensure(), dump_open(), dump_row() (+64 more)

### Community 8 - "Community 8"
Cohesion: 0.05
Nodes (70): apply_arm(), arm_cost(), arms(), arms_for(), block_hadamard(), by_id(), cell_slice(), check() (+62 more)

### Community 9 - "Community 9"
Cohesion: 0.06
Nodes (56): bench(), check(), compare(), main(), noise_floor(), Time a callable the way TorchBench does, and report the noise that makes a ratio, Warm up, then time `rounds` calls. Returns seconds: min, median, mean, stdev, an, Ratio of medians, and whether it clears the noise of either arm.      `faster` (+48 more)

### Community 10 - "Community 10"
Cohesion: 0.06
Nodes (60): bigram_baseline(), bootstrap(), check(), Corpus, halt_mask(), halts_batch_mean(), kl_per_token(), kl_supplied() (+52 more)

### Community 11 - "Community 11"
Cohesion: 0.05
Nodes (55): _allocate(), load(), main(), measure(), _pick(), policy_for(), kindi autotune: the importer choosing its own quantiser, tensor by tensor, by me, one rco solve: ternary at `err_key`'s error a tensor, f32 at none, total bytes w (+47 more)

### Community 12 - "Community 12"
Cohesion: 0.06
Nodes (48): barrier(), _cpus(), decode32(), dn_group(), dn_grp(), fast_rows8(), fp16_round(), futex() (+40 more)

### Community 13 - "Community 13"
Cohesion: 0.08
Nodes (39): bit_order(), CellIndex, check(), full_reference(), key_of(), leave_one_document_out(), level_counts(), main() (+31 more)

### Community 14 - "Community 14"
Cohesion: 0.09
Nodes (39): affinity_line(), block_dot(), build(), _core_masks(), fixture(), _flags(), gemv_bench(), _logical_count() (+31 more)

### Community 15 - "Community 15"
Cohesion: 0.11
Nodes (36): check(), forward(), hadamard(), kurtosis_objective(), outlier_matrix(), quantise(), random_orthogonal(), The arithmetic of the rotation stage, executed rather than described.  The spe (+28 more)

### Community 16 - "Community 16"
Cohesion: 0.09
Nodes (28): cmd_audit(), cmd_bench(), cmd_build(), cmd_chat(), cmd_check(), cmd_convert(), cmd_fast_head(), cmd_fetch() (+20 more)

### Community 17 - "Community 17"
Cohesion: 0.06
Nodes (34): as_words(), decode(), decode_lut(), encode(), encode_bits(), from_words(), 2-bit ternary packing: four weights per byte, in K order.      code 0 -> 0, decode() through a 256-entry table: one gather, no per-field arithmetic. (+26 more)

### Community 18 - "Community 18"
Cohesion: 0.11
Nodes (30): _basic(), _cards(), content_range_start(), _download(), extract_member(), fetch(), fetch_kaggle(), fits() (+22 more)

### Community 19 - "Community 19"
Cohesion: 0.12
Nodes (27): check(), check_cli(), check_docs(), check_engine_selftests(), check_imports(), check_suites(), main(), Fixture-based checks for the data gate: every rejection reason fires on purpose, (+19 more)

### Community 20 - "Community 20"
Cohesion: 0.13
Nodes (29): break_even(), bytes_per_token(), cap_break_even(), coactivation(), describe(), load_routes(), main(), merged_mass() (+21 more)

### Community 21 - "Community 21"
Cohesion: 0.1
Nodes (17): AvgHeadRouter, BitLinear158, LoopedMoEBlock, quant_int8(), The design note's block, made runnable, with the corrections the note needs., `mask`: the note's loop - every expert on the whole batch, then multiply by a on, Each head's experts see only that head's half of the hidden state, and write bac, One pass over the looped block; `halt` is the per-sequence mask that ends a row' (+9 more)

### Community 22 - "Community 22"
Cohesion: 0.12
Nodes (28): align_into(), _best_sign(), classify(), classify_pair(), _col_unit(), ffn(), load(), match() (+20 more)

### Community 23 - "Community 23"
Cohesion: 0.11
Nodes (12): CallGrammar, parse_call(), prepare_messages(), Gemma 4 tool calls and thinking: the OpenAI messages in, the model's markup out., call:NAME{...}' -> (NAME, arguments dict), the model's reply -> (content, reasoning, [OpenAI tool_calls]). A call that is c, a copy of the OpenAI messages that the Gemma 4 template accepts: tool-call argum, The syntax of one Gemma 4 tool call, checked one character at a time, for constr (+4 more)

### Community 24 - "Community 24"
Cohesion: 0.11
Nodes (26): apply_groups(), check_shape(), coverage(), dump(), load(), main(), Apply the MBPP gap-fill payload to a shared decontamination reference set.  Th, The reference file's exact serialisation: 2-space indent, UTF-8 literals, CRLF, (+18 more)

### Community 25 - "Community 25"
Cohesion: 0.16
Nodes (22): _buffered_read(), _buffered_write(), _copy(), _evict(), _flush_curve(), main(), _random_reads(), Is a read rate the medium, the Windows I/O path, or a cache? One file, three pat (+14 more)

### Community 26 - "Community 26"
Cohesion: 0.12
Nodes (10): MoESpec, Placement, plan(), Shared mixture-of-experts placement planner (adapted from upstream ahtx/kindi 0., tier[il][e] in {card,host,disk}. `on(il,tier)` lists experts of that tier, most-, Place experts into card/host/disk tiers by measured use and byte budgets.      -, layers: MoE layer indexes; n_exp experts/layer, n_used active/token.     expert_, Per-layer expert pick counts or fallback order (most-used first). (+2 more)

### Community 27 - "Community 27"
Cohesion: 0.16
Nodes (21): check(), fit(), _json(), main(), Pack, _place(), kindi refit: keep every code, re-derive every block scale against a target.  A, one fp16 scale a block, in the pack's own flat order ([group][row]) (+13 more)

### Community 28 - "Community 28"
Cohesion: 0.13
Nodes (23): _assign(), block_of(), check(), decode(), encode(), level_table(), load_scales(), log_grid() (+15 more)

### Community 29 - "Community 29"
Cohesion: 0.18
Nodes (23): _catalog(), _checked(), _current(), _download(), _free_bytes(), _gpu_kind(), _lock(), log() (+15 more)

### Community 30 - "Community 30"
Cohesion: 0.11
Nodes (11): Config, Gate, main(), Does the acceptance gate pay? Three arms through the *serving* loop, timed on re, Returns the clean bytes to keep, or None after recording one rejection reason., greedy `n` tokens from `prompt` through the shipped loop; returns (time, tokens,, Streaming gate. One instance may be reused across sources; its duplicate set is, 13-grams of a reference set (HumanEval/MBPP records), built once per file. (+3 more)

### Community 31 - "Community 31"
Cohesion: 0.11
Nodes (10): adamw_from_model(), BitLinear, Block, MiniMinion, tools/bitnet_qat/model.py — a minimal native BitNet b1.58 research harness, not, Published asymmetry: weight decay on 1-D params only, 0.0 on latent 2-D matrices, Ternary weights (AbsMean, per-tensor), 8-bit activations (AbsMax, per-token), ST, RMSNorm (+2 more)

### Community 32 - "Community 32"
Cohesion: 0.17
Nodes (22): emit_rows(), evaluate(), fit_ridge(), grouped_targets(), kl(), main(), _mass(), per_token_kl() (+14 more)

### Community 33 - "Community 33"
Cohesion: 0.15
Nodes (10): Lookup, main(), NgramDraftMini, Mirror of kindi.spec.NgramDraft propose/push/reset (logic only)., run_trace(), Prompt-lookup drafting: propose the next tokens by finding the last n tokens ear, the draft length with the most expected tokens per step's time, given acceptance, up to kmax tokens that followed the longest earlier match of the text's end; [] (+2 more)

### Community 34 - "Community 34"
Cohesion: 0.12
Nodes (21): bands(), clean(), confusion(), fingerprint(), fold(), _h(), minhash(), ngrams() (+13 more)

### Community 35 - "Community 35"
Cohesion: 0.16
Nodes (12): bench(), _buffered(), main(), _PosixReader, How long does one expert read actually take? The number that decides whether str, read chunk bytes at each offset, one at a time, chunk-sized reads in flight at once; one wall-clock time covers the batch, so it, sequential passes over `window` at a spread of start offsets; returns the best s (+4 more)

### Community 36 - "Community 36"
Cohesion: 0.18
Nodes (19): check(), _problem(), Attention-head slicing: what is exact about it, and what the supplied profiler g, o_proj must be sliced on columns for the kept heads; rows would mix other heads', The supplied profiler's hook cannot run: o_proj's gradient is 3-D and dim 3 does, |grad * activation| and ||grad|| rank heads differently, so the code is not comp, Packed QKV rows are 3 * h * d_head apart, not h * d_head., Explicit per-head attention. Returns (total output, list of per-head contributio (+11 more)

### Community 37 - "Community 37"
Cohesion: 0.13
Nodes (9): _K, MTPDraft, Multi-token prediction: the MTP-head drafter (tensor-core path).  KINDI_SPEC=mtp, The MTP head on the main model's card. It drafts with the main model's own outpu, the main model read tokens without its head (a prompt): the head's history start, after a main-model pass with the head: rows 0 .. n-1 (positions pos ..) are veri, rows (hin[t], toks[t]) at positions p0 + t: K/V into the window, HH = the head's, EB (the embeddings) and hin -> HH (the head's output rows); K/V of rows p0 .. in (+1 more)

### Community 38 - "Community 38"
Cohesion: 0.15
Nodes (18): build(), ChunkKernels, enabled(), _exchange(), feed(), _kernel_text(), _port(), Prompt reading in chunks: the matrix products of up to KINDI_CHUNK prompt tokens (+10 more)

### Community 39 - "Community 39"
Cohesion: 0.13
Nodes (9): _K, MTPDraft, Multi-token prediction: the MTP-head drafter (tensor-core path).  KINDI_SPEC=mtp, The MTP head on the main model's card. It drafts with the main model's own outpu, the main model read tokens without its head (a prompt): the head's history start, after a main-model pass with the head: rows 0 .. n-1 (positions pos ..) are veri, rows (hin[t], toks[t]) at positions p0 + t: K/V into the window, HH = the head's, EB (the embeddings) and hin -> HH (the head's output rows); K/V of rows p0 .. in (+1 more)

### Community 40 - "Community 40"
Cohesion: 0.15
Nodes (18): bench(), check(), main(), Tests for the 2-bit ternary GEMM: packing, the tiled reference, the scales, and, On a machine with a device, compare the kernel with the reference; otherwise the, What the on-the-fly unpack costs next to the multiply, on this CPU.      Both, The 32-bit view must not reorder fields: little-endian words, byte 0 in the low, Compile for a target without a device: the frontend, the matrix path and the loa (+10 more)

### Community 41 - "Community 41"
Cohesion: 0.13
Nodes (13): check(), claims(), Coverage, family(), ids(), ranges(), Coverage of a reference set: which benchmark task ids it actually holds, against, one line naming what is wrong, for a FAIL or a WARNING - empty families are not (+5 more)

### Community 42 - "Community 42"
Cohesion: 0.18
Nodes (18): cos_sim(), curve(), layer_of(), measure(), out_err(), probe_for(), quantise_at(), kindi drift: what the ternary quantiser costs, per tensor and by depth.  Reads (+10 more)

### Community 43 - "Community 43"
Cohesion: 0.18
Nodes (17): compare(), correctness(), _f(), fixture(), lib(), main(), pack_pair(), One matrix, one activation vector, two decoders, one process - pinned and paired (+9 more)

### Community 44 - "Community 44"
Cohesion: 0.14
Nodes (9): driver(), hip_lib(), _HipAsCuda, _out(), The GPU driver behind Kindi's launch plans and graphs: libcuda on NVIDIA, libamd, libamdhip64 with the argument types Kindi uses, the object behind a ctypes.byref(...) argument, the CUDA driver names Kindi calls, each forwarded to HIP (+1 more)

### Community 45 - "Community 45"
Cohesion: 0.19
Nodes (16): classify(), _gate_of(), _keep_of(), main(), _mb(), merge(), _no_gate(), _pct() (+8 more)

### Community 46 - "Community 46"
Cohesion: 0.18
Nodes (14): _block(), check(), main(), Assertions over the measured behaviour of the note's block, plus the corrected r, A per-sequence mask must stop each row after its own loop count, and leave what, `halt=None` and an all-False mask are the same computation, so nothing above cha, The two dispatches must agree on the answer and differ by 8x in arithmetic - the, _set_quantise() (+6 more)

### Community 47 - "Community 47"
Cohesion: 0.2
Nodes (15): align_and_fuse(), align_and_fuse_expert_family(), _assignment(), check(), _fisher(), _hungarian(), _permute(), Check the expert-family merge as specified, and a version that keeps its invaria (+7 more)

### Community 48 - "Community 48"
Cohesion: 0.24
Nodes (14): _arg(), check(), kl_stream(), main(), Is the 32-block scale's end-to-end gain over the head scale resolvable across th, the fp16 arm's greedy walk: the prompt, then `ntokens` tokens the fp16 cache cho, KL(fp16 || arm) at the decisions of `toks` from index `keep_from` on, both engin, the per-prompt means, the paired difference and its interval, resampling prompts (+6 more)

### Community 49 - "Community 49"
Cohesion: 0.24
Nodes (14): _apply_chat_template(), classify_failure(), dataset_sha256(), _load_preamble_ids(), _pack_dir(), _pack_eos_ids(), Best-effort failure attribution from row fields (and optional arm ntokens)., Token-by-token generation that watches the decoded stream live.      If enable_t (+6 more)

### Community 50 - "Community 50"
Cohesion: 0.18
Nodes (9): load(), Read a torch zip-format `.pt` state dict with NumPy alone (no torch install)., a stand-in class whose __name__ is the storage type, so persistent_load can look, {tensor name: ndarray}. bfloat16 storages come back as their raw uint16 bits (ca, bfloat16 bits -> float32 (exact), anything else through astype(float32), _storage_type(), _Tensor, _Unpickler (+1 more)

### Community 51 - "Community 51"
Cohesion: 0.25
Nodes (12): _funcscreen_from_runs(), _load_json(), lossless_gate(), main(), _paired_nll(), _prepost_from_runs(), Mechanical evaluator for autoresearch lossless-conversion loops.  Runs/compares, Write one auditable status row for a gated experiment / sidecar run. (+4 more)

### Community 52 - "Community 52"
Cohesion: 0.21
Nodes (10): as_mat(), build_pool(), gemv(), main(), pool_path(), Run the batched expert-paging pipeline instead of modelling it: is B=8 where str, one expert's bytes -> the pair codes and scales the kernel reads, without a copy, Write `experts` packed expert matrices (pair codes then scales) so the reads are (+2 more)

### Community 53 - "Community 53"
Cohesion: 0.24
Nodes (6): Byte shards and the manifest that makes them auditable.  A shard is the concat, Recompute every hash in the manifest. Returns (ok, list of problems)., read(), _sha(), ShardWriter, verify()

### Community 54 - "Community 54"
Cohesion: 0.19
Nodes (12): _artifact_path(), cli(), _commit(), local_smoke_run(), _now_ts(), Probes for the speculative decode path: pass cost, snapshot cost, rollback cost, the source commit (12 hex digits) or None: kindi/COMMIT, which git archive fills, Tiny smoke to prove the sidecar contract locally without running real model work (+4 more)

### Community 55 - "Community 55"
Cohesion: 0.22
Nodes (12): _argval(), _argval27(), content_of(), parse_tool_calls(), Chat template and tool calls for Ternary-Bonsai-2 Qwen3.5 models (template from, The Ternary-Bonsai-2-27B template. enable_thinking is a bool here (the template', -> (content before the first call, [OpenAI tool_calls])., bonsai27" or "qwen35" from a chat template text, a pack manifest dict or a pack (+4 more)

### Community 56 - "Community 56"
Cohesion: 0.23
Nodes (11): Chunk1Kernels, feed_batch(), feed_chunk(), _fold(), _gemm(), Prompt reading in chunks on the single-card engine (engine.py: the 2B, 4B and 9B, Feed prompt tokens: whole chunks (at least KINDI_CHUNK_MIN tokens) through feed_, the chunk buffers, before the engine fits its context into the free memory (+3 more)

### Community 57 - "Community 57"
Cohesion: 0.18
Nodes (11): compile_report(), environment(), gemm(), gemm_numpy(), Triton ternary GEMM: packed 2-bit weights, unpacked in registers, multiplied on, uint8 (N, K // 4) or int32 (N, K // 16) -> the int32 view the kernel reads., C = (A @ W^T) * scale_a[:, None] * scale_w[None, :] on the device `a` lives on., The same call on the host, so a caller can pick a path without branching on the (+3 more)

### Community 58 - "Community 58"
Cohesion: 0.22
Nodes (5): Lookup, Prompt-lookup drafting: propose the next tokens by finding the last n tokens ear, the draft length with the most expected tokens per step's time, given acceptance, up to kmax tokens that followed the longest earlier match of the text's end; [], a check pass kept j of n drafted tokens (the first rejected one, if any, counts

### Community 59 - "Community 59"
Cohesion: 0.25
Nodes (8): _cpus(), Layer, lib(), pool(), The routed experts of the DeepSeek-V4.1-Flash engine on the host CPUs: moe_cpu.c, start the thread pool once (the calling thread becomes thread 0, pinned to the f, the routed experts of one layer. gate, up: uint8 arrays of GGUF MXFP4 blocks [E], x [T, K] float32, ids [T, n] int32, weights [T, n] float32 -> [T, K] float32 (ro

### Community 60 - "Community 60"
Cohesion: 0.27
Nodes (10): available(), check(), _meminfo(), Host-RAM preflight for an engine load. Without swap, a host that runs short of R, (total, available) bytes from GlobalMemoryStatusEx on native Windows, else None, physical RAM in bytes (MemTotal, or GlobalMemoryStatusEx on native Windows), or, free RAM in bytes (MemAvailable, or GlobalMemoryStatusEx on native Windows), or, stop with a clear message when less than need + MARGIN bytes are free. KINDI_HOS (+2 more)

### Community 61 - "Community 61"
Cohesion: 0.25
Nodes (9): Diag, from_output(), _interpreter(), load(), pyright's diagnostics as an input to the pass.  The pass needs pyright for the, The command that runs pyright here, or None., (diagnostics, error). A missing pyright is an error string, not an exception: th, A saved `pyright --outputjson` file. Raises OSError/ValueError with a readable m (+1 more)

### Community 62 - "Community 62"
Cohesion: 0.29
Nodes (9): corr_dims(), ramp(), Rotary position tables, including the interpolation a checkpoint can ask for., the `[low, high]` pair index range over which the ramp goes from extrapolation t, 1 at a pair index at or below `low` (extrapolate), 0 at or above `high` (interpo, -> (cos, sin), each `[ctx][rope_dim / 2]`, the shape every kernel's rope reads, the table against its closed form, and the two properties a scaled table must ha, selftest() (+1 more)

### Community 63 - "Community 63"
Cohesion: 0.29
Nodes (3): Kindi tokenizer for SentencePiece (llama) vocabularies in GGUF files (Nanbeige 4, Append the ids of one fragment (spaces already U+2581) to out. The fragment star, SPM

### Community 64 - "Community 64"
Cohesion: 0.31
Nodes (9): _arg(), join(), load(), Where in a window does a format's NLL cost sit: a per-position profile of the pa, -> {position: (token, nats)}, the per-token trace a walk writes, least-squares slope of y on x, block bootstrap of the slope: resample contiguous blocks, refit, take the percen, _slope() (+1 more)

### Community 65 - "Community 65"
Cohesion: 0.27
Nodes (5): ensure_dataset(), generate(), load_jsonl(), Deterministic pre/post outcome dataset.  Items are JSONL records with verifiable, write_jsonl()

### Community 66 - "Community 66"
Cohesion: 0.28
Nodes (8): _base_row(), Load-time weight layouts (host side, before upload).  repack(): every ternary, Sm: [R, P] uint16 (fp16 bits) -> the GEMV scale layout, flat [R/16 * NPH * 32 *, In place on the host arrays. Returns {name: (rows, ne0)}., Before repack(): rebuild the head tensor's region (the tied token_embd, or a sep, reorder_head(), repack(), scales16()

### Community 67 - "Community 67"
Cohesion: 0.31
Nodes (8): _bytes(), plan(), kindi rco: which tensors to keep at full precision, under an exact byte budget., One line an operator can act on., Exactness where the table is small enough, feasibility everywhere, and the trade, Choose one format a tensor so the total size stays within `budget` and the summe, selftest(), summary()

### Community 68 - "Community 68"
Cohesion: 0.42
Nodes (8): bootstrap_mean_ci(), main(), _median(), paired_ratio_bootstrap(), Percentile bootstrap CI for mean of values (resample units = values)., Bootstrap CI for mean(numer_i / denom_i) over paired valid windows., sha256_file(), _trimmed_mean()

### Community 69 - "Community 69"
Cohesion: 0.22
Nodes (8): by_category(), The 40 fixed prompts the functional screen is scored on (masterplan P2).  Twenty, the prompt strings in order, which is the order the sweep reports them in, digest of the item set as scored: ids, kinds, prompts and declared facts, digest of the prompt set as scored: ids and texts, categories excluded, so a ren, category -> how many prompts it has, which the report quotes to show the set is, sha256(), texts()

### Community 70 - "Community 70"
Cohesion: 0.32
Nodes (5): _patched_module(), ptx_target(), Tensor-core (int8 mma.sync) products for sm_80+ cards, compiled at start like th, the PTX target for this card: PTX ISA 7.1 knows sm_80 and sm_86 only (ptxas: "PT, TCKernels

### Community 71 - "Community 71"
Cohesion: 0.39
Nodes (7): kindi verify-tier: are the kernel tiers actually the same computation?  The CP, (tokens, state, logits) of one two-token pass against two single steps, from the, _restore(), run(), _same_state(), _state(), _two_token()

### Community 72 - "Community 72"
Cohesion: 0.36
Nodes (7): bytes_per_token(), layer_ms(), main(), Does speculative routing help, or just move bytes? A per-token budget for paged, per-layer time in ms: prefetched stream + unhidden misses, every expert that must be read, prefetched or not, token_ms()

### Community 73 - "Community 73"
Cohesion: 0.38
Nodes (6): prompt_ids(), The Nanbeige 4.x chat template (from the GGUF), rendered directly: system / user, token ids as llama.cpp's server builds them: a leading BOS text in the template, render(), _tojson(), visible_text()

### Community 74 - "Community 74"
Cohesion: 0.48
Nodes (6): convert(), infer_outcome(), main(), parse_chatml(), Import ChatML-style traces (e.g. B: cleaned datasets) into prepost JSONL.  Conse, strip_think()

### Community 75 - "Community 75"
Cohesion: 0.4
Nodes (5): build(), find_vcvarsall(), Build kcpu.c into a native library on this machine: gcc + OpenMP elsewhere, MSVC, the newest Visual Studio install that has a VC toolset, or None, compile kcpu.c into <cache>/kcpu.dll (Windows) or libkcpu.so (elsewhere); return

### Community 76 - "Community 76"
Cohesion: 0.6
Nodes (5): compare_runs(), run_cli(), selftest(), _sum_kind(), summarize()

### Community 77 - "Community 77"
Cohesion: 0.5
Nodes (4): _load(), kindi bench-spec: speculative decode on real text, measured through the tokenize, the host's 1-minute load, printed with the result: this box is shared, and load, run()

### Community 78 - "Community 78"
Cohesion: 0.7
Nodes (4): _arg(), join(), Walk one pack out to a long position and score the tail, writing each scored tok, walk()

### Community 79 - "Community 79"
Cohesion: 0.6
Nodes (4): _arg(), float_list(), main(), Progressive/layerwise pruning orchestrator.  Staged plan generation and optional

### Community 80 - "Community 80"
Cohesion: 0.5
Nodes (1): Kindi prompt cache examples: four workloads against one OpenAI-compatible server

### Community 81 - "Community 81"
Cohesion: 0.5
Nodes (1): The same local name in two functions is two locations.

### Community 82 - "Community 82"
Cohesion: 0.67
Nodes (2): item_from_row(), score_row()

### Community 83 - "Community 83"
Cohesion: 0.67
Nodes (1): kindi fast-head: build the cluster file the fast (shortlist) output head needs.

### Community 84 - "Community 84"
Cohesion: 1.0
Nodes (2): main(), safe()

### Community 85 - "Community 85"
Cohesion: 1.0
Nodes (2): disposition(), main()

### Community 86 - "Community 86"
Cohesion: 0.67
Nodes (1): A parameter has no definite type; one later claim is enough.

### Community 87 - "Community 87"
Cohesion: 0.67
Nodes (2): Box, An attribute read into a name, then the attribute rewritten.

### Community 88 - "Community 88"
Cohesion: 0.67
Nodes (1): A narrowing guard and a literal agree.

### Community 89 - "Community 89"
Cohesion: 0.67
Nodes (1): A narrowing guard that the next assignment contradicts.

### Community 90 - "Community 90"
Cohesion: 0.67
Nodes (2): Counter, A class attribute's declared type: stated in the class body, not at this assignm

### Community 91 - "Community 91"
Cohesion: 0.67
Nodes (1): A pyright error about a call, which says nothing about assigned types.

### Community 92 - "Community 92"
Cohesion: 0.67
Nodes (2): Counter, pyright sees the attribute's declared type; the alias makes the finding reach bo

### Community 93 - "Community 93"
Cohesion: 0.67
Nodes (1): A guard describes the incoming value; assigning replaces it rather than reading

### Community 94 - "Community 94"
Cohesion: 1.0
Nodes (2): debug_one(), fn_from_prompt()

### Community 95 - "Community 95"
Cohesion: 1.0
Nodes (1): Rebinding a name to a different literal type.

### Community 96 - "Community 96"
Cohesion: 1.0
Nodes (1): The value arrives through an alias.

### Community 97 - "Community 97"
Cohesion: 1.0
Nodes (1): An annotation that a later value contradicts.

### Community 98 - "Community 98"
Cohesion: 1.0
Nodes (1): Rebinding within one type is not a contradiction.

### Community 99 - "Community 99"
Cohesion: 1.0
Nodes (1): A tuple unpack puts each element in its own class.

### Community 100 - "Community 100"
Cohesion: 1.0
Nodes (1): The same unpack, consistent.

### Community 101 - "Community 101"
Cohesion: 1.0
Nodes (1): An iteration variable, and a running total that never changes type.

### Community 102 - "Community 102"
Cohesion: 1.0
Nodes (1): Both branches of the conditional state the same type.

### Community 103 - "Community 103"
Cohesion: 1.0
Nodes (1): A dict entry rebound to another type: subscripts are not tracked.

### Community 104 - "Community 104"
Cohesion: 1.0
Nodes (1): None and then a value: a conflict, not an Optional.

### Community 105 - "Community 105"
Cohesion: 1.0
Nodes (1): A string method: the pass has no return type for it, so it makes no second claim

### Community 106 - "Community 106"
Cohesion: 1.0
Nodes (1): bool is a subtype of int; int is not assignable back to bool.

### Community 107 - "Community 107"
Cohesion: 1.0
Nodes (1): int first, then float: the later type is not assignable to the declared one.

### Community 108 - "Community 108"
Cohesion: 1.0
Nodes (1): An annotated name, an alias of it, and a value that breaks the annotation.

### Community 109 - "Community 109"
Cohesion: 1.0
Nodes (0): 

### Community 110 - "Community 110"
Cohesion: 1.0
Nodes (0): 

### Community 111 - "Community 111"
Cohesion: 1.0
Nodes (0): 

### Community 112 - "Community 112"
Cohesion: 1.0
Nodes (0): 

### Community 113 - "Community 113"
Cohesion: 1.0
Nodes (1): an asynchronous copy of a device array into pinned host memory, in stream order

### Community 114 - "Community 114"
Cohesion: 1.0
Nodes (1): top-k, then top-p, then the temperature: the order of llama.cpp's default sample

## Knowledge Gaps
- **617 isolated node(s):** `Prompt-lookup drafting: propose the next tokens by finding the last n tokens ear`, `the draft length with the most expected tokens per step's time, given acceptance`, `up to kmax tokens that followed the longest earlier match of the text's end; []`, `a check pass kept j of n drafted tokens (the first rejected one, if any, counts`, `Multi-token prediction: the MTP-head drafter (tensor-core path).  KINDI_SPEC=mtp` (+612 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Community 95`** (2 nodes): `c01_rebind_literal.py`, `Rebinding a name to a different literal type.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 96`** (2 nodes): `c02_alias_chain.py`, `The value arrives through an alias.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 97`** (2 nodes): `c03_annotation_vs_literal.py`, `An annotation that a later value contradicts.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 98`** (2 nodes): `c04_same_type_rebind.py`, `Rebinding within one type is not a contradiction.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 99`** (2 nodes): `c07_tuple_unpack.py`, `A tuple unpack puts each element in its own class.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 100`** (2 nodes): `c08_clean_tuple.py`, `The same unpack, consistent.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 101`** (2 nodes): `c12_for_loop_clean.py`, `An iteration variable, and a running total that never changes type.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 102`** (2 nodes): `c13_conditional_int.py`, `Both branches of the conditional state the same type.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 103`** (2 nodes): `c14_subscript_conflict.py`, `A dict entry rebound to another type: subscripts are not tracked.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 104`** (2 nodes): `c15_optional_none.py`, `None and then a value: a conflict, not an Optional.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 105`** (2 nodes): `c16_method_chain.py`, `A string method: the pass has no return type for it, so it makes no second claim`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 106`** (2 nodes): `c17_bool_then_int.py`, `bool is a subtype of int; int is not assignable back to bool.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 107`** (2 nodes): `c18_int_then_float.py`, `int first, then float: the later type is not assignable to the declared one.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 108`** (2 nodes): `c21_alias_annotation.py`, `An annotated name, an alias of it, and a value that breaks the annotation.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 109`** (2 nodes): `run.py`, `main()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 110`** (2 nodes): `bonsai_preamble.py`, `main()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 111`** (2 nodes): `_scratch_score_probe.py`, `pr()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 112`** (1 nodes): `upstream_dspine.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 113`** (1 nodes): `an asynchronous copy of a device array into pinned host memory, in stream order`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 114`** (1 nodes): `top-k, then top-p, then the temperature: the order of llama.cpp's default sample`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Engine` connect `Community 1` to `Community 0`, `Community 3`, `Community 4`, `Community 5`, `Community 6`, `Community 8`, `Community 78`, `Community 49`, `Community 30`?**
  _High betweenness centrality (0.100) - this node is a cross-community bridge._
- **Why does `Moepack` connect `Community 0` to `Community 1`, `Community 3`, `Community 4`, `Community 8`, `Community 79`?**
  _High betweenness centrality (0.079) - this node is a cross-community bridge._
- **Why does `GGUF` connect `Community 3` to `Community 0`, `Community 8`, `Community 2`, `Community 4`?**
  _High betweenness centrality (0.066) - this node is a cross-community bridge._
- **Are the 103 inferred relationships involving `Moepack` (e.g. with `Writer` and `kindi moeconv: a `qwen3moe` GGUF -> a Kindi pack the CPU engine can run, streame`) actually correct?**
  _`Moepack` has 103 INFERRED edges - model-reasoned connections that need verification._
- **Are the 89 inferred relationships involving `Engine` (e.g. with `Kernels` and `Engine`) actually correct?**
  _`Engine` has 89 INFERRED edges - model-reasoned connections that need verification._
- **Are the 91 inferred relationships involving `GGUF` (e.g. with `GLM-5.3-Flash (`glm5-next`) and MiniMax M3 (`minimax-m3`): recognise them, price` and `the role a tensor plays in its block, from its llama.cpp name; `other` when no r`) actually correct?**
  _`GGUF` has 91 INFERRED edges - model-reasoned connections that need verification._
- **Are the 53 inferred relationships involving `Ngram` (e.g. with `Cancelled` and `Openings`) actually correct?**
  _`Ngram` has 53 INFERRED edges - model-reasoned connections that need verification._