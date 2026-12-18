# Graph Report - C:\Users\myste\AppData\Local\Temp\kindi-114  (2026-12-18)

## Corpus Check
- 225 files · ~805,729 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 6275 nodes · 14478 edges · 114 communities detected
- Extraction: 82% EXTRACTED · 18% INFERRED · 0% AMBIGUOUS · INFERRED: 2557 edges (avg confidence: 0.5)
- Token cost: 0 input · 0 output

## God Nodes (most connected - your core abstractions)
1. `GGUF` - 551 edges
2. `Kernels` - 245 edges
3. `GraphDrafter` - 141 edges
4. `CardCache` - 125 edges
5. `Experts` - 113 edges
6. `LightningBackend` - 112 edges
7. `Engine` - 83 edges
8. `RequestError` - 80 edges
9. `Sampler` - 78 edges
10. `Engine` - 75 edges

## Surprising Connections (you probably didn't know these)
- `Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (GGUF qwen35moe) on the CPU alone, with n` --uses--> `GGUF`  [INFERRED]
  C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\a3b_cpu.py → C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\gguf.py
- `KINDI_A3B_EXPERTS: ram (repacked into RAM), file (read in place from the mapped` --uses--> `GGUF`  [INFERRED]
  C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\a3b_cpu.py → C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\gguf.py
- `the separate MTP head file for a model without a built-in one: KINDI_FNCPU_MTP (` --uses--> `GGUF`  [INFERRED]
  C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\a3b_cpu.py → C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\gguf.py
- `qwen35moe on the CPU: the interface of kindi.fn_cpu.Model (forward, logits, draf` --uses--> `GGUF`  [INFERRED]
  C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\a3b_cpu.py → C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\gguf.py
- `the expert store (kindi/xstore.c) over the main layers' experts: a RAM cache of` --uses--> `GGUF`  [INFERRED]
  C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\a3b_cpu.py → C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\gguf.py

## Communities

### Community 0 - "Kernels, GraphDrafter, CardCache"
Cohesion: 0.01
Nodes (249): _Access, _CAI, CardCache, _Prop, The card's expert cache for the Flash-Next card engine (kindi.qwen4exp_gpu): slo, The adaptive policy has no indices for the permanently backed fetch slots., the decode starts: the tails get card memory again; the experts their slots held, a long prompt read needs the memory: the copies in flight finish, the tails' exp (+241 more)

### Community 1 - "GGUF, Usage, MoESpec"
Cohesion: 0.01
Nodes (282): Extract Prism ML's Bonsai 2.5 27B NextN block into Kindi's MTP head format.  C, both_accept(), choose_backend(), convert(), phase_bytes(), kindi convert: supported Ternary-Bonsai PTQ1_0 GGUF -> Kindi weight pack. Exact, a file that the K / I-quant engine and the dense engine can each load and serve, The engine that runs this GGUF. In this order: (1) a catalog model, found by the (+274 more)

### Community 2 - "LightningBackend, RequestError, Sampler"
Cohesion: 0.02
Nodes (250): Admission, _body(), RateLimiter, Admission limits in front of the server (PR #63, atimelessrage): a cap on the re, (status, body): OpenAI's error body, or Anthropic's on /v1/messages (busy is its, at most per_min requests per key in any window_s seconds, 0 when the request may go now (and counts it), else the whole seconds until it m, ASGI middleware. running(): the decode slots (requests that run at once); the ca (+242 more)

### Community 3 - "nvidia_cards, Shards, convert"
Cohesion: 0.01
Nodes (216): `kindi verify` for an Intel Arc pack (backends kindi_arc and kindi_arc_inkling):, Add llama.cpp's top-2 log-probability gap at each expected token to a Ternary-Bo, gap2(), gate(), main(), prefill(), Kindi on Vulkan, Ternary-Bonsai: the token gate against the shipped llama.cpp re, speed() (+208 more)

### Community 4 - "Engine, TPEngine, PackError"
Cohesion: 0.02
Nodes (160): _affinity(), _arm64(), _build(), _build_cmd(), _cache_key(), check_features(), _compiler_flags(), _count_core_records() (+152 more)

### Community 5 - "Engine, LfmEngine, BPETokenizer"
Cohesion: 0.02
Nodes (101): BPETokenizer, _digit_split(), _is_l(), _is_n(), _is_other(), pretoken(), Byte-level BPE tokenizers for GGUF files whose pre-tokenizer is a Llama-3-style, \\p{N}{1,3}, isolated: digit groups and the text between them (+93 more)

### Community 6 - "draw_dash, utf8_to_w, click"
Cohesion: 0.04
Nodes (188): add_check(), add_commit(), add_dhit(), add_dialog(), add_hit(), add_proc(), add_range(), add_server() (+180 more)

### Community 7 - "Graph, tc_step, DSpine"
Cohesion: 0.02
Nodes (123): _direct(), DSpine, feat_kernel(), fits(), _Fk, kernels(), Lin4, _mapped() (+115 more)

### Community 8 - "now, dsv_init, dsv_forward"
Cohesion: 0.03
Nodes (131): amax_n(), attention(), attn_combine(), attn_entries(), attn_item(), attn_split_item(), blk_dot(), combine_item() (+123 more)

### Community 9 - "Model, ThinkSorter, Engine"
Cohesion: 0.02
Nodes (87): _expert_mode(), Model, _mtp_file(), Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (GGUF qwen35moe) on the CPU alone, with n, the expert store (kindi/xstore.c) over the main layers' experts: a RAM cache of, the next-layer predictor's record (and the store's counters in nvme mode) since, the main output head's rows for the draft vocabulary (kindi/qwen4exp-draft-vocab, the head's decoder layer (tensors pre + name in tt) as layer nl (+79 more)

### Community 10 - "TPDecoder, GraphDecoder, Model"
Cohesion: 0.02
Nodes (91): base_of(), family(), _get(), install_state(), live(), pi_dir(), pi_providers(), probe() (+83 more)

### Community 11 - "UI, Store, build"
Cohesion: 0.03
Nodes (73): create(), current_agent(), roster(), status(), Dialogs, fields: [(key, visible label, default)], with a visible primary action., context(), embedder() (+65 more)

### Community 12 - "Model, ArcEngine, MatBF"
Cohesion: 0.03
Nodes (53): ArcEngine, Advance Qwen4 before a prompt snapshot without its unused output head., a copy of the Gated DeltaNet and conv states at self.pos (the backend's copy at, the interface of lightning.Engine over qwen35.Model: pos, ctx, logits, reset, pr, drop the drafted tokens the server has not used: the model goes back to self.pos, Read ids at position start and return the greedy next token., list, ExpMat (+45 more)

### Community 13 - "Toml, connect, main"
Cohesion: 0.03
Nodes (80): Agent, backups(), base_url(), _child(), ClaudeCode, Codex, connect(), ConnectError (+72 more)

### Community 14 - "Decoder, DenseEngine, DenseRef"
Cohesion: 0.03
Nodes (68): classify_divergences(), convert(), is_dense(), model_id(), kindi convert for the common dense families (backend "kindi_dense"): Llama 3.x,, a file of a dense family this backend runs (convert.choose_backend asks after ev, chosen[i]: the token a speculative run emitted at position i; plain[i]: the plai, _cu() (+60 more)

### Community 15 - "Engine, Gate, _log"
Cohesion: 0.03
Nodes (59): _accepts(), ContextOverflow, _distribution(), Engine, find_encoding(), Gate, _Held, _hold() (+51 more)

### Community 16 - "Turns, _Slot, Openings"
Cohesion: 0.03
Nodes (55): _dir_bytes(), engine_fingerprint(), _free_device_pool(), _host(), _host_ckpt(), _host_many(), _host_rows(), _host_state() (+47 more)

### Community 17 - "Ops, TensorFile, Shard"
Cohesion: 0.04
Nodes (36): build_fast_head(), ctypes_ptr(), EmbeddingPipeline, inspect_model(), Kernels, Ops, _ptx_module(), Kindi-owned Gemma 4 GGUF reader and CUDA primitives. (+28 more)

### Community 18 - "kc_prefill, gdn, gemv"
Cohesion: 0.05
Nodes (77): attn(), attn_pre(), conv_silu(), delta_rule(), embed(), exp_v(), f2h(), ffn() (+69 more)

### Community 19 - "qx_block, qx_down_rows, qx_codes"
Cohesion: 0.05
Nodes (73): _copy_plan(), cpus(), _default_cpus(), lib(), _mem_available(), _nodes_of(), Q_nbytes(), qx_add_layer() (+65 more)

### Community 20 - "run_layer, h2f, run_forward_internal"
Cohesion: 0.05
Nodes (73): amax32(), attn_worker(), do_clip(), do_control(), do_convolve(), do_mix(), f2h(), fp16_to_f32_soft() (+65 more)

### Community 21 - "run_job, moe_run, futex"
Cohesion: 0.04
Nodes (54): barrier(), _cpus(), decode32(), dn_group(), dn_grp(), fast_rows8(), fp16_round(), futex() (+46 more)

### Community 22 - "plan, RangeReader, Source"
Cohesion: 0.05
Nodes (73): cache_lookup(), cache_path(), cache_record(), check_convert(), classify(), _clip(), compare(), _compress() (+65 more)

### Community 23 - "Model, Weights, card"
Cohesion: 0.05
Nodes (60): allrun(), bf16r(), card(), check(), _cmp(), decodecheck(), fake(), _ids() (+52 more)

### Community 24 - "gm_decode, kf_rows, rows_any"
Cohesion: 0.06
Nodes (70): act_buf(), big_alloc(), big_alloc_h(), bind_here(), block_bytes(), decode_block(), env_huge(), f16() (+62 more)

### Community 25 - "attn, moe, gdn"
Cohesion: 0.07
Nodes (53): attn(), attn_group(), attn_head(), attn_multi(), attn_pair(), chunk(), decode_row(), dot8() (+45 more)

### Community 26 - "issue, xs_acquire, take_slot"
Cohesion: 0.05
Nodes (50): attn_convert(), attn_head(), attn_run(), attn_setup(), exp_neg(), now_s(), npu_add(), npu_attn() (+42 more)

### Community 27 - "probe, discover, _merge_lspci"
Cohesion: 0.05
Nodes (68): arch_of(), _bdf_from_card(), discover(), eligibility_reason(), eligible(), _feature_map(), fits(), _int() (+60 more)

### Community 28 - "Model, VkEngine, PMat"
Cohesion: 0.05
Nodes (26): the interface of lightning.Engine over vk.bonsai.Model: pos, ctx, logits, reset,, Read ids at position start and return the greedy next token., a copy of the Gated DeltaNet and conv states at self.pos, VkEngine, Model, PMat, Kindi on Vulkan (experimental): the Ternary-Bonsai models (qwen35 GGUF, PTQ1_0 m, layer 0's intermediates for tokens ids from position 0: {name: float32 array} (a (+18 more)

### Community 29 - "_call, Device, compile_cl"
Cohesion: 0.06
Nodes (41): int, Buf, cache_dir(), _call(), _ck(), compile_cl(), _Desc, Device (+33 more)

### Community 30 - "Model, Mat, attn_options"
Cohesion: 0.06
Nodes (28): attn_options(), gi_options(), Mat, Model, Qwen3.8-27B (GGUF qwen35, Q4_K_M: Q4_K and Q6_K blocks) on an Intel Arc card, wi, one or more K-quant matrices of the same type and width, stacked by rows, gemmb with the weights' bf16 operand built by integer ops (st: the activation su, the prompt product on bf16 activations xb [T][K] (the matrix units) (+20 more)

### Community 31 - "Device, Buf, Graph"
Cohesion: 0.05
Nodes (33): MemoryError, RuntimeError, Buf, choose(), describe(), Device, fence_timeout_s(), GpuHang (+25 more)

### Community 32 - "Device, Buf, Kernel"
Cohesion: 0.06
Nodes (25): Buf, Device, Graph, Kernel, _kinds(), main(), Module, A stand-in for kindi.arc.ze.Device without a card (a test aid): it keeps no memo (+17 more)

### Community 33 - "Model, Q8M, visits"
Cohesion: 0.1
Nodes (18): Model, Q8M, Inkling 2 Mini (GGUF inkling2_loop) on an Intel Arc card, every weight on the ca, Keep original prompt weights and expand only the decode down matrices' four-bit, an F32 or BF16 tensor as fp32 on the card, an F32 tensor in host memory (fp32, flat), out row q * sq + t * st: the mix of token t with query q, visit il of layer ip; nblk blocks before it; returns the block count after it (+10 more)

### Community 34 - "Main, Say, Invoke-Wsl"
Cohesion: 0.19
Nodes (45): Act(), Add-WindowsItems(), Ask(), Enable-DockerDesktopIntegration(), Enable-Wsl(), Enable-WslElevated(), Get-Distros(), Get-DistroVersion() (+37 more)

### Community 35 - "_Parser, _NFA, _TooDeep"
Cohesion: 0.1
Nodes (18): _depth_limit(), from_string(), _NFA, parse(), _Parser, A branch would need more recursion levels than KINDI_GBNF_MAX_DEPTH allows., The rules that can reach themselves - the ones that are unrolled per level., Thompson construction over labels ("ch", char) / ("range", ...) / ("any",). (+10 more)

### Community 36 - "physical_cpus, default_cpu_list, physical_cores"
Cohesion: 0.08
Nodes (43): _allowed(), big_cpus(), _capacity(), _capped(), cores_used(), cpu_quota(), _darwin_perf_cores(), default_cpu_list() (+35 more)

### Community 37 - "PF, lib, attn_prefill"
Cohesion: 0.08
Nodes (32): attn_ok(), attn_prefill(), bias_tc_ok(), cuda_build(), db_ok(), fa_smem(), FaArgs, gdn_chunk() (+24 more)

### Community 38 - "Store, Sessions, _Dense"
Cohesion: 0.11
Nodes (19): add_routes(), _backend(), cli(), _Dense, fingerprint(), fp_id(), _nbytes(), NotSupported (+11 more)

### Community 39 - "reserve, F16Kernels, _wrappers"
Cohesion: 0.08
Nodes (35): build(), ChunkKernels, _cublas(), enabled(), _exchange(), f16_gemm_ok(), f16_prompt(), F16Kernels (+27 more)

### Community 40 - "Model, _Keyed, _View"
Cohesion: 0.09
Nodes (18): _Keyed, main(), merge(), Model, plan(), CPU reference forward pass for sensenova_loop GGUF files (SenseNova-Loop-9B), fp, the fused GGUF tensors under the names of the qwen35 reference (cached fp32 row, the GGUF block number of physical layer l (+10 more)

### Community 41 - "main, fits, auto"
Cohesion: 0.11
Nodes (35): auto(), _avail(), check(), check_claims(), describe(), _fast_link(), fits(), _free() (+27 more)

### Community 42 - "cpu_report, probe, cpu_extras"
Cohesion: 0.09
Nodes (29): _cap(), card_features(), cpu_extras(), cpu_report(), _from_smi(), _int(), kindi_paths(), main() (+21 more)

### Community 43 - "disk_read, probe, load_or_probe"
Cohesion: 0.11
Nodes (31): _buffered_read(), _bytes(), _cuda(), disk_read(), load_or_probe(), load_rates(), main(), _median() (+23 more)

### Community 44 - "_setup_gpu_env, log, cmd_chat"
Cohesion: 0.11
Nodes (24): duration(), main(), parse_time(), parser(), _append_chat(), cmd_bench(), cmd_cards(), cmd_chat() (+16 more)

### Community 45 - "JsonGrammar, _node, grammar_from_schema"
Cohesion: 0.09
Nodes (17): grammar_from_schema(), json_object_grammar(), _json_text(), JsonGrammar, _node(), _object_node(), A schema-ordered JSON automaton. States are small tuples; advance() copies., Character sets this state accepts for any length.          ``str`` and ``akey` (+9 more)

### Community 46 - "Stop, prepare, log"
Cohesion: 0.14
Nodes (29): _catalog(), _checked(), _current(), _download(), _free_bytes(), _gpu_kind(), log(), log_nvrtc() (+21 more)

### Community 47 - "Stream, event, _json"
Cohesion: 0.14
Nodes (20): event(), _json(), messages(), new_id(), one_system(), The chat templates take one system message, first. Responses clients send severa, Responses function tools are flatter than chat-completions tools., Translate a Responses request body into a chat-completions body.      Unknown (+12 more)

### Community 48 - "Ref, deq, gate"
Cohesion: 0.14
Nodes (18): clip(), conv(), deq(), gate(), main(), mix(), nbytes(), Inkling 2 Mini (GGUF inkling2_loop) in numpy fp32: the reference of the Arc port (+10 more)

### Community 49 - "_module, _stream, prepare"
Cohesion: 0.13
Nodes (27): add_rms_q8(), _cc(), check_pass(), enabled(), gemm(), mm(), _module(), prepare() (+19 more)

### Community 50 - "LoopDecoder, LoopGPU, generate_graph"
Cohesion: 0.12
Nodes (9): generate_graph(), LoopDecoder, LoopGPU, SenseNova-Loop-9B (sensenova_loop GGUF) on one card: Kindi's qwen35 layers (the, one-token steps of LoopGPU as one CUDA graph: static caches per execution (atten, the eager state after a prompt (st of LoopGPU.logits) -> the static caches, feed tok at the next position; return the logits [vocab] (a static buffer), greedy: the prompt on the eager path, then n - 1 graph steps (+1 more)

### Community 51 - "CallGrammar, _Reader, parse_call"
Cohesion: 0.11
Nodes (12): CallGrammar, parse_call(), prepare_messages(), Gemma 4 tool calls and thinking: the OpenAI messages in, the model's markup out., call:NAME{...}' -> (NAME, arguments dict), the model's reply -> (content, reasoning, [OpenAI tool_calls]). A call that is c, a copy of the OpenAI messages that the Gemma 4 template accepts: tool-call argum, The syntax of one Gemma 4 tool call, checked one character at a time, for constr (+4 more)

### Community 52 - "Telemetry, Nvml, amd_sysfs"
Cohesion: 0.12
Nodes (20): amd_sysfs(), bus_key(), cuda_pci(), for_card(), _load(), _NvMem, Nvml, _NvPci (+12 more)

### Community 53 - "QMatrix, _launch, _cu"
Cohesion: 0.12
Nodes (18): _cu(), _cuc(), embed_f16(), _launch(), launch_f16(), _module(), QMatrix, Quantized-resident matrices for the dense families: the file's own Q8_0, Q4_K an (+10 more)

### Community 54 - "ma_cache_new, envf, ma_box_layout"
Cohesion: 0.1
Nodes (13): envf(), envi(), ma_al(), ma_box_layout(), ma_box_serve_pass(), ma_cache_exclude(), ma_cache_exclude_layer(), ma_cache_free() (+5 more)

### Community 55 - "attach, _GpuHandle, _compile_gpu"
Cohesion: 0.12
Nodes (22): _align16_split(), attach(), _attach_fa(), _balanced_split(), _bind(), _compile_gpu(), _compile_gpu_hip(), _compile_ptx_arch() (+14 more)

### Community 56 - "Monitor, _bus, parse"
Cohesion: 0.11
Nodes (17): _cupy(), curve_positions(), kindi bench: generation speed at several context positions, prompt-reading speed, the positions of the generation curve that fit a ctx-token context (each step ta, run(), _bus(), Monitor, parse() (+9 more)

### Community 57 - "_f16, _grids, _signs"
Cohesion: 0.16
Nodes (23): decode(), _f16(), _grids(), _iq2s(), _iq3s(), _iq3xxs(), _iq4nl(), _iq4xs() (+15 more)

### Community 58 - "Translator, ev, BadRequest"
Cohesion: 0.16
Nodes (14): BadRequest, error(), ev(), from_openai_error(), message_id(), The Anthropic Messages API (POST /v1/messages, /v1/messages/count_tokens) over K, OpenAI stream lines in, Anthropic events out; also keeps the whole message for a, the events for one line of the chat stream (+6 more)

### Community 59 - "env_vars, config_keys, render"
Cohesion: 0.16
Nodes (22): _cell(), config_keys(), _default_cell(), _default_text(), env_vars(), _environ(), _getenv(), _group_above() (+14 more)

### Community 60 - "ArcInklingEngine, backend"
Cohesion: 0.14
Nodes (7): ArcInklingEngine, backend(), Kindi's server on the Intel Arc engine for Inkling 2 Mini (backend "kindi_arc_in, [T, vocab] float32 softcapped logits of ids (read at pos, or the current positio, the server backend for an Arc Inkling pack, read ids (at pos); progress(n): tokens read so far, after each prompt chunk (the, Read prompt rows whose logits the chat backend will never consume.

### Community 61 - "hip, hip_lib_path, _rocm"
Cohesion: 0.16
Nodes (21): _agent_gfx(), compile_code_object(), enabled(), _gfx_from_override(), hip(), _hip_include(), hip_lib_path(), host_flags() (+13 more)

### Community 62 - "feed_chunk, _Part, _gemm"
Cohesion: 0.15
Nodes (16): Chunk1Kernels, feed_batch(), feed_chunk(), _fold(), _gemm(), _gemm1(), _gemm_mma(), _Part (+8 more)

### Community 63 - "_HipAsCuda, driver, libcuda"
Cohesion: 0.12
Nodes (13): driver(), hip_lib(), _HipAsCuda, libcuda(), libcuda_name(), _out(), The GPU driver behind Kindi's launch plans and graphs: libcuda on NVIDIA, libamd, the NVIDIA CUDA driver library (OSError if there is none). A new handle each cal (+5 more)

### Community 64 - "_cgroup_limit, available, _cgroup_usage"
Cohesion: 0.17
Nodes (19): available(), _cgroup_dirs(), _cgroup_limit(), _cgroup_usage(), check(), _meminfo(), Host-RAM preflight for an engine load. Without swap, a host that runs short of R, (total, available) bytes from GlobalMemoryStatusEx on native Windows, else None (+11 more)

### Community 65 - "MTPDraft, _K"
Cohesion: 0.13
Nodes (9): _K, MTPDraft, Multi-token prediction: the MTP-head drafter (tensor-core path).  KINDI_SPEC=m, The MTP head on the main model's card. It drafts with the main model's own outpu, the main model read tokens without its head (a prompt): the head's history start, after a main-model pass with the head: rows 0 .. n-1 (positions pos ..) are veri, rows (hin[t], toks[t]) at positions p0 + t: K/V into the window, HH = the head's, EB (the embeddings) and hin -> HH (the head's output rows); K/V of rows p0 .. in (+1 more)

### Community 66 - "make, sim, _HostDev"
Cohesion: 0.22
Nodes (15): bf16(), check(), deq(), expert_rows(), _HostDev, main(), make(), rand_raw() (+7 more)

### Community 67 - "b2, TCKernels, _patched_module"
Cohesion: 0.15
Nodes (14): b2(), ga100(), lane(), pascal(), _patched_module(), ptx_target(), Tensor-core (int8 mma.sync) products for sm_80+ cards, compiled at start like th, sm_80 (A100 / CMP 170HX): the cards where the five-trit and IQ3 decode arithmeti (+6 more)

### Community 68 - "load, Config, _bonsai25_mtp"
Cohesion: 0.18
Nodes (13): _bonsai25_mtp(), _candidates(), Config, load(), pack_home(), Kindi configuration.  Precedence (later wins): built-in defaults < config file, Bonsai 2.5 27B with its MTP head in the pack (python -m kindi.bonsai25_mtp) on a, the folder that holds models/ and packs/ for PACK (/data for /data/pack-27b and (+5 more)

### Community 69 - "use, _cards, fits"
Cohesion: 0.21
Nodes (14): _cards(), _download(), engine_for_sha(), fits(), list_models(), model_dir(), The models Kindi runs: `kindi models` lists them and what fits this machine, `ki, resume a partial download, then check the sha256 (+6 more)

### Community 70 - "quantize_gguf, _read_str, _read_value"
Cohesion: 0.26
Nodes (14): _compile_helper(), _dense_imat(), _load_imatrix(), main(), _pack_str(), _pack_tensor_info(), quantize_gguf(), GGUF re-quantizer for Inkling-2-Mini (NVFP4 lossless-class & sub-4-bit IQ2_M / I (+6 more)

### Community 71 - "KMat, planes, dequant"
Cohesion: 0.16
Nodes (10): dequant(), KMat, planes(), quant256(), K-quant weights (Q4_K, Q6_K) on the Arc card: the plane repack of kindi/arc/kq.c, the planes of a [rows, K] tensor from its file bytes (uint8, rows * K / 256 bloc, fp32 [rows, K] from the file bytes, the activation quantization of k_quant256 in numpy: (int8 [.., K], fp32 scales [ (+2 more)

### Community 72 - "Drafter, _clone, _trim_attn"
Cohesion: 0.21
Nodes (9): _clone(), Drafter, _prompt_mark(), MTP drafting for Flash-Next on the card engine (kindi.qwen4exp_gpu.Model with mt, keep the first `keep` positions of an attention-only state (the head's), gm: kindi.qwen4exp_gpu.Model built with mtp=...; k: drafts per step; offset: the, the main model on ids (continuing st) -> (logits [T, V], or of the last last_n r, greedy, n new tokens -> (tokens, stats) (+1 more)

### Community 73 - "align, apply, _best_id_lcp"
Cohesion: 0.24
Nodes (12): align(), apply(), _best_id_lcp(), enabled(), _lcp(), piece_fn(), Find the cached prefix of a prompt by its text, not only by its token ids (1.0 i, T: the new prompt's ids; cands: token lists the cache holds (the active conversa (+4 more)

### Community 74 - "supported, tensor_cores, forced"
Cohesion: 0.18
Nodes (11): forced(), load_module(), Turing (sm_75) int8 tensor cores for the plan engine's tensor-core path (KINDI_T, True for an sm_75 device name of a TU10x part (one with int8 tensor cores), KINDI_TC_TURING=force: the Turing build on any card from sm_75 up (arithmetic ch, KINDI_TC_TURING=1 and a TU10x card, or KINDI_TC_TURING=force and any NVIDIA card, the module source with the Turing build switched on, compile for compute_75 with tc.py's loader: the PTX header says ISA 7.1 (m8n8k16 (+3 more)

### Community 75 - "apply, active, env_settings"
Cohesion: 0.2
Nodes (11): active(), apply(), dsv_prefill(), env_settings(), Turbo: the speed settings that are measured faster but do not give bit-identical, turbo on: KINDI_TURBO in the environment, else the config key turbo, the environment-variable settings of an engine, turbo on: set each of the engine's settings whose variable is not already set, a (+3 more)

### Community 76 - "health, _blank, note"
Cohesion: 0.25
Nodes (9): _blank(), health(), note(), Prompt-cache hit-rate counters for /health (1.0 item R1).  Every engine's "don, from the server's "done" info of a request (K: the Kindi server object), {engine: counters with the rates} (a copy), the /health field: the totals over every engine, and each engine's own counters, record() (+1 more)

### Community 77 - "main, plan_flashnext, qx_copies"
Cohesion: 0.22
Nodes (10): main(), plan_flashnext(), plan_pin(), qx_copies(), C1a/U1: what fits in this machine's RAM, before anything is downloaded or locked, -> (keep_nib, keep_down, room): the CPU experts' copies that fit in total bytes, -> dict(mode, lock_tables, note). avail: bytes of RAM available (hostram.availab, swap can take this process's pages: swap configured on the host and not set to 0 (+2 more)

### Community 78 - "check, check_torch, holders"
Cohesion: 0.25
Nodes (9): check(), check_torch(), holders(), U3: stop with a clear message when another process holds the GPU memory the mode, [(pid, process name, MiB)] of the other processes on the card with PCI bus id bu, None when need_mib fits in free_mib, else the message that says who holds the me, exit with code 3 and the message when the current CUDA device lacks need_mib of, the same for a torch.cuda device (Flash-Next) (+1 more)

### Community 79 - "G, layer0, had"
Cohesion: 0.33
Nodes (6): G, had(), layer0(), main(), A numpy reference of a Ternary-Bonsai model's layer 0 (a Gated DeltaNet layer) f, rms()

### Community 80 - "sig, attn, gdn"
Cohesion: 0.24
Nodes (10): attn(), gdn(), gdn_norm(), kv_bytes(), Numpy references for the Arc attention and Gated DeltaNet kernels (float64; the, gated causal attention of T new rows at positions pos0 .. pos0 + T - 1.     Qr, the Gated DeltaNet recurrence before its output norm, token by token.     X [T,, o * rsqrt(mean(o^2) + eps) * nw * silu(z), per (token, V head); Oraw / z [T, NV, (+2 more)

### Community 81 - "attach, wanted, _lib"
Cohesion: 0.27
Nodes (9): attach(), kv_changed(), _lib(), mem_available_mb(), Optional RK3588 NPU GEMMs for the Bonsai CPU engine's prompt reading (kindi/kcpu, None: off; "auto" or "require", the K/V cache was cleared or restored: the NPU's converted K/V tiles are stale, Put matrices on the NPU. arrays: {name: (W q2 codes, S scales)}. Returns {name: (+1 more)

### Community 82 - "scales16, repack, _base_row"
Cohesion: 0.28
Nodes (8): _base_row(), Load-time weight layouts (host side, before upload).  repack(): every ternary, Sm: [R, P] uint16 (fp16 bits) -> the GEMV scale layout, flat [R/16 * NPH * 32 *, In place on the host arrays. Returns {name: (rows, ne0)}., Before repack(): rebuild the head tensor's region (the tied token_embd, or a sep, reorder_head(), repack(), scales16()

### Community 83 - "bf16_to_f32, f32_to_fp8, fp8_to_f32"
Cohesion: 0.29
Nodes (6): bf16_to_f32(), f32_to_fp8(), fp8_to_f32(), uint16 BF16 bit patterns -> float32 (the low 16 mantissa bits are zero)., uint8 FP8 bit patterns -> float32 for ``FP8_E4M3`` or ``FP8_E5M2``., float32 values -> uint8 FP8 bit patterns for ``FP8_E4M3`` or ``FP8_E5M2``.

### Community 84 - "send, cleanup, ready"
Cohesion: 0.47
Nodes (3): cleanup(), ready(), send()

### Community 85 - "check_ctx, multi_card_ctx_limit"
Cohesion: 0.33
Nodes (5): check_ctx(), multi_card_ctx_limit(), Context limits that an engine applies before it reads a prompt (no torch here: t, OverflowError (the server's 400 context-length answer) when n more positions aft, 1.0: the context of the 27B over several cards (0: no limit). After a prompt of

### Community 86 - "Say, StopMonitor"
Cohesion: 0.4
Nodes (2): Say(), StopMonitor()

### Community 87 - "overflow, body"
Cohesion: 0.5
Nodes (4): body(), overflow(), The OpenAI error body every Kindi endpoint returns (PR #58, atimelessrage):, the body of a prompt that does not fit the context

### Community 88 - "_wheel_include, cuda_include"
Cohesion: 0.5
Nodes (4): cuda_include(), site-packages/nvidia/cuda_runtime/include (CUDA 12 wheels), or None, the first of: CuPy's CUDA root's include, /usr/local/cuda/include, the CUDA 12 w, _wheel_include()

### Community 89 - "_grid_source, lib"
Cohesion: 0.5
Nodes (4): _grid_source(), lib(), The CPU part of the host layers of the Nanbeige engine: nbq_cpu.c (AVX2, OpenMP), the IQ3_XXS codebook of nbq_grids.h as a C array

### Community 90 - "init, nbq_cpu_dot_idx, hsum8"
Cohesion: 0.7
Nodes (4): hsum8(), init(), nbq_cpu_dot_idx(), nbq_cpu_expand_idx()

### Community 91 - "_selected_attention, qx_prefill_qsa"
Cohesion: 0.4
Nodes (3): Tensor-core attention for selected keys during Flash-Next prefill., Use the same QSA positions as the reference, with grouped-query tensor-core prod, _selected_attention()

### Community 92 - "main, rand_raw, timed"
Cohesion: 0.6
Nodes (4): main(), rand_raw(), Arc device probe: the card, its read bandwidth, and the K-quant matrix-vector ke, timed()

### Community 93 - "_commit, __init__"
Cohesion: 0.5
Nodes (3): _commit(), Kindi Vulkan path (prototype): portable GPU compute for the Ternary-Bonsai produ, the source commit (12 hex digits) or None: kindi/COMMIT, which git archive fills

### Community 94 - "main, mark"
Cohesion: 0.67
Nodes (3): main(), mark(), Make windows/monitor/kindi.ico: the Kindi mark for the tray, the windows, the ex

### Community 95 - "moeprebuild"
Cohesion: 0.67
Nodes (1): kindi/arc/prebuild.py with the MoE engine's modules added (moe.cl plain and with

### Community 96 - "package"
Cohesion: 1.0
Nodes (0): 

### Community 97 - "kindi_release"
Cohesion: 1.0
Nodes (0): 

### Community 98 - "dense_ref"
Cohesion: 1.0
Nodes (1): cap: positions the K/V cache holds (the card decoder's graph needs a fixed one)

### Community 99 - "dsv41_server"
Cohesion: 1.0
Nodes (1): requests waiting for the engine (a warm-up and a turn save yield to them)

### Community 100 - "fn_cpu"
Cohesion: 1.0
Nodes (1): a float matrix kept in fp32 (fncpu.c fc_exact)

### Community 101 - "gbnf"
Cohesion: 1.0
Nodes (1): Automaton states in this grammar (a size diagnostic; the build itself is bounded

### Community 102 - "gbnf (2)"
Cohesion: 1.0
Nodes (1): Parse GBNF text. Raises ValueError on syntax errors and unknown rules.

### Community 103 - "gemma4_cache"
Cohesion: 1.0
Nodes (1): dropped host copies go back to the OS. A dropped cupyx.empty_pinned buffer retur

### Community 104 - "gemma4_cache (2)"
Cohesion: 1.0
Nodes (1): an asynchronous copy of a device array into pinned host memory, in stream order

### Community 105 - "inkling2_hip_host"
Cohesion: 1.0
Nodes (0): 

### Community 106 - "loop9b_ref"
Cohesion: 1.0
Nodes (1): the cache of execution v: a state dict whose per-layer entries are keyed by the

### Community 107 - "qwen4exp_gen"
Cohesion: 1.0
Nodes (1): the tokens of the drafted path's prompt snapshot (for the text match)

### Community 108 - "qx_gpu"
Cohesion: 1.0
Nodes (1): (split, rows per block) of k_dense8 for a matrix: few rows with long rows get se

### Community 109 - "qx_gpu (2)"
Cohesion: 1.0
Nodes (1): (split, rows per block) of the T-token kernels

### Community 110 - "qx_gpu (3)"
Cohesion: 1.0
Nodes (1): (code, rows per block) of k_dv8: code = split + 16 * RW (the kernel's lanes-a-ro

### Community 111 - "sessions"
Cohesion: 1.0
Nodes (1): The `- id:` line of an exported file, or None: tells a name collision from a re-

### Community 112 - "backend"
Cohesion: 1.0
Nodes (1): the logits of the last token (read back from the card on first use)

### Community 113 - "build"
Cohesion: 1.0
Nodes (0): 

## Knowledge Gaps
- **936 isolated node(s):** `http://host:port from any URL of a server (…/health, …/v1, or the base itself)`, `the servers in the Kindi installer's state file, as (label, base URL)`, `the OpenAI-compatible providers in Bridge's pi configuration, as (name, base URL`, `every known server once: (label, base URL, api key, source), the current one fir`, `the live state of one server; `online` is False when it does not answer` (+931 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `package`** (2 nodes): `package.ps1`, `Sha256()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `kindi_release`** (1 nodes): `kindi_release.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `dense_ref`** (1 nodes): `cap: positions the K/V cache holds (the card decoder's graph needs a fixed one)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `dsv41_server`** (1 nodes): `requests waiting for the engine (a warm-up and a turn save yield to them)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `fn_cpu`** (1 nodes): `a float matrix kept in fp32 (fncpu.c fc_exact)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `gbnf`** (1 nodes): `Automaton states in this grammar (a size diagnostic; the build itself is bounded`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `gbnf (2)`** (1 nodes): `Parse GBNF text. Raises ValueError on syntax errors and unknown rules.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `gemma4_cache`** (1 nodes): `dropped host copies go back to the OS. A dropped cupyx.empty_pinned buffer retur`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `gemma4_cache (2)`** (1 nodes): `an asynchronous copy of a device array into pinned host memory, in stream order`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `inkling2_hip_host`** (1 nodes): `inkling2_hip_host.h`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `loop9b_ref`** (1 nodes): `the cache of execution v: a state dict whose per-layer entries are keyed by the`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `qwen4exp_gen`** (1 nodes): `the tokens of the drafted path's prompt snapshot (for the text match)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `qx_gpu`** (1 nodes): `(split, rows per block) of k_dense8 for a matrix: few rows with long rows get se`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `qx_gpu (2)`** (1 nodes): `(split, rows per block) of the T-token kernels`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `qx_gpu (3)`** (1 nodes): `(code, rows per block) of k_dv8: code = split + 16 * RW (the kernel's lanes-a-ro`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `sessions`** (1 nodes): `The `- id:` line of an exported file, or None: tells a name collision from a re-`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `backend`** (1 nodes): `the logits of the last token (read back from the card on first use)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `build`** (1 nodes): `build.ps1`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GGUF` connect `GGUF, Usage, MoESpec` to `Kernels, GraphDrafter, CardCache`, `LightningBackend, RequestError, Sampler`, `nvidia_cards, Shards, convert`, `Engine, LfmEngine, BPETokenizer`, `Model, ThinkSorter, Engine`, `TPDecoder, GraphDecoder, Model`, `Model, ArcEngine, MatBF`, `Decoder, DenseEngine, DenseRef`, `Ops, TensorFile, Shard`, `qx_block, qx_down_rows, qx_codes`, `plan, RangeReader, Source`, `Model, Weights, card`, `Model, VkEngine, PMat`, `Model, Mat, attn_options`, `Model, Q8M, visits`, `Stop, prepare, log`, `Ref, deq, gate`, `LoopDecoder, LoopGPU, generate_graph`, `ArcInklingEngine, backend`, `make, sim, _HostDev`, `G, layer0, had`?**
  _High betweenness centrality (0.187) - this node is a cross-community bridge._
- **Why does `Kernels` connect `Kernels, GraphDrafter, CardCache` to `LightningBackend, RequestError, Sampler`, `PF, lib, attn_prefill`, `Stop, prepare, log`?**
  _High betweenness centrality (0.067) - this node is a cross-community bridge._
- **Why does `Experts` connect `Kernels, GraphDrafter, CardCache` to `GGUF, Usage, MoESpec`, `LightningBackend, RequestError, Sampler`, `qx_block, qx_down_rows, qx_codes`?**
  _High betweenness centrality (0.050) - this node is a cross-community bridge._
- **Are the 546 inferred relationships involving `GGUF` (e.g. with `Model` and `Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (GGUF qwen35moe) on the CPU alone, with n`) actually correct?**
  _`GGUF` has 546 INFERRED edges - model-reasoned connections that need verification._
- **Are the 129 inferred relationships involving `Kernels` (e.g. with `Stop` and `Entry point of the published Kindi images (python3 -m kindi.container [COMMAND .`) actually correct?**
  _`Kernels` has 129 INFERRED edges - model-reasoned connections that need verification._
- **Are the 134 inferred relationships involving `GraphDrafter` (e.g. with `DraftSampler` and `Engine`) actually correct?**
  _`GraphDrafter` has 134 INFERRED edges - model-reasoned connections that need verification._
- **Are the 104 inferred relationships involving `CardCache` (e.g. with `_CopyAttributes` and `_HipBlas`) actually correct?**
  _`CardCache` has 104 INFERRED edges - model-reasoned connections that need verification._