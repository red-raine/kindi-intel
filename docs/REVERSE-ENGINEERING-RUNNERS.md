# Reverse Engineering Runners (llama.cpp, AirLLM, Colibri, Strata)

Use `leanrea`/learnrea skill. Steal useful ideas, discard rest. Gate every change by evidence (token-identity, NLL, tokens/s).

## Targets
| Target | Focus | Notes |
|---|---|---|
| llama.cpp | GGUF, KV cache/layout, MoE offload/expert cache (`--moe-cache-mib`), speculative (ngram/MTP/DFlash/LiliCorr), backends/scheduling | Most transferable patterns; check recent PRs (KV FP4, expert cache, speculative) |
| AirLLM | Layer-wise loading, disk I/O | Simple but heavy I/O; see if applicable to paged MoE |
| Colibri | Expert streaming from disk, memory hierarchy (VRAM/RAM/SSD), pure C | Closest to our paged MoE goals (P6); inspect contiguous reads/caching |
| Strata | Expert caching/distribution, CPU/GPU split, speculative | Interesting for hybrid CPU/GPU on cluster |

## Triage process (learnrea)
1. **Map**: locate repos/binaries locally or clone read-only to scratch (`B:/models/scratch/re/`)
2. **Hot paths**: MoE dispatch/routing, expert loading/caching, KV management, I/O, threading
3. **Extract**: concrete designs (layouts, read-ahead, overlap, cache policies) with rationale
4. **Spike**: minimal implementation in kindi (behind flag), measure correctness + perf
5. **Decide**: keep if improves paired gates or enables something otherwise impossible; else discard with reason
6. **Document**: record in this file and commit findings

## Candidate ideas to test
- Contiguous expert layout + whole-expert pread (we have P6b partial) — compare to Colibri/llama.cpp approaches
- Expert LRU cache with size limits
- Overlapped I/O (Windows overlapped/ReadFile vs POSIX pread/io_uring) — measure, don't assume
- Thread placement/affinity (physical cores)
- KV cache quant/layout ideas (separate from weights)
- Speculative n-gram cache shape (P7)

## Findings log (from web research)
| Date | Target | Idea | Action | Result/Evidence |
|---|---|---|---|---|
| 2026-11-12 | llama.cpp | GGUF layout, KV cache quant, MoE expert cache (`--moe-cache-mib`), speculative (MTP/DFlash/LiliCorr/ngram) | Document patterns | GGML tensor engine, mmap weights, KV cache as tensors, expert caching up to ~2.2x, FP4 KV cache, reconfigurable runtime discussed. Transfer to kindi: expert cache policy, KV quant/layout. |
| 2026-11-12 | Colibri | Expert streaming from disk, treat VRAM/RAM/SSD as hierarchy, pure C | Compare to P6 paged fixture | Streams routed experts on demand; keeps hot experts cached; works on modest RAM by fetching from NVMe. Directly relevant to paged MoE (P6) - contiguous layout + pread + cache. |
| 2026-11-12 | Strata | Expert caching, CPU/GPU split, speculative decoding | Evaluate for hybrid | Focuses on responsive inference on gaming PC; caches hot experts on GPU, routes rest to CPU/RAM/SSD. Ideas for hybrid scheduling. |
| 2026-11-12 | AirLLM | Layer-wise loading | Assess applicability | Loads one layer at a time from disk; simple but I/O heavy. Less directly applicable than expert-level streaming for MoE. |

## Rules
- Read-only unless explicitly gated; no blind copying of large code blocks
- Token-identity required if changing execution path
- Measure on our hardware (Intel 9th-gen + B:/ vs C:/)
- Document kill reasons
