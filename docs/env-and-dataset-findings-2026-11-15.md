# Environment and dataset findings (2026-11-15)

User-provided unblocks applied this session: `ssh zcoder@lyre` works (BatchMode/key), `B:\datasets` is locally readable. No model packs/CUDA runtimes were executed; findings are inventory/probing only (no performance or correctness claims).

## 1. Lyre (N100) — probed via SSH

- **Host:** `zcoder@lyre` (Linux 7.0.0-28-generic, Ubuntu 24.04, x86_64). `zcode@lyre` denied (publickey/password).
- **CPU:** Intel(R) N100, 1 socket × 4 cores × 1 thread (4 logical), 700–3400 MHz scaling, **AVX2/AVX-VNNI/FMA/AES/SHA-NI** present, no AVX-512 (flags sampled). Good match for low-power AVX2 target.
- **Docker:** `/usr/bin/docker`, Docker 29.6.2 available; many images present (e.g. `alpine`, `python`-adjacent bases not explicitly listed but build possible from base images) — **tests/experiments on lyre must run in Docker** per requirement.
- **Workspace state:** no `*kindi*` paths and no `*.gguf`/`kindi_pack.json` found under `~` (maxdepth scan). No preinstalled kindi checkout/packs in home; reproducible runs will require shipping source + packs (or mounting) into a container, with recorded image digest, commit, model hash, env, and CPU/thread settings.
- **Implication for plan:** N100 track is feasible to run, but blocked on (a) containerized build/runtime recipe, (b) compatible model/pack artifacts, (c) dataset mount/copy strategy.

## 2. `B:\datasets` — relevant inventory for on-policy/spec/agent workloads

Root contains `AGENTS.md` (shared hub, agent-owned subfolders, decontam rules) and many domains. Promising for **on-policy/local domain n-gram/spec acceptance** and coding/agent-style prompts:

| Path | Size/sample | Format (observed) | Potential use | Caveats |
|---|---:|---|---|---|
| `trace-miner/rsi-candidates-20261021.jsonl` | 1,499 lines | JSON objects with task/problem/attempt/fix/verification/signals/provenance | Agent incident/repair traces; rich technical text, good for on-policy prompt distributions | Not raw chat prompts; needs extraction/templating into model prompts; provenance from `E:\vibe_coding\glm\master control\doing.md` |
| `traces/replays/replays.jsonl` (+ `replay_store/*.json`) | 5 lines (sampled small) | Replay records (prompt/model/response/seed/metadata) | Direct prompt/response pairs for replay-style eval | Very small set observed; verify full corpus before use |
| `traces/pipeline-smoke/events.jsonl`, `traces/spans/*.spans.jsonl`, `traces/or-stealth-ox-alpha/...` | small | Event/span/session traces | Structured agent/session mining examples | Smoke-scale in sampled dirs |
| `trace-miner/` (tools: `canon.py`, `ship.py`, `score.py`, adapters) | codebase | Python tooling + docs | Can help normalize/mine agent sessions into eval prompts if formats match | Read-only use of sources; follow trace-miner AGENTS rules |
| `mini-minion/gauntlet_2k.jsonl` | 2,000 lines | Coding/bug-investigation challenges (`prompt`, `source_files`, `test_suite_code`, `expected_tools`, etc.) | Coding-agent/domain prompts for spec acceptance & latency under tool-like coding tasks | Synthetic/structured; may not reflect target model's real token distribution |
| `mini-minion/coding_tool_helper_sft.jsonl` | 450 lines | Code/AST/tool-helper SFT samples | Coding prompt diversity | SFT format, short/structured |
| `local/smoke.jsonl`, `stage/p0_smoke.jsonl` | 3,000 each | Repeated/simple text records | Pipeline/sanity only, **not** for acceptance claims | Low diversity |
| `stage/p0_*`, `stage/chunk_*`, `raw/*` | large (many files, incl. reasoning/coding/therapy/book corpora) | JSONL shards/chunks | General-domain corpora for broader acceptance baselines | Must define on-policy vs off-policy splits; licensing/provenance per source; large volume requires sampling plan |
| `spine/spine_eval.jsonl`, `spine/spine_train.jsonl` | present | JSONL | Possible eval/train splits (inspect schema before use) | Unknown schema/size in this pass |
| `local/*.jsonl` (teach/SFT/KD variants) | present | JSONL | Domain/task prompt sources | Model-zoo specific; inspect relevance |

**Notable non-dataset artifact:** `wayfinder-ops-0.6b-q8_0.gguf` at dataset root (GGUF model file). Potentially useful for local CPU/N100 smoke experiments *if* compatible with target runtime/engine path; **compatibility and license/use constraints must be verified before any benchmark claim**.

## 3. How this maps to requested work

### "Build on-policy local domain set" (`B:\datasets`)
- **Hypothesis:** n-gram/lookup speculative acceptance rises when the draft context/table is conditioned on the same domain/task distribution as inference (on-policy), versus generic text.
- **Proposed method:** define target domain(s) (e.g. coding-agent/tool traces from `trace-miner`/`mini-minion`, or other `stage` subsets), sample fixed train/tune/held-out prompt sets with recorded hashes/counts/tokenization, build drafter state per config, evaluate on held-out only. Keep corpora separate (no cross-corpus Δ comparisons).
- **Gate:** token-identical greedy outputs vs plain baseline; report acceptance rate, drafted/accepted tokens, overhead, and **95% block-bootstrap CI** (same tokens/order, per-step/per-token units defined), token counts and corpus stated. "80% success" only if met on specified held-out set/model/config.
- **Blockers:** runnable kindi model/pack + specbench harness in target environment.

### "N100 on lyre ... always use docker"
- **Proposed method:** create minimal Dockerfile/run script (pinned base, build deps, non-root as needed) that mounts repo and dataset/model artifacts read-only where possible; run `python -m tools.selftest` subset relevant to CPU path, then fixed inference/specbench commands with `OMP_NUM_THREADS`/affinity controlled (N100 = 4 physical cores). Capture `/proc/cpuinfo`, `lscpu`, docker image id, commit, command, timings.
- **Gate:** reproducible command logs; correctness smoke before perf; paired comparisons on same container/image/config.
- **Blockers:** model/pack availability and container build permissions/time on lyre.

### "Optimize local CPU inference then add OpenVINO on i9 Ultra (OpenVINO Toolkit/GenAI, not model runner)"
- **Method:** baseline on current CPU path (bytes/token, tok/s, TTFT) → targeted low-risk optimizations (threading/affinity, paging/residency/hotset ideas per `moeplan`/masterplan, measured) → OpenVINO GenAI integration prototype on i9 Ultra for supported models with fallback behavior documented.
- **Gate:** token-identical greedy parity where applicable; paired A/B with variance/CI; document unsupported ops/quant paths. No claim from N100 results to i9 Ultra.
- **Blockers:** i9 Ultra host access + OpenVINO GenAI install/build + compatible model artifacts.

### "Fix any experiments we have running"
- **Finding:** no active process/log context provided in-session and lyre home shows no kindi jobs/artifacts; local working tree has many experiment JSON/txt artifacts but no live runner state identified. Need explicit paths/hosts/PIDs/logs or task identifiers to repair.

## 4. Immediate next actions (executable)
1. **Select & profile corpora:** sample/inspect schemas and token volumes for `trace-miner/rsi-candidates-20261021.jsonl`, `mini-minion/gauntlet_2k.jsonl`, `traces/replays`, and candidate `stage` shards; produce a small, hashed "on-policy eval seed" manifest (no large copies into git).
2. **Lyre Docker dry-run:** SSH to `zcoder@lyre` and prototype a container run mounting a minimal test payload (or repo sync strategy) to validate toolchain/docker constraints (no model required).
3. **Code-side:** continue Phase 0 per-hunk closure/matrices (`cache.py` signoff, `spec.py`/`cpu.py`/`engine.py`/`convert.py`/`server.py`) with selftest gates, preserving fork APIs.
4. **When model/pack available:** run token-identical baseline + specbench on chosen `B:\datasets` subset and record paired 95% bootstrap CIs.

## 5. Limitations
- No inference/benchmark executed; no tokens measured; no claims of acceptance, speedup, or losslessness.
- Dataset relevance to *kindi* target models is assumed plausible for agent/coding domains but unvalidated until tokenized and run through the actual engine.
- `zcode@lyre` inaccessible; only `zcoder@lyre` verified.
