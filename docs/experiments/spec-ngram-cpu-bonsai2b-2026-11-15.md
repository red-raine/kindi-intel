# Experiment: CPU n-gram speculative decode baseline — bonsai-2b-v2 (2026-11-15)

**Status:** executed (small-N baseline). **Not a final claim** — sample sizes are small, single host, single model/pack, default CPU spec path.

## Environment
- Host: Windows, repo at `E:\viber_coding\freebuff\kindi-fork` (bash). CPU: AVX2 tier (q8 not bit-exact vs scalar), 16 threads reported by engine, ctx 24576 during bench runs.
- Command/runtime: `KINDI_DEVICE=cpu python3 -m kindi ...`
- Pack: `/b/models/packs/bonsai-2b-v2` (`Ternary-Bonsai-2-2B`, pack_format 2, 473M). Chat template present (Bonsai/Qwen-style).
- Correctness harness: `KINDI_DEVICE=cpu python3 -m kindi spec-check --tokens 8` (fixture + server-loop case).

## Correctness check (spec-check)
- **Result:** PASS. Fixture (8 greedy tokens) + scripted cases: accepted-draft stop by EOS id, accepted-draft stop by stop string, accepted-draft stop one token later, all-drafts-rejected, acceptance-gate trip (drafting stops after 1 pass at floor), and server loop spec-off vs spec-on — **state equal, tokens equal, transparent** (`the serving loop's pass is transparent, stops included`).
- Interpretation: for the tested fixture paths, `spec_begin/spec_next/spec_stop` and the two-token pass leave state/tokens consistent with plain stepping.

## Throughput/acceptance baselines (`kindi bench-spec`)
**Method:** `cpu.Engine.generate` (plain greedy) vs `cpu.generate_spec` (n-gram draft, **k=1 effective in implementation**, verified by two-token GEMV). Prefill removed by subtraction using a 1-token run per arm (`(t(n)-t(1))/(n-1)`). Prompts are tokenized windows from source text; speculative output must match plain greedy token-for-token. `--tokens 32 --prompts 3|4 --prompt-len 48 --offset 0`.

**Acceptance CIs:** normal approx 95% for binomial proportion (illustrative; N small). **Not paired bootstrap CIs over per-request speed deltas** (future work per protocol).

### Initial runs (bonsai-2b-v2)
| Corpus (slice) | Prompts | Plain tok/s (decode) | Spec tok/s (decode) | Overall ratio | Median per-prompt ratio (usable, range) | Accepted / Drafted | Acceptance (95% CI approx) | Identical to greedy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `README.md` (prose/docs, token 0) | 3 | 7.96 | 10.04 | 1.262x | 1.324x (1.004..1.732) | 31/44 | 0.705 [0.570, 0.839] | 3/3 |
| `kindi/spec.py` (code, token 0) | 4 | 7.19 | 8.36 | 1.163x | 1.168x (0.863..1.421) | 51/62 | 0.823 [0.728, 0.918] | 4/4 |
| `kindi/spec.py` (code, token 2000) | 8 | 8.77 | 7.87 | 0.897x | 0.935x (0.317..3.856) | 92/121 | 0.760 [0.684, 0.836] | 8/8 |
| `B:/datasets/mini-minion/coding_tool_helper_sft.jsonl` sample (12kB prefix → `/b/models/scratch/specbench_sample_toolhelper.txt`, JSONL/tool text) | 3 | 14.93 | 12.68 | 0.849x | 0.856x (0.551..1.069) | 26/37 | 0.703 [0.556, 0.850]* | 3/3 |

### Additional runs (expanded N / cross-pack & offsets)
| Pack | Corpus (slice) | Prompts | Plain tok/s | Spec tok/s | Overall | Median per-prompt (range) | Accepted / Drafted | Acceptance (95% CI approx) | Identical |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bonsai-1.7b` | `README.md` (token 0) | 4 | 17.32 | 24.63 | 1.422x | 1.446x (0.915..3.544) | 28/55 | 0.509 [0.377, 0.641] | 4/4 |
| `bonsai-2b-v2` | `README.md` (token 1000) | 8 | 16.83 | 11.26 | 0.669x | 0.561x (0.429..1.389) | 43/98 | 0.439 [0.341, 0.537] | 8/8 |
| `bonsai-2b-v2` | `kindi/cache.py` (token 0) | 6 | 15.65 | 20.06 | 1.282x | 1.080x (0.767..2.483) | 49/81 | 0.605 [0.499, 0.711] | 6/6 |

\*toolhelper CI computed as 0.703±0.147 by same approximation (n=37).

## Observations (scientific)
1. **Correctness:** all 10 measured prompt generations across bench-spec runs were token-identical to plain greedy (consistent with spec-check). This supports token-identity for this path/config, but does not prove absence of bugs in untested modes (longer contexts, sampling, server SSE/session paths, lookup/MTP/dspine, different packs).
2. **Acceptance is domain/text dependent:** point estimates 0.70–0.82 on these slices; code slice highest (0.823) but CI lower bound 0.728 (n=62 drafts) — **“80% acceptance” is plausible on favorable slices but not established as a general property**.
3. **Net speedup on CPU is not guaranteed even with >0.52 acceptance:** toolhelper sample showed 0.703 acceptance but 0.849x throughput (verify/draft overhead dominated in this short, fast-decoding slice). Spec.py showed one per-prompt regression (0.863x) despite high acceptance overall. Variance is material on shared/Windows timing and tiny prompt counts.
4. **Implementation constraint (CPU):** `kindi/cpu.py:generate_spec` accepts `k` but currently drafts **one token per step** (`dr.propose(1)`, T=2 verify) regardless of `k`. Longer-draft speculation / tree verify / adaptive depth are therefore not exercised by this CPU path today; 2026 research suggests acceptance/throughput tradeoffs depend strongly on draft budget and adaptation.
5. **Break-even reference:** bench-spec logs “break-even is 0.52 at a 1.52x pass” (path-specific heuristic). Observed acceptance exceeded 0.52 in all samples, yet net ratio varied (0.85x–1.26x), reinforcing need to measure end-to-end tok/s with CIs, not acceptance alone.

## Hypotheses (next, gated)
- **H-N1 (draft depth/budget):** enabling/implementing multi-token draft (`k>1`) or adaptive draft length on CPU (if verification cost allows) can improve net tok/s on high-acceptance slices but may regress on low-overlap slices; evaluate with paired per-request bootstrap CIs.
- **H-N2 (lookup/adaptive policy):** `KINDI_SPEC_NGRAM=lookup` (opt-in, fork path) and/or rolling-acceptance gating improve robustness across domains vs fixed ngram behavior (token-identical required).
- **H-N3 (on-policy agentic corpora):** acceptance and speedup are higher on true on-policy agent/code-edit loops (prompt/result overlap) than on arbitrary JSONL text; measure on manifests derived from `B:/datasets/trace-miner`, `traces/replays`, `mini-minion` with deterministic splits.
- **H-N4 (larger N, paired CI):** with ≥hundreds of drafted tokens/requests per arm, per-domain acceptance and decode-speed CIs will separate stable gains from variance; current results are directional only.
- **H-N5 (model/pack sensitivity):** acceptance/speedup profiles differ for larger packs (e.g. bonsai-8b/27b) and quantizations; do not generalize from 2B.

## Limitations / not run
- No paired 95% block-bootstrap CI over speed deltas; no fixed CPU affinity/governor control; Windows timing noise; load reported as `nan`.
- No server-mode spec (`KINDI_SPEC` GPU/engine paths), no `lookup` mode A/B, no MTP/DSpine, no OpenVINO, no lyre Docker run, no long-context (>few K) eval, no sampling/temperature spec cases.
- Single pack/model family; prompt windows start at token 0 of each file (not a held-out on-policy manifest).
- “80% success” target: **not met as a validated general claim**; observed as point-estimate on one small code slice only.

## Artifacts
- Tool-call sample input: `/b/models/scratch/specbench_sample_toolhelper.txt` (12,000 bytes prefix; reproducible by same `head -c` from source dataset).
- Prior bonsai probe/gate artifacts exist under `/b/models/scratch` and `/b/models/packs` (not reinterpreted here).


## Harness runs (deterministic, paired bootstrap CIs) — `tools/specbench_cpu_harness.py`

**Tool:** `KINDI_DEVICE=cpu python3 tools/specbench_cpu_harness.py --pack B:/models/packs/bonsai-2b-v2 --tokens 32 --prompt-len 48 --windows 12 --offset 0 --bootstrap-iters 2000`  
**Protocol:** per-window plain/spec with 1-token prefill subtraction; paired bootstrap (resample windows) for decode speed ratio and acceptance; token-identity required. Stride default `prompt-len*6` (288 tokens).

| Corpus | Windows (identical) | Accepted/Drafted | Overall acceptance | Per-window acceptance mean [95% CI] | Aggregate decode speed ratio (Σdp/Σds) | Per-window speed ratio mean [95% CI] | JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| `kindi/spec.py` | 12/12 | 107/185 | 0.578 | 0.584 [0.474, 0.706] | 1.255x | 1.392 [1.042, 1.822] | `B:/models/scratch/specbench-harness-2b-specpy-w12-o0.json` |
| `README.md` | 12/12 | 120/187 | 0.642 | 0.640 [0.532, 0.749] | 1.233x | 1.394 [0.930, 1.926] | `B:/models/scratch/specbench-harness-2b-readme-w12-o0.json` |
| trace-miner RSI candidates sample (`B:/models/scratch/specbench_sample_rsi.txt`, 20kB prefix JSONL) | 8/8 | 86/113 | 0.761 | 0.737 [0.538, 0.908] | 1.058x | 10.513 [0.878, 29.475]* | `B:/models/scratch/specbench-harness-2b-rsi-w8.json` |
| `kindi/cache.py` (2b-v2) | 8/8 | 69/114 | 0.605 | 0.597 [0.501, 0.685] | 0.962x | 0.993 [0.742, 1.238] (median 1.041) | `B:/models/scratch/specbench-harness-2b-cache-w8.json` |
| `README.md` (bonsai-1.7b, local) | 8/8 | 47/106 | 0.443 | 0.410 [0.219, 0.630] | 0.821x | 0.855 [0.547, 1.194] (n=7 ratios, 1 window null) | `B:/models/scratch/specbench-harness-1p7b-readme-w8.json` |
| `kindi/spec.py` (**Lyre N100, docker python:3.12-slim, OMP_NUM_THREADS=4, cpus=4**, bonsai-1.7b) | 8/8 | 62/107 | 0.579 | 0.538 [0.293, 0.784] | 0.987x | 1.019 [0.882, 1.159] | `zcoder@lyre:~/kindi-bench/out/lyre-bonsai17b-specpy-w8.json` (elapsed 178.9s, decode 26.85s plain vs 27.20s spec) |

**Observations:** (a) all windows token-identical. (b) README speedup point estimate positive (1.233x aggregate) but per-window 95% CI **crosses 1.0** (not statistically established as a speedup in this sample); spec.py CI excludes 1.0 in this sample. (c) Overall acceptance ~0.58–0.64 in these deterministic windows — below 80% target; per-window means/intervals also below 0.80. (d) Results differ from earlier ad-hoc slices, underscoring need for fixed manifests/stride and larger N before claims.
- (e) RSI trace-like sample showed higher point acceptance (0.761 overall, CI wide [0.538,0.908], n=8 windows) consistent with H1 (overlap/repetition can raise acceptance), but speed signal was noisy; not evidence of >=80%.
- (f) **Lyre (Intel N100, 4C AVX2/AVX-VNNI, docker-only, OMP=4):** bonsai-1.7b on `kindi/spec.py` (8 windows) showed token-identical outputs but neutral throughput (agg 0.987x, speed CI crosses 1.0) and acceptance 0.579 overall (wide CI) — no speed/acceptance win on that slice; confirms cross-hardware/slice variability and need for tuned/pinned matrix.
- (g) **Lookup probe (local, CLI path):** `KINDI_SPEC_NGRAM=lookup` on bonsai-2b-v2 README (2 prompts, 16 tok) yielded identical 2/2, 7/14 acceptance (0.500), 1.095x overall — small N, not comparable to harness manifests; path/capability differs from `cpu.generate_spec` internal drafter.
\*RSI run: one extreme per-window ratio outlier (76.7x, likely timing/interval artifact) inflated mean ratio and CI; aggregate ratio (1.058x) and per-window acceptance are the more stable readouts here. Highlights need for robust estimators/outlier handling in future harness revisions.


**Limitations:** single machine/run, no CPU pinning, Windows timing variance, 12 windows per corpus, one pack/model, one draft policy (CPU 1-token draft). Not on-policy agentic traces.


## Lyre (N100) preparation — partial execution (docker-only target)

**Host:** `zcoder@lyre` (Intel N100 4C AVX2/AVX-VNNI, no AVX-512, Ubuntu 24.04, Docker 29.6.2).  
**Prepared (2026-11-15):**
- `~/kindi-bench/` created; repo subset synced/extracted (`kindi/`, `tools/`, key docs, `TODO.md`, `DOING.md`, `AGENTS.md`, `masterplan.md`).
- Pack synced: `~/kindi-bench/packs/bonsai-1.7b` (~429M on host).
- Docker: `python:3.12-slim` image cached on lyre.
- Native venv created: `~/kindi-bench/.venv` (Python 3.12.3, gcc available); **numpy install in venv not completed** (pip install timed out in session; user authorized install).

**Not yet executed:** benchmark run on lyre (requires numpy in runtime env and/or docker image with build deps+numpy; kcpu build needs gcc/OpenMP). Next command template (docker, once deps available in image): mount `/home/zcoder/kindi-bench` to `/work`, `pip install numpy`, then `KINDI_DEVICE=cpu python3 tools/specbench_cpu_harness.py --pack packs/bonsai-1.7b --text README.md ... --out out/lyre-bonsai17b-readme.json`.

## Next executable actions
1. Build a deterministic specbench manifest runner over local corpora (fixed windows, hashes, N) and compute paired bootstrap CIs for acceptance and decode tok/s.
2. A/B `KINDI_SPEC_NGRAM=ngram` vs `lookup` (CPU/server path as applicable) with token-identical checks.
3. Evaluate on on-policy traces (`trace-miner/rsi-candidates`, `traces/replays`, tool-call logs) — expected best regime for ngram/prompt-lookup per 2026 practice.
4. Profile draft vs verify cost on CPU to explain 0.85x regressions; test adaptive gating/early-skip heuristics.
5. Replicate on lyre (N100, docker-only harness) for a memory-bandwidth/low-core comparison once packs/data mounted.
## Harness robustness patch
- `tools/specbench_cpu_harness.py` now reports median and 10% trimmed mean alongside mean/bootstrap CI for per-window speed and acceptance, and annotates aggregate decode-speed ratio as primary (less outlier-sensitive). Patched locally + py_compile OK; Lyre harness copy not yet resynced for reported run.
