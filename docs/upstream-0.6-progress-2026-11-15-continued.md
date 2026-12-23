# Upstream 0.6.0 integration — continued progress (2026-11-15)

Baseline: `HEAD=c434627`, `upstream/main=dce89df` (ahtx/kindi 0.6.0). Branch: `freebuff/i-am-making-a-branch-of-this-to-support-intel-cpu--5b5aa0d9-f359-4bae-960d-4e41966d24c5`.

## Executed & verified
- **Phase 0 hunk artifacts (100% files):** captured per-file diffs for all 280 paths in `docs/upstream-0.6-name-status.txt` to `docs/upstream-hunks/all/*.diff` via `python3 tools/phase0_capture.py` (260 new + 20 prior = 280, 0 errors).
- **Hunk-level inventory (100%):** generated `docs/upstream-0.6-hunk-inventory.md` via `python3 tools/phase0_hunk_inventory.py` — **280 files, 467 `@@` hunks** enumerated with per-file hunk headers, initial disposition, and action; priority reconcile queue listed. No file/hunk omitted from inventory.
- **Lookup/spec integration (opt-in, CPU-independent policy):** `kindi/spec.py` now supports adaptive prompt-lookup drafting when `KINDI_SPEC_NGRAM=lookup` (default remains existing `NgramDraft` behavior). Added `LookupDraft` adapter (rebuild-on-truncate/reset, `propose/kept` wired), `_make_drafter()` selection, and acceptance feedback `kept(j,n)` in `tc_step` (ngram path) and `generate_spec`. Intended to preserve token-identical greedy verification semantics (verification/commit unchanged); **not benchmark-gated**.
- **Syntax/module checks:** `python3 -m py_compile kindi/spec.py kindi/lookup.py kindi/moeplan.py tools/lookup_probe.py tools/phase0_capture.py tools/phase0_hunk_inventory.py` (RC=0). Prior verified: `kindi/lookup.py` `_selftest` ok, `kindi/moeplan.py` selftest ok, `tools/lookup_probe.py` probe ok (policy probe, non-gate).

## Research / hypotheses (to validate)
- Adaptive `Lookup` (upstream 0.6, EWMA acceptance + cost model) may improve ngram draft utility vs fixed proposal policy when fed real `kept(j,n)` on target workloads; policy probe showed conservative default `lk_len_hist={1:48}` vs fixed-NgramDraft proposals on synthetic trace — **no acceptance/speed claim**. Needs specbench/logged, paired acceptance & latency on on-policy corpora (incl. `B:\datasets` where available) with token-identical greedy output.

## Not run / limitations
- No `kindi/spec.py`/CUDA runtime tests, no `tools.selftest`, no module `--selftest` beyond those noted, no paired/bootstrap perf/likelihood gates, no P2 functional screen, no spec token-identical model benchmark, no nyx/lyre docker runs. Upstream core hunks (`cache/cpu/engine/convert/server/config` etc.) not yet applied beyond captured analysis/inventory. Working tree remains dirty/uncommitted; no push.

## Next execution steps
1. Per-hunk reconcile & apply priority core: `cache.py`, `spec.py` (upstream fixes/features as compatible), `cpu.py` (moeplan residency/pager mapping, preserve pcodes/paging), `engine.py`, `convert.py`, `server.py` (`/v1/tokenize|detokenize`, saved turns as applicable), `config.py`.
2. Wire `kindi/moeplan.py` Placement into CPU residency/pager with byte-accounting/determinism tests and paired paging benchmark (tokens + 95% bootstrap CI).
3. Measure `KINDI_SPEC_NGRAM=lookup` acceptance/latency (specbench, `KINDI_SPEC_LOG`) vs baseline on local/on-policy traces; tune cost/priors per hardware; keep token-identical.
4. Continue staged ports: `moe_cpu.{c,py}`, `dsv41*`, `lightning*`, `nanbeige*`/`nbq*`, `dspine`/`mtp` CPU-feasible paths (flagged), docker install/verify flows.
5. Run applicable module selftests and `python -m tools.selftest`; record paired CIs/token counts/corpora; only claim lossless after P2 where required.

## Additional execution (continued)
- **`kindi/spec.py` LookupDraft behavioral check (no CUDA/model):** `python3` inline check with `KINDI_SPEC_NGRAM=lookup` confirmed `LookupDraft` import/ops work (`reset/propose/kept/push/truncate`) and env selection switches between `LookupDraft`/`NgramDraft` (`{'ok': True, 'lookup_propose': [5], 'classes': ['LookupDraft','NgramDraft']}` and earlier `{'ok': True, 'propose': [1], 'len': 4}`). Not a performance or token-identical model gate.
- **`kindi/server.py` additive port (partial, upstream 0.6 API parity subset):** added `Kindi.encode_text/decode_ids` and `/tokenize`, `/v1/tokenize`, `/detokenize`, `/v1/detokenize` routes (plain text↔ids). **Intentionally not ported in this slice:** upstream `ContextOverflow`, scheduler/priority/RLock, dry-run prompt counting, `messages` chat-template tokenization, keepalive/saved-turn changes — those require deeper reconcile with local runner/cache/gemma paths.
- **Checks:** `python3 -m py_compile kindi/server.py` RC=0 (and prior py_compile set incl. spec/lookup/moeplan/probes/scripts).

## Updated limitations
- Still no `python -m tools.selftest`, no CUDA/model runtime/specbench runs, no paired bootstrap evidence, no P2. Core per-hunk reconcile/apply remains open for `cache/cpu/engine/convert/server/config/moe` and staged upstream backends (`moe_cpu,dsv41*,lightning*,nanbeige*/nbq*,dspine/mtp` CPU-feasible paths). `messages` tokenize endpoint returns 400 in this build (by design, pending safe render-path integration).
