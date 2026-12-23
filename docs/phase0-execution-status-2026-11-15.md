# Phase 0 execution status (2026-11-15, continued)

## Verified baseline (this session)
- `git fetch upstream --tags` previously completed; `upstream/main=dce89df` (Kindi 0.6.0), `HEAD=c434627` on fork branch.
- `python -m tools.selftest` **125 ok, 1 skipped, 0 failed** (RC=0) after fixes in this session (prior run failed on cache regression + docs link; both resolved).

## Intentional code changes this session
- **`kindi/cache.py`**: major reconcile toward upstream 0.6 cache/turn behavior while preserving fork Runner spec API (`spec_begin/spec_next/spec_stop/_spec_log_write/_check_gate`) required by `kindi/server.py`, `kindi/speccheck.py`, `tools/specbench/*`.
  - Added `threading`, `PINNED`/`_host_ckpt`, `_set_host`, `_host_rows`, `_dir_bytes`, `Turns` (block-shared K/V turn persistence, background writer/GC/wait), and robust `_ram_bytes()` fallback.
  - Fingerprint/state updates (`tcp.cu`, `kv` fallback, `fd_ch`, `kexpf`), `_set_host`/`_host_ckpt` usage in openings/checkpoints/restores.
  - `Runner`: turn config/init (`turn_save/turn_keep/turn_disk_mb/turn_min`), `session/_boundary/_turn_saved`, refactored `_enforce` with `_victim/_drop_parked`, `_park` stores session and defers enforce, `prepare(..., session=None)` enforces after trim and can resume saved turns before opening-best, added `turn_end()` (boundary checkpoint capture/queue). **Not yet line-by-line audited as 17/17 upstream hunks closed.**
- **`kindi/server.py`**: minimal cache-contract wiring — pass `session` to `runner.prepare(...)` and best-effort `runner.turn_end()` in generation `finally`; fork spec stop/idle/spec-log flow preserved.
- **`kindi/config.py`**: upstream-additive defaults/keys merged (`turn_save/turn_keep/turn_disk_mb/turn_min`, `lookup`, `mtp_head`, `kv_cache`, `min_p`, `repeat_penalty`, `repeat_last_n`; `INT_KEYS/FLOAT_KEYS`; `model_name` includes `kindi_lightning`).
- **`kindi/convert.py`**: additive/guarded upstream-0.6 backend routing hooks (`lightning_cli`, `nanbeige_cli`) when modules are present; fork pack_format2/dscale/pcodes/rope/Q1/catalog/moeconv pipeline preserved (no destructive upstream simplification applied).
- **`docs/upstream-0.6-hunk-inventory.md`**: fixed relative link to `INSTALL.md` so `docs:links` passes.

## Verification
- `python3 kindi/lookup.py` → `lookup selftest: ok`; `python3 kindi/moeplan.py` → `moeplan selftest: ok`.
- `python3 -m py_compile kindi/cache.py kindi/server.py kindi/config.py kindi/convert.py kindi/spec.py kindi/lookup.py kindi/moeplan.py` (RC=0).
- Import/smoke: `from kindi import cache` ok; `import kindi.spec` ok; `config.load()` defaults include `turn_save=1, turn_keep=4, min_p=0.0`.
- `python -m tools.selftest` → **125 ok, 1 skipped, 0 failed**.

## Scientific/engineering notes (plan discipline)
- All claims here are compile/selftest/import-level; **no model/CUDA/specbench/on-policy performance or correctness claims** made without paired measurements (same tokens/order, per-token Δ, 95% block bootstrap, token count/corpus stated). P2 functional screen still required before any “lossless” claim.
- Fork improvements preserved by policy: moe-check/paging/pcodes/spec-log/gates/research tools (`tools/expert_merge`, `tools/specbench`, `tools/moe_requant`, `tools/funcscreen`/`astvalid`, `tools/rotq`, `tools/prepost`, `kindi/moeconv.py`, etc.). Upstream 0.6 modules not yet ported (`lightning*`, `nanbeige*`, `moe_cpu`, `dsv41*`, `nbq*`, `dspine`, `mtp`, etc.) remain queued.

## Next steps (priority, gated)
1. **Close `kindi/cache.py` 17-hunk audit:** line-check vs `docs/upstream-hunks/kindi_cache.py.diff`; validate `session/turn_end/boundary` interaction with fork `Runner.spec_*` and spec-log (server/speccheck/specbench paths). Add minimal fixes only + targeted checks.
2. **Core per-hunk reconcile (capability-preserving):** `kindi/spec.py` (34, selective/compatible with fork lookup opt-in and CPU-safe imports), `kindi/cpu.py` (4, preserve paging/pcodes/embed/spec/topo APIs), `kindi/engine.py` (9, selective), `kindi/convert.py` remaining (keep fork pipeline; integrate only compatible upstream fixes), `kindi/server.py` remaining (17), `kindi/config.py` (done), `kindi/moe.py` (keep moe-check). Run module `--selftest`/`py_compile` per slice.
3. **Model/runtime ports (flagged/CPU-feasible):** stage upstream 0.6 modules (`lightning*`, `nanbeige*`, `moe_cpu`, `dsv41*`, `nbq*`, `dspine`, `mtp`) with fork-compatible wiring; wire `kindi/moeplan.Placement` into CPU pager/residency (opt-in, deterministic, byte-accounted, contiguous `pcodes.bin`).
4. **Measurement gates (when model/data/hosts available):** token-identical spec checks for `KINDI_SPEC_NGRAM=lookup`, then paired acceptance/latency (specbench/on-policy `B:\datasets`, nyx/lyre N100 docker as requested) with 95% block-bootstrap CI and explicit token counts/corpus; paired paging benchmarks; P2 functional screen before “lossless” claims.
5. **Commit/push only on explicit user request.**

## Update (continued session, selftest-verified)

### Verified
- `python -m tools.selftest` → **133 ok, 1 skipped, 0 failed** (RC 0, 92.9s) after staging upstream modules and applying CPU-import guards.
- `python3 -m py_compile kindi/mtp.py kindi/dspine.py kindi/lightning_chat.py kindi/lightning_tokenizer.py kindi/nanbeige_chat.py kindi/spec.py kindi/cache.py kindi/config.py kindi/convert.py kindi/server.py kindi/hostram.py kindi/container.py kindi/moe_cpu.py kindi/spm.py` (RC 0 where run). Package imports OK for `kindi.mtp`, `kindi.dspine` on CPU/no-cupy host (guarded).

### Intentional changes (incremental)
- **Staged upstream 0.6 files (unwired, inert unless imported by new code paths):** `kindi/mtp.py`, `kindi/dspine.py`, `kindi/dspine.cu`, `kindi/tcp.cu`, `kindi/tcl.cu`, `kindi/f16p.cu`, `kindi/nbq_mtp.cu`, `kindi/mtp_heads.json`, `kindi/lightning_chat.py`, `kindi/lightning_tokenizer.py`, `kindi/nanbeige_chat.py`; plus earlier-staged `kindi/moe_cpu.py`, `kindi/moe_cpu.c`, `kindi/spm.py`, `kindi/container.py` (Windows `fcntl/msvcrt` lock compatibility).
- **Compatibility guards:** added `try/except ImportError` for `cupy` in `kindi/mtp.py` and `kindi/dspine.py` to preserve CPU-host importability/selftest behavior (no logic changes).
- **`kindi/cache.py` audit (partial closure):** confirmed already aligned in working tree for key items (`_set_host` replaces `_put`, `PINNED/_host_ckpt` in ckpt paths, `tcp.cu`/`kv` fallback/`fd_ch`/`kexpf` in fingerprint, `Turns`/turn-save structures, `turn_end` + `prepare(...,session)`/boundary/save-turn integration, fork `Runner.spec_*`/spec-log APIs preserved). **Not yet closed:** formal line-by-line signoff of all 17 upstream hunks vs `docs/upstream-hunks/kindi_cache.py.diff` (esp. upstream-only image/chunked-prefill flow differences must remain rejected unless fork-compatible and dependency-satisfied).

### Reconcile assessment
- **`spec.py` (34 hunks):** upstream diff is largely coupled to upstream-only CUDA/TC/Pascal/HP/auto-spec/`mtp`/`dspine` internals and makes `cupy` unconditional; wholesale merge is unsafe. Next pass must be per-hunk, keeping fork cupy-guard, `KINDI_SPEC_NGRAM=lookup` opt-in, spec-log/gating APIs, and token-identical behavior unless explicitly enabled and measured.
- **Not run (limitations):** no model/packs/CUDA, no `B:\datasets`, no lyre/N100 docker access, no running-experiment logs identified — therefore no token-identical spec/cache/paging checks, no paired 95% block-bootstrap CI measurements (token count/corpus not applicable), no specbench/on-policy acceptance-latency, no P2 functional screen, no OpenVINO GenAI or TokenSkipping experiments. No “lossless” claim beyond unmeasured likelihood is possible.
- **No commit, no push.**
