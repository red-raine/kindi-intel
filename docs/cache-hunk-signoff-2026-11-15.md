# `kindi/cache.py` upstream 0.6.0 hunk-intent signoff (2026-11-15)

**Source diff:** `docs/upstream-hunks/kindi_cache.py.diff` (17 hunks, `aedbf93..bdd4da8`).
**Current file:** `kindi/cache.py` (working tree, unreconciled-uncommitted state at HEAD `c434627` context).
**Gate:** `python -m tools.selftest` → 133 ok, 1 skipped, 0 failed (RC 0) on this tree (not re-run after this doc-only change).

## Contract to preserve (fork)
- `Runner.spec_begin/spec_next/spec_stop`, `_spec_log`/`_spec_log_write`, `_pending/_draft/_spec/_gate*` — **must remain** (specbench/speccheck/server/turn semantics depend on them).
- `opening_end`/`_boundary` handling consistent with fork behavior.
- No regression to token-identical spec claims (claims remain gated by paired/token-identical verification).

## Hunk-by-hunk intent signoff

| Hunk | Upstream intent | Current status | Decision |
|---|---|---|---|
| 1 (module doc/header) | Document saved turns; add `threading` import | Present: doc mentions saved turns; `threading` imported | **ADOPTED** |
| 2 (`_host_ckpt`, `PINNED`) | Pinned host checkpoint copies on WDDM/Windows/WSL2 (`KINDI_CKPT_PINNED`) | Present (`PINNED`, `_host_ckpt`) and used in ckpt save paths | **ADOPTED** |
| 3 (`_set_host` replaces `_put`) | In-place host→device copy without replacing arrays (CuPy `.set`, `np.copyto`) | Present as `_set_host`; restores/loads use it | **ADOPTED** (API rename reconciled) |
| 4 (`_ARITH`) | Add `tcp.cu` to fingerprinted arithmetic inputs | `tcp.cu` included in `_ARITH` | **ADOPTED** |
| 5 (`engine_fingerprint`) | Record `kv`, `fd_ch`, `kexpf` env/engine state | Fields present in fingerprint | **ADOPTED** |
| 6 (Openings load) | Use `_set_host` for M/conv restores | Uses `_set_host` | **ADOPTED** |
| 7 (`_host_rows`, `_dir_bytes`, `Turns`) | Disk-backed per-conversation turn cache with block sharing, background writer, GC/budgets, restart resume | `Turns` class implemented; `turns` instantiated in `Runner.__init__` with `turn_save/turn_keep/turn_disk_mb/turn_min` | **ADOPTED** (intent) — behavioral parity vs upstream should be validated with integration/soak tests when assets available |
| 8 (`_State` / `_ram_bytes`) | Cross-platform RAM sizing via `kindi.hostram` | Uses `from kindi import hostram; hostram.total()` fallback | **ADOPTED** |
| 9 (`Runner.__init__`) | Init `turns`, `session`, `_turn_saved`, keep slot; **upstream removes** `_draft/_pending/_spec` init here | Turn/session fields present; fork **retains** spec state fields and methods (`spec_begin` etc. still defined later) | **ADAPTED/KEPT** (fork spec API preserved alongside turn-save) |
| 10 (`_save_ckpt`) | Use `_host_ckpt` for host copies | Uses `_host_ckpt` for non-slot path | **ADOPTED** |
| 11 (`_enforce`, victim/GC) | Free only memory-owning copies; session-aware parked eviction order; avoid dropping just-parked conversation (issue #26) | `_enforce`, `_victim`, `_drop_parked` logic present with ref-counting/session awareness | **ADOPTED** (intent) — edge cases (shared copies, park_max, multi-session) need targeted tests |
| 12 (`_set_state`, `_park`) | `_set_host`, record `session`, defer enforce after park trim | Present (`P['session']=self.session`, enforce deferred as per comment) | **ADOPTED** |
| 13 (`prepare` signature/body) | Add `session` param, track `_boundary`, integrate saved-turn resume before opening/prompt read, update LCP/start/trim/enforce flow, better cancel message | `prepare(..., session=None)` present; sets `self.session`, `_boundary`, attempts `turns.best/load` and falls back; enforce after trim | **ADAPTED** — must preserve `opening_end` semantics and fork callers; token-identical reuse behavior remains to be gate-verified with assets |
| 14 (end-of-prepare / flow) | Minor flow adjustments around reading | Integrated in current implementation | **ADOPTED (structural)** — verify with selftest + integration |
| 15 (`turn_end` added) | Save state at message boundary (generation-prompt start checkpoint) for next-turn resume; background write | `turn_end()` implemented, uses `_boundary` checkpoint or current state with `turn_min`/dedupe | **ADOPTED** — correctness depends on boundary matching chat template; needs runtime verification |
| 16 (`step` position) | Keep `step` | Present | **KEPT** |
| 17 (spec methods removed upstream) | Upstream removes `spec_begin/spec_next/spec_stop/spec_log/gating` from cache Runner | Fork **keeps** full spec methods (`spec_begin`, `spec_next`, `_spec_log_write`, `_check_gate`, `spec_stop`) and token-identical rollback semantics | **REJECTED removal / KEPT FORK** — required by fork contract |

## Open verification items (cannot be closed without assets/runtime)
- [ ] Token-identical behavior: plain greedy step vs spec pass (where enabled) unchanged; turn-save/resume does not alter generated tokens for identical prompts/sessions.
- [ ] Saved-turn correctness across restart/session boundaries (boundary alignment with chat template, no stale/wrong resume).
- [ ] Parking/eviction/refcount correctness under multi-session and constrained budgets (issue #26 class regressions).
- [ ] Pinned checkpoint behavior on Windows/WDDM and CPU engine (`_set_host`/`np.copyto` path) — `PINNED` env override respected.
- [ ] `KINDI_SPEC_LOG` and spec gating still function as before (fork behavior preserved).

## Conclusion
The 17 hunks’ **intents are largely adopted/adapted** while **fork spec APIs are intentionally retained** (upstream’s spec removal not taken). Structural signoff is **provisional-pass** given existing `tools.selftest` green; runtime correctness claims remain **unverified** pending integration/token-identical/specbench gates.
