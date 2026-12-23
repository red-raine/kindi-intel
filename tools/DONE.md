# Done log — tools/ (this branch)

Last updated: 2026-11-12.

This chronicle records what was actually done in `tools/` on this branch, with the numbers that
decided it, not a file list. Artifacts referenced here are large and live off-repo under
`B:/models/scratch`; the JSONs here point at them but do not contain them.

## Restored downstream sidecar tooling (EXP-001)

- Restored `tools/prepost`, `tools/minion_lab`, `tools/autoresearch_eval.py` from canonical
  `/e/viber_coding/freebuff/kindi-fork` into this worktree, then mirrored back so both sides are
  byte-identical.
- Ran module selftests: `python -m tools.prepost --selftest` passes; `python -m tools.minion_lab
  --selftest` passes. Full `python -m tools.selftest` times out at 120s here and was not used.
- `tools/prepost` fixed: `--reset-to-greeting` was handled as if `--preamble-json` were required; the
  arg was added right after `--preamble-json` in `tools/prepost/run_impl.py` so the harness can run
  either path. Worktree + canonical byte-identical.

## Prespost harness, same pack, deterministic, paired (EXP-001, continuation)

Control pack: `B:/models/scratch/kindi-qwen3moe-control-absmean` (qwen3moe mooconv output; ternary
re-quantisation of a non-ternary source, requant_mse 1.2e-4; no lossless claim — it exists so the P2
screen has arms to run).

Flags on every arm below (same as the contract): `ntokens=20`, `seed=1337`, `--no-stop-on-eos`,
`--no-chat-template`, `--no-thinking`, `--no-reset-to-greeting`, greedy. Dataset built deterministically
from seed 1337; `limit` takes the first N items in dataset order.

- **arm001 / arm002** (control vs baseline, n=2): both fail identically. Per-item paired delta on score
  mean 0.0000, 95% block bootstrap (block=1, iters=2000, seed=7): CI [0.0000, 0.0000], not resolvable,
  n=2. Degenerate by construction — same pack both arms.
- **arm003 / arm004** (control vs baseline, limit=10, n=10): both fail all 10 items identically across
  arithmetic/code/action_json/reasoning_outcome. Same dataset sha `525366f4debd75b1...`, same flags, same
  id order. Per-item paired delta mean **0.0**, CI **[0.0, 0.0]**, **not resolvable**, n=10.
  - arm003: control, limit 10, ntokens 20, seed 1337, seconds ~33.52, by_category
    `{"action_json":{"items":3,"passed":0,"rate":0.0},"arithmetic":{"items":3,"passed":0,"rate":0.0},"code":{"items":2,"passed":0,"rate":0.0},"reasoning_outcome":{"items":2,"passed":0,"rate":0.0}}`.
  - arm004: baseline, same pack/flags/seed/order as arm003, seconds ~38.91, same by_category pattern.
  - paired-delta record: `B:/models/scratch/paired-qwen3moe-control-vs-baseline-lim10.json`, 6507 B,
    delta_score_mean 0.0, ci [0.0, 0.0], resolvable False, items_paired 10, per-item deltas all 0.0,
    with dataset_sha256 + flags + ctx + ntokens parity asserted against both arms.
- **arm005** (control, limit=20, n=20): pass 0/20, dataset sha `704c7fd1ad411e4d...`, seconds ~512.436,
  ctx 57. by_category
  `{"action_json":{"items":3,"passed":0,"rate":0.0},"arithmetic":{"items":10,"passed":0,"rate":0.0},"code":{"items":4,"passed":0,"rate":0.0},"reasoning_outcome":{"items":3,"passed":0,"rate":0.0}}`.
  - Important: arm005 is 20 items from seed 1337, so its dataset sha differs from the limit-10 arms
    (arm005 sha `704c7fd1ad411e4d...` vs limit-10 sha `525366f4debd75b1...`). Arm005's first 10 ids
    `(reason-0158, action-0048, code-0202, reason-0044, arith-0235, arith-0226, code-0028, action-0066,
    arith-0018, action-0106)` match arm004's 10 ids exactly by construction. So arm005 can be paired with
    arm004 on their 10-item overlap only, not as a same-dataset 20-item pairing.
- **arm005-vs-arm004 overlap10** (control005 20-item vs baseline004 10-item, overlap only, n=10): delta
  mean **0.0**, CI **[0.0, 0.0]**, not resolvable, n=10 overlap, per-item deltas all 0.0.
  - record: `B:/models/scratch/paired-qwen3moe-control005-vs-baseline004-overlap10.json`, 1588 B.
  - written so arm005 is on record rather than silently dropped; this is an overlap pairing artifact, not
    the clean replication the session design calls for.
- **arm006** (baseline, limit=20, n=20): not yet run. This is the intended clean paired replication of
  arm005: same pack, same flags, same seed, same order, same dataset sha, same item count, so the paired
  delta is a same-dataset 20-item comparison instead of an overlap pairing.

## Interpretation

- All same-pack pairings on this control pack/flags are degenerate by construction (both arms fail
  identically, delta 0, CI covers zero). Recorded as such. This is a harness/contract check, not a model
  verdict.
- Arm005 also fails every item, so even the larger arm does not change the picture: the control pack at
  `ntokens=20` without chat template / thinking / eos stop does not solve these prepost prompts.

## Open

- arm006 not run; the next clean same-dataset paired replication is arm005 vs arm006.
- After that, move off the same-pack degenerate regime: a real control vs a real variant, enough items
  for the CI to be meaningful or to stay openly degenerate with a stated reason.
- P2 functional acceptance screen still not built; perplexity is not an acceptance test until it exists.

## Artifacts (off-repo, not committed; arm JSONs live on the worktree-local side and are untracked)

- `B:/models/scratch/prepost-qwen3moe-control-arm003.json`
- `B:/models/scratch/prepost-qwen3moe-baseline-arm004.json`
- `B:/models/scratch/paired-qwen3moe-control-vs-baseline-lim10.json`
- `B:/models/scratch/prepost-qwen3moe-control-arm005.json`
- `B:/models/scratch/paired-qwen3moe-control005-vs-baseline004-overlap10.json`
- `B:/models/scratch/kindi-qwen3moe-control-absmean/` (control pack dir; not in git)
- worktree-local, untracked: `prepost-qwen3moe-control-arm003.json`, `prepost-qwen3moe-baseline-arm004.json`,
  `prepost-qwen3moe-control-arm005.json`, plus run logs.

## Branch rules being followed here

- Paired gates only; CI covering zero stays open and is stated as such.
- No delta comparison across corpora; same pack/flags used for the same-pack pairing.
- Big artifacts off-repo; only the finding and the artifact path recorded here.
- This is a finding commit log, not a file-list commit.
