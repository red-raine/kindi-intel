# EXP-001-gateway-smoke

Restored `tools/prepost`, `tools/minion_lab`, `tools/autoresearch_eval.py` from canonical
`/e/viber_coding/freebuff/kindi-fork` into this worktree (byte-identical after mirror), fixed a real
parser bug, and proved the restored harness is importable and deterministic on the qwen3moe control
pack (`kindi-qwen3moe-control-absmean`).

This card's job: prove, step by step, that the downstream sidecar tooling on this branch still runs
the prepost harness end-to-end on the control pack, that paired comparisons are computable, and that
the numbers are recorded — **not** to claim model quality on the control pack. The control pack is a
ternary re-quantisation of a non-ternary source (requant_mse 1.2e-4) and carries no lossless claim; it
exists so the P2/prepost screen has arms to run.

## Contract

- Paired gates only: same tokens/order/arms, per-token/per-item delta, 95% block-bootstrap CI.
- Perplexity is not an acceptance test until a P2/prepost gate with stored outputs exists.
- Never compare deltas across corpora; match quantisation when comparing; report checks not run as
  limitations.
- Big artifacts under `B:/models/scratch`; this repo's artifact references point there; arm JSONs stay
  on the worktree-local side and are untracked.

## Status

`open`.

## Design

Harness/contract check, same pack both arms, deterministic, greedy, `ntokens=20`, seed `1337`,
`--no-stop-on-eos`, `--no-chat-template`, `--no-thinking`, `--no-reset-to-greeting`, on
`B:/models/scratch/kindi-qwen3moe-control-absmean`.

## Arm lineage (same pack, same flags, same seed, same order; control vs baseline)

- arm001 / arm002: control vs baseline, **limit 2** (n=2). Both fail identically. Per-item paired
  delta on score mean 0.0000, 95% block bootstrap (block=1, iters=2000, seed=7): CI
  [0.0000, 0.0000], not resolvable, n=2.
- arm003 / arm004: control vs baseline, **limit 10** (n=10). Same dataset hash
  `525366f4debd75b1...`, same flags, same id order. Both fail all 10 items identically across all
  four categories. Per-item paired delta mean **0.0**, CI **[0.0, 0.0]**, **not resolvable**, n=10.
  Recorded: `B:/models/scratch/paired-qwen3moe-control-vs-baseline-lim10.json`.
- arm005: control, **limit 20**, same pack/flags/seed. 20 items, pass 0/20, dataset sha
  `704c7fd1ad411e4d...`. Run in ~512.4 s.
- arm006: baseline, to be run. The clean paired replication of arm005 is arm006, a same-size,
  same-dataset, same-order baseline arm. Arm005 vs arm004 is only a 10-item overlap pairing
  (`paired-qwen3moe-control005-vs-baseline004-overlap10.json`, delta mean 0.0, CI [0.0, 0.0],
  not resolvable, n=10 overlap).

## Running notes

- `run_arm(pack, items, ntokens=20, ctx=None, limit=20, apply_chat_template=False, enable_thinking=False,
  reset_to_greeting=False, stop_on_eos=False)` is the canonical arm call; dataset built from seed 1337;
  first N items taken by `limit`.
- Windows host; `subprocess.run(capture_output=True, text=True)` used for arms; stdout redirected is
  block-buffered, so arm JSON is written explicitly, not read back from a pipe.
- cp1252 console quirk: printing model-output CJK chars throws `UnicodeEncodeError`; arm rows are read
  in binary mode and decoded utf-8; prose summaries kept ASCII-safe.

## Limitations

- Same pack vs same pack: degenerate by construction. Both arms fail identically, so the paired CI is
  degenerate. This is a harness/contract check, not a model verdict.
- Control pack itself does not solve these prompts at `ntokens=20` (pass rate 0% on every arm). Any
  paired delta on this pack with these flags is expected to stay 0 until the pack or the prompt
  regime changes.
- Qualitative deliverable for this EXP card is not yet established; this card is the restore +
  deterministic paired replication scaffolding.

## Next

Run the paired replication arm006 (20 items, same pack/flags/seed/order as arm005), then the paired
delta artifact. After that, move off the same-pack degenerate regime: a real control vs a real variant,
enough items for the CI to be meaningul or to stay openly degenerate with a stated reason.
