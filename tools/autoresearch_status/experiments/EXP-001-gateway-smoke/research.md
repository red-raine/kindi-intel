# Research: Restore autoresearch/minion_lab/prepost tooling into this Intel-CPU worktree and prove downstream sidecar importability

## Goal
This Intel-CPU worktree forked from ahl/researched `ahtx/kindi` did not have `tools/prepost`, `tools/autoresearch_eval`, `tools/minion_lab` in `git ls-files` or any reachable ref. Restore them from the canonical kindi-fork source tree, verify byte-identity + importability + selftest, and prove a downstream MiniMinion / science-lab sidecar can import the gate tooling from this worktree.

## Success Metric
- **Metric:** importable (bool)
- **Target:** True
- **Direction:** maximize

## Constraints
- **Max iterations:** 1
- **Time budget per experiment:** 30 seconds
- **Pause for review every:** never
- **Evaluator:** `python -m tools.autoresearch_eval workspace-gateway-smoke gated ...`
- **Keep policy:** score_improvement
- **Guard:** big artifacts remain in `B:/models/scratch` / `tools/autoresearch_status/`; nothing new committed except findings
- **Noise runs:** 1
- **Min delta:** 0

## Current Approach
Byte-identical copy from canonical `/e/viber_coding/freebuff/kindi-fork/tools/` into this worktree's `tools/`, plus `tools/minion_lab/__main__.py` so `python -m tools.minion_lab` works, plus a repo-scoped wayward DAG spec (`WAYWARD-DAG-MINIMINION-EXPERIMENTS.md`) and handoff/lab/plan doc copies so the sidecar has a concrete contract to target.

## Search Space
- Allowed: copy canonical tooling into this worktree; write status rows + sidecar artifacts into off-repo scratch; write the wayward DAG spec
- Forbidden: invent a new verdict language or a new harness; commit big artifacts

## Context & References
- Canonical source tree: `/e/viber_coding/freebuff/kindi-fork`
- Downstream skill contract: installed `~/.claude/skills/autoresearch-skill` (functions-evaluator contract + stuck detection + function-fitting example)
- MiniMinion repo: `http://192.168.8.217:3005/antigravity-crystal-eyes/mini-minion-0` (master ref)
- Fork README md5 on disk: `5ed9dc5ee7a371f11f71f0e6e37bd5f5` (byte-identical to canonical kindi-fork README)
- Fork origin remotes: `origin https://github.com/red-raine/kindi-intel.git` and `gitea http://zcode@192.168.8.217:3005/lair/kindi-intel.git`

## History
[
  {
    "iter": 0,
    "what": "prepost CLI bug found + fixed; first controlled arm through the restored prepost harness on the qwen3moe mooconv control pack",
    "action": "canonical + worktree tools/prepost/run_impl.py was missing a real --reset-to-greeting add_argument (run_cli references args.reset_to_greeting but the parser never added it), so any invocation crashed with AttributeError; fixed by adding the flag after --preamble-json (mirroring --no-stop-on-eos); verified --help now lists --reset-to-greeting and the parser accepts it; then ran the first controlled arm on the restored harness",
    "cli_bug_fixed": true,
    "arm_completed": true,
    "command": "python -m tools.prepost --pack B:/models/scratch/kindi-qwen3moe-control-absmean --limit 2 --ntokens 20 --out B:/models/scratch/prepost-qwen3moe-control-arm001.json --seed 1337 --no-stop-on-eos",
    "artifact": "B:/models/scratch/prepost-qwen3moe-control-arm001.json",
    "pack_load_seconds_approx": 440.6,
    "ntokens": 20,
    "ctx": 49,
    "n_items": 2,
    "pass_rate": 0.0,
    "flags": {
      "apply_chat_template": false,
      "enable_thinking": false,
      "reset_to_greeting": false,
      "stop_on_eos": false,
      "preamble_ids": null
    },
    "dataset_sha256": "d0cc32e11afdc658ec398be80442ca8be6a670e6a3e3c7405e63a4901c1232e4",
    "seconds": 7.016249418258667,
    "status": "control_arm_recorded",
    "verdict": "none-yet",
    "verdict_note": "control arm only; both items fail outcome type (reason-0158 reasoning_outcome, action-0048 action_json no_json) \u2014 expected for a tiny control arm on a repurposed mooconv pack; no model-gated claim, no paired arm, no bootstrap CI yet",
    "ts": "2026-11-12 16:47"
  }
]
