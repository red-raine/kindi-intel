# Wayward DAG + MiniMinion experiment scaffolding (repo-scoped)

Purpose: a thin, repo-owned plan for how MiniMinion / the science-lab sidecar can run
our gated experiments as a wayward DAG on this branch's tracks, without inventing a
new verdict language or a new harness.

This is a spec + first-path document, not an executed pipeline yet. It is here so the
sidecar has a concrete contract to target and so we can train / local-test against it.

## What "wayward DAG" means here

- A small directed graph of gate tasks, each with:
  - a single objective (one hypothesis, one metric, one acceptance rule)
  - an explicit input artifact or artifacts
  - an explicit output artifact shape
  - a kill / keep rule written in the repo's existing gate language:
    paired same-tokens same-order walk, per-token delta, 95% block-bootstrap CI,
    token count stated, CI covering zero stays open.

- "Wayward" in the sense that the graph can be rerun, extended, or pruned by the
  sidecar without changing the underlying gate code in `tools/`. The sidecar owns
  scheduling and artifact pointers; the gate code owns verdicts.

## Where this plugs

Existing repo pieces we already trust for gate-shaped work:

- `tools.nll` for likelihood walks and paired bootstrap intervals
- `tools.funcscreen` for the functional screen beside NLL
- `tools.autoresearch_eval` for status rows that stay comparable across local/cloud
- and, where applicable, the prepost + bonsai criterion paths already documented
  around `B:/models/packs/bonsai-2b-v2` and the preamble JSON.

MiniMinion / science-lab sidecar owns:

- task graph construction / rerun / resume
- scratch discipline: large artifacts live out of repo, pointer-only in the artifact JSON
- one JSON artifact per run with run_id, start/stop, device, flags/params, verdict, note,
  and a pointer to the scratch artifact(s)
- local-first execution so we can train on sol before shipping a sidecar elsewhere

## First experiments to run as wayward DAG nodes

Order by "smallest falsifiable first":

1. Local gate contract smoke on sol CPU
   - input: a pack path + a tiny deterministic harness
   - output: one artifact JSON + one metric/interval shape
   - acceptance: artifact shape correct, large artifacts in scratch, importable sidecar contract

2. Bonsai-2b prepost baseline stabilization
   - goal: fix the control-format question (chat-template vs not, greeting reset, EOS stop,
     whether thinking helps) so baseline20 is a usable control across item families
   - output: chosen control JSON under scratch + rerun artifact
   - acceptance: same dataset sha256, stored outputs, paired comparison possible

3. Faithful MoE control before any merge/prune claim on qwen3moe
   - goal: establish a non-floor control path (ternary-trained / refit / distilled MoE source
     or calibration-aware refit), not the lossy GGUF->ternary re-quant path
   - output: paired NLL + functional screen on the faithful control
   - acceptance: control non-floor on NLL and meaningful on the functional screen

4. Pruning/expert-work gating on the same paired-NLL rule already used for prune-112
   - each expert-assignment idea is its own node, not one big bundle

5. Sidecar portability node
   - same harness run on a second tier (sol XPU or a remote node) using the same artifact shape
   - acceptance: comparable artifact JSON, same gate language, large artifacts off-repo

## What MiniMinion / the sidecar should NOT do from this spec

- Do not declare "lossless" on likelihood alone.
- Do not bundle prune + merge + token bypass + PTQ into one experiment and call it lossless.
- Do not put model/artifact checkout or heavy output into git.
- Do not re-open settled "no / not now" items without a new gated measurement.

## Next concrete step

- Implement the local-first gate-construct smoke node first, using `tools.autoresearch_eval`
  for the status row and the repo's existing gate modules for the actual measurement.
- Only after that node runs cleanly do we expand the DAG with bonsai baseline, faithful MoE
  control, and the expert-assignment nodes.
