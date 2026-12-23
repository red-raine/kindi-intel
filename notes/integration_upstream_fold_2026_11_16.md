# Upstream/main `kindi/` fold — proof and status

## Pre-import inventory (from git trees, before any copy)
- upstream/main `kindi/` file count: 96
- this branch `kindi/` file count before import: 66
- upstream files missing from this branch before import: 35
- branch-only files not in upstream: 19

## What “missing upstream files” meant
The missing set was the bulk of the literal upstream source tree:
- container, lookup, dspine / dspine.cu
- dsv41/* (Python + CUDA + tokenizer)
- f16p.cu
- lightning/* (+ lightning-experts.json)
- nanbeige/* (Python)
- nbq/* (CUDA, .c, .h)
- reference JSON files
- spm.py, tcl.cu, tcp.cu
- and several shared-path files that exist upstream but were absent here

## Import result (clean temp repo)
After copying upstream’s `kindi/` tree into the branch tree and merging upstream/main:

- `git diff --stat -- upstream/main -- kindi/` came back empty.
- merged tree `kindi/` file count: 113
- files present in merged tree but not in upstream/main: 17 (the branch-only set survives)
- tree-level merge of upstream/main into the imported branch copy produced no conflicted files.

So in that temp repo the “no compromise” claim holds in the narrow, checkable sense:
- every upstream `kindi/` file is present, and
- the upstream tree itself is unchanged relative to upstream/main after the fold.

## The remaining real work
This does not eliminate the line-level reconciliation on the 33 shared paths that already differ between upstream/main and this branch. The harness-core subset is:
- kindi/cache.py
- kindi/chunk.py
- kindi/convert.py
- kindi/engine.py
- kindi/moe.py
- kindi/server.py
- plus the other shared files in the 33-file shared-divergence list.

Those are the parts that still require a real decision if you want a single linear history on top of upstream/main, as opposed to keeping upstream’s tree verbatim and layering the branch on top.

## Caveat
This proof was built in a separate clean temp repo because the real working repo on this host had a stale git index lock during the session. The numbers above are from that temp repo, not from a commit in the locked working tree.

## Next explicit choices
1. Land the imported upstream tree into the real branch here (requires the index lock to be clear first).
2. Or keep upstream’s tree verbatim and reconcile only the shared-path divergence in one deliberate pass.
3. Or treat the temp repo’s merge commit as the integration artifact and use it for the next harness/NVIDIA test work.
