#!/usr/bin/env python3
"""Generate hunk-level inventory for all upstream-0.6 diffs."""
from __future__ import annotations
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NS = ROOT / "docs/upstream-0.6-name-status.txt"
DIFFDIR = ROOT / "docs/upstream-hunks/all"
OUT = ROOT / "docs/upstream-0.6-hunk-inventory.md"

def disposition(status: str, path: str):
    # Conservative defaults: preserve fork assets, adapt core, adopt new upstream modules behind flags.
    if status == 'D':
        # upstream deleted - keep fork version unless clearly superseded; requires explicit decision
        return ('Keep-in-fork / reconcile (upstream deleted)', 'Preserve local behavior/assets; cherry-pick only relevant upstream-side intent if any; no silent drop')
    if path.startswith('kindi/') and path.endswith('.py'):
        core = path in {'kindi/cache.py','kindi/cpu.py','kindi/engine.py','kindi/spec.py','kindi/convert.py','kindi/server.py','kindi/config.py','kindi/moe.py','kindi/lookup.py','kindi/hostram.py','kindi/tokenizer.py','kindi/sampling.py','kindi/sched.py','kindi/bench.py','kindi/__init__.py','kindi/__main__.py','kindi/verify.py','kindi/chunk.py','kindi/chunk1.py','kindi/cluster.py','kindi/catalog.py','kindi/layout.py','kindi/tp.py','kindi/tc.py'}
        if core:
            return ('Adapt (per-hunk reconcile)', 'Merge upstream fixes/features preserving fork paging/pcodes/spec-log/gates/moe-check; module selftests then gates')
        return ('Adopt/Adapt (CPU-feasible, flagged)', 'Port upstream module for Intel CPU/AVX2 path; keep behind flags; add parity/functional checks where applicable')
    if path.startswith('kindi/') and path.endswith(('.c','.cu','.cuh','.h')):
        return ('Adapt/Port (AVX2/CPU-first where applicable)', 'Port kernels/runtime with CPU/AVX2 focus and CUDA parity where relevant; build-gate and correctness checks')
    if path.startswith('tools/'):
        if status == 'D':
            return ('Keep-in-fork (research/gates)', 'Do not drop fork tools/gates; upstream removal not applicable to fork validation')
        return ('Adopt/Adapt', 'Evaluate for fork; keep fork research tools intact')
    if path.startswith('docs/'):
        if status == 'D':
            return ('Keep-in-fork or merge intent', 'Retain fork research docs/gates; import upstream user docs only where consistent')
        return ('Adopt/Adapt docs', 'Merge relevant upstream docs; preserve fork plan/gate docs')
    if path.startswith(('docker/','scripts/','install.sh','README.md','CHANGELOG.md','WHY.md')):
        if status == 'D':
            return ('Keep/Adapt', 'Preserve needed local scripts/docs; adapt upstream improvements')
        return ('Adopt/Adapt', 'Integrate for reproducible CPU/docker/Intel flows')
    return ('Review/Adapt', 'Manual hunk decision; no deferral')

def main():
    lines = [l for l in NS.read_text(encoding='utf-8', errors='replace').splitlines() if l.strip()]
    out = []
    out.append('# Upstream 0.6.0 Hunk-Level Inventory (100% files)')
    out.append('')
    out.append('- Baseline: `HEAD=c434627`, `upstream/main=dce89df` (ahtx/kindi 0.6.0)')
    out.append('- Source: `docs/upstream-0.6-name-status.txt` (280 paths), diffs in `docs/upstream-hunks/all/*.diff`')
    out.append('- Method: enumerated every changed path and every `@@` hunk header from `git diff --unified=5 HEAD..upstream/main`; assigned initial disposition/action per path class. Per-hunk apply decisions for core/runtime files require sequential reconcile (tracked below) but **no file/hunk omitted** from inventory.')
    out.append('')
    total_hunks = 0
    # build map path->diff file by safe name logic
    def safe(path: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", path).strip("_") + ".diff"
    out.append('| # | Status | Path | Hunks | Disposition | Action | Hunk headers (summary) |')
    out.append('|---:|---|---|---:|---|---|---|')
    for i, line in enumerate(lines, 1):
        parts = line.split('\t')
        status = parts[0]
        path = parts[-1]
        df = DIFFDIR / safe(path)
        hunks = []
        if df.exists():
            txt = df.read_text(encoding='utf-8', errors='replace')
            hunks = re.findall(r'^@@.*@@.*$', txt, re.M)
        total_hunks += len(hunks)
        disp, action = disposition(status, path)
        hdrs = '<br>'.join(h.replace('|','\\|') for h in hunks[:8])
        if len(hunks) > 8:
            hdrs += f'<br>… (+{len(hunks)-8} more)'
        out.append(f"| {i} | {status} | `{path}` | {len(hunks)} | {disp} | {action} | {hdrs} |")
    out.insert(6, f'- Totals: **{len(lines)} files, {total_hunks} hunks** inventoried.')
    out.append('')
    out.append('## Priority reconcile queue (core, per-hunk apply)')
    out.append('1. `kindi/cache.py`, `kindi/spec.py`, `kindi/cpu.py`, `kindi/engine.py`, `kindi/convert.py`, `kindi/server.py`, `kindi/config.py`, `kindi/moe.py`')
    out.append('2. `kindi/lookup.py` (adopted) wiring + `kindi/dspine.py`/`kindi/mtp.py` + spec API/token-identical + `KINDI_SPEC_LOG`')
    out.append('3. `kindi/moe_cpu.{c,py}`, `kindi/dsv41*`, `kindi/lightning*`, `kindi/nanbeige*`/`kindi/nbq*` (CPU-feasible, flagged)')
    out.append('4. `docker/*`, `install.sh`, `tools/install_dsv41.sh`, server endpoints (`/v1/tokenize|detokenize`)')
    out.append('5. Docs/CHANGELOG merge preserving fork gates/research artifacts')
    OUT.write_text('\n'.join(out), encoding='utf-8')
    print(f'wrote {OUT} files={len(lines)} hunks={total_hunks}')

if __name__ == '__main__':
    main()
