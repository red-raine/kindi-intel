#!/usr/bin/env python3
"""Capture per-file diffs for HEAD..upstream/main for Phase 0 hunk triage.

Writes docs/upstream-hunks/all/<safe_name>.diff for every path in
docs/upstream-0.6-name-status.txt. Idempotent; skips files already captured
unless --force.
"""
from __future__ import annotations
import argparse, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NS = ROOT / "docs/upstream-0.6-name-status.txt"
OUT = ROOT / "docs/upstream-hunks/all"

def safe(path: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", path).strip("_") + ".diff"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not NS.exists():
        print("missing", NS, file=sys.stderr); return 2
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [l.rstrip("\n") for l in NS.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    done = 0; skipped = 0; errs = 0
    for i, line in enumerate(lines, 1):
        if args.limit and done >= args.limit: break
        parts = line.split("\t")
        status = parts[0]
        path = parts[-1]  # rename: old\tnew -> new
        out = OUT / safe(path)
        if out.exists() and not args.force:
            skipped += 1; continue
        try:
            cp = subprocess.run(["git","diff","--unified=5","HEAD..upstream/main","--",path],
                                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            out.write_bytes(cp.stdout)
            if cp.returncode != 0:
                errs += 1
            done += 1
            if done % 40 == 0:
                print(f"captured {done} ({i}/{len(lines)})", flush=True)
        except Exception as e:
            print("ERR", path, e, file=sys.stderr); errs += 1
    print(f"total={len(lines)} captured={done} skipped_existing={skipped} errors={errs} out={OUT}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
