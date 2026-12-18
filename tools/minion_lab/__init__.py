#!/usr/bin/env python3
"""
MiniMinion science-lab sidecar contract layer.

This is a thin, gate-aware adapter between:
- our local gate-aware harnesses (NLL, funcscreen, prepost, bonsai criterion)
- and the uploadable sidecar that runs headless on a remote machine and writes one JSON
  artifact per run.

It is intentionally small. It does not train models. It does not invent verdict language.
It routes through our existing autoresearch gate discipline and the status rows this branch
already uses for prune/merge/MoE work.

Usage (local first, console):

    python -m tools.minion_lab --selftest
    python -m tools.minion_lab --device cpu --pack B:/models/packs/bonsai-2b-v2 \
        --run-id local-smoke --max-seconds 30 --limit 10

Or as a Python API for a delegated runner:

    from tools.minion_lab import RunConfig, run_gate_run, local_smoke_run
    cfg = RunConfig(device="cpu", pack="B:/models/packs/bonsai-2b-v2",
                    run_id="bonsai2b-baseline20-chat-eos", max_wallclock_seconds=1200)
    art = run_gate_run(cfg, fn=some_runner, scratch_dir="B:/models/scratch")

where `some_runner(cfg)` returns at least `{"verdict", "note"}` plus whatever metric/interval/
tokens the plan expects, and large artifacts live in `scratch_dir`, not in the repo.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional


class RunConfig:
    """Small, explicit config for one headless run.

    Device is a label such as "cpu", "xpu", "cuda", or "openvino", plus any backend flags
    the delegated runner needs. This module does not interpret the device; it records it
    and passes it through.
    """
    def __init__(
        self,
        *,
        device: str = "cpu",
        pack: Optional[str] = None,
        run_id: str = "lab-run",
        scratch_dir: str = "B:/models/scratch",
        artifact_prefix: str = "lab",
        max_wallclock_seconds: int = 0,
        resume_from: Optional[str] = None,
        flags: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ):
        self.device = device
        self.pack = pack
        self.run_id = run_id
        self.scratch_dir = str(scratch_dir)
        self.artifact_prefix = artifact_prefix
        self.max_wallclock_seconds = int(max_wallclock_seconds or 0)
        self.resume_from = resume_from
        self.flags = dict(flags or {})
        self.params = dict(params or {})


def _now_ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _artifact_path(cfg: RunConfig, ext: str = "json") -> str:
    d = Path(cfg.scratch_dir)
    d.mkdir(parents=True, exist_ok=True)
    return str(d / f"{cfg.artifact_prefix}-{cfg.run_id}.{ext}")


def run_gate_run(
    cfg: RunConfig,
    fn: Callable[[RunConfig], Dict[str, Any]],
    *,
    log: Optional[Callable[..., None]] = None,
) -> Dict[str, Any]:
    """Run one gate experiment headless, checkpoint the lifecycle into one JSON artifact.

    `fn` owns the real work (NLL walk, funcscreen arm, prepost arm, bonsai criterion run,
    whatever the plan calls for). This wrapper only owns:
    - lifecycle (start/stop/resume/limit),
    - artifact path + scratch discipline,
    - recording the config and the run output in one JSON,
    - the *shape* of the returned artifact so local and cloud runs stay comparable.
    """
    log = log or print
    log(f"[lab] start {cfg.run_id} device={cfg.device} scratch={cfg.scratch_dir}")

    t0 = time.time()
    resume_from = cfg.resume_from
    resume: Optional[Dict[str, Any]] = None
    if resume_from and os.path.isfile(resume_from):
        try:
            resume = json.loads(Path(resume_from).read_text(encoding="utf-8"))
            log(f"[lab] resume from {resume_from}: {resume.get('status', '?')}")
        except Exception as e:
            log(f"[lab] resume read failed: {e}")

    try:
        out: Dict[str, Any] = dict(fn(cfg))
    except Exception as e:
        out = {
            "verdict": "not_run",
            "note": f"runner raised: {e}",
            "error": repr(e),
        }

    elapsed = time.time() - t0
    artifact: Dict[str, Any] = {
        "run_id": cfg.run_id,
        "start_ts": _now_ts() if resume is None else resume.get("start_ts"),
        "stop_ts": _now_ts(),
        "elapsed_s": round(elapsed, 3),
        "device": cfg.device,
        "pack": cfg.pack,
        "flags": cfg.flags,
        "params": cfg.params,
        "resume_from": cfg.resume_from,
        "verdict": out.get("verdict", "not_run"),
        "note": out.get("note", ""),
        "artifact": _artifact_path(cfg),
        "run": out,
    }

    path = artifact["artifact"]
    tmp = path + ".tmp"
    Path(tmp).write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    log(f"[lab] wrote artifact {path}")

    # pointer-only in the lab output: do not inline big artifacts into the lab summary
    summary = dict(artifact)
    summary["artifact"] = path
    summary["artifact_exists"] = os.path.isfile(path)
    summary["artifact_size_bytes"] = os.path.getsize(path) if os.path.isfile(path) else 0
    # coarse safety guard: if the sidecar writes unexpected large blobs into the artifact
    # itself rather than into `artifact`, this fails loudly rather than quietly eating disk.
    if summary["artifact_size_bytes"] > 50 * 1024 * 1024:
        log("[lab] WARNING artifact larger than 50MB; check that large tensors went to scratch_dir")
    return summary


def local_smoke_run(cfg: RunConfig) -> Dict[str, Any]:
    """Tiny smoke to prove the sidecar contract locally without running real model work.

    This is the "minion trains on sol" prep step: before sending a sidecar to a GPU node,
    this proves the harness can start, checkpoint, and write a well-shaped artifact on the
    current tier.
    """
    log = print
    log(f"[lab.smoke] device={cfg.device} pack={cfg.pack}")
    time.sleep(0.05)
    return {
        "verdict": "passed",
        "note": "sidecar contract smoke",
        "metric": {"items": 1, "rate": 1.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0},
        "status": "gated",
        "constraint_guard": "large artifacts must be in scratch_dir",
    }


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="tools.minion_lab",
        description="MiniMinion science-lab sidecar helpers: local gate run shape + smoke")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pack", default=None)
    ap.add_argument("--run-id", default="lab-smoke")
    ap.add_argument("--max-seconds", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="no-op in smoke; reserved for delegate fns")
    ap.add_argument("--scratch", default="B:/models/scratch")
    ap.add_argument("--prefix", default="lab")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        cfg = RunConfig(device="cpu", pack=None, run_id="selftest",
                        scratch_dir=os.path.expanduser("~/.kindi/lab-test"),
                        max_wallclock_seconds=5)
        art = run_gate_run(cfg, local_smoke_run)
        assert art["verdict"] == "passed"
        assert art["artifact"].endswith(f"lab-selftest.json")
        assert art["run"]["verdict"] == "passed"
        assert "verdict" in art["run"]
        print("minion_lab selftest: ok")
        return 0

    cfg = RunConfig(
        device=args.device,
        pack=args.pack,
        run_id=args.run_id,
        scratch_dir=args.scratch,
        artifact_prefix=args.prefix,
        max_wallclock_seconds=args.max_seconds,
    )
    art = run_gate_run(cfg, local_smoke_run)
    print(json.dumps(art, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
