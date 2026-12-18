"""Autoresearch gate evaluation and status tracking.

Statuses:
  - gated:   hypothesis exists, method defined, but experiment not run yet
  - open:    experiment running or results being collected
  - killed:  hypothesis rejected by a gated measurement
  - not_run: experiment deferred / not started this session
  - passed:  gated measurement met acceptance criteria (rare; prefer interval text)

This keeps MiniMinion-compatible status rows so the sidecar can write auditable
lab state in the same language the branch already uses for MoE prune/merge.

Compatible with the wayward-DAG contract in WAYWARD-DAG-MINIMINION-EXPERIMENTS.md:
status rows are the portable artifact the DAG scheduler can read, and the real verdict
stays in the gate modules (tools.nll, tools.funcscreen, prepost, bonsai criterion).
"""


import json
import os
import sys
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


STATUS_HOME = os.environ.get(
    "AUTORESEARCH_STATUS_HOME", os.path.join(os.getcwd(), "tools", "autoresearch_status")
)


def _row_path(run_id: str) -> str:
    return os.path.join(STATUS_HOME, f"{run_id}.json")


def record_status(
    run_id: Optional[str] = None,
    status: str = "gated",
    *,
    artifact: Optional[str] = None,
    dataset: Optional[str] = None,
    decision: Optional[str] = None,
    note: Optional[str] = None,
    owner: Optional[str] = None,
    version: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write one auditable status row for a gated experiment / sidecar run.

    Returns the row that was written. This is the portable shape a downstream
    DAG scheduler / MiniMinion sidecar can read back.
    """
    if run_id is None:
        run_id = str(uuid.uuid4())
    ts = datetime.now(timezone.utc).isoformat()
    row: Dict[str, Any] = {
        "run_id": run_id,
        "status": status,
        "ts": ts,
        "artifact": artifact,
        "dataset": dataset,
        "decision": decision,
        "note": note,
        "owner": owner,
        "version": version,
        "extra": extra or {},
    }
    os.makedirs(STATUS_HOME, exist_ok=True)
    path = _row_path(run_id)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    return row


def read_row(run_id: str) -> Optional[Dict[str, Any]]:
    path = _row_path(run_id)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_rows(suffix: Optional[str] = None) -> List[Dict[str, Any]]:
    if not os.path.isdir(STATUS_HOME):
        return []
    out: List[Dict[str, Any]] = []
    for name in sorted(os.listdir(STATUS_HOME)):
        if not name.endswith(".json"):
            continue
        if suffix is not None and not name.startswith(suffix):
            continue
        path = os.path.join(STATUS_HOME, name)
        with open(path, "r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    """Tiny CLI so the sidecar can write status rows without a bespoke harness."""
    argv = argv if argv is not None else list(sys.argv[1:])
    if not argv:
        print("usage: python -m tools.autoresearch_eval <run_id> <status> [--note TEXT] [--extra KEY VAL ...]",
              file=sys.stderr)
        return 2
    run_id = argv[0]
    status = argv[1]
    note: Optional[str] = None
    extra: Dict[str, Any] = {}
    rest = argv[2:]
    i = 0
    while i < len(rest):
        k = rest[i]
        if k == "--note":
            note = rest[i + 1]
            i += 2
        elif k == "--extra":
            key = rest[i + 1]
            val = rest[i + 2]
            extra[key] = val
            i += 3
        else:
            print(f"unrecognized token: {k}", file=sys.stderr)
            return 2
    row = record_status(run_id, status, note=note, extra=extra)
    print(json.dumps(row, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
