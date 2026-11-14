"""Mechanical evaluator for autoresearch lossless-conversion loops.

Runs/compares paired arms (baseline vs candidate) using repo gates:
- Paired NLL delta with 95% block-bootstrap CI (tools.nll)
- Optional funcscreen comparison (tools.funcscreen.score compare/runs)
- Optional prepost outcome comparison (tools.prepost.run compare/runs)

Returns a JSON verdict suitable for experiment logging:
  {"pass": bool, "score": float, "delta_nll": float, "ci_lo": float, "ci_hi": float,
   "tokens": int, "items": int, "funcscreen": {...}|null, "prepost": {...}|null,
   "verdict": "gated|open|killed|not_run", "not_run": [...], ...}

Verdict semantics (branch rules):
- gated: resolved improvement/equivalence within tolerance (CI excludes harm / within tol) and no secondary regression indicated.
- open: interval covers zero or evidence insufficient (not established) — never a pass.
- killed: resolved regression beyond tolerance.
- not_run: required measurement could not be run.
"""
import argparse
import json
import math
import os
import sys
import time


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _paired_nll(baseline_pack, candidate_pack, corpus, tokens=0, ctx=0, block=32, prefill=0, bands=None, log=print):
    from tools.nll import paired
    pr = paired(baseline_pack, candidate_pack, corpus, ctx=ctx, tokens=tokens, block=block,
                prefill=prefill, log=log, bands=bands)
    # delta is B-A where B=candidate in paired(); positive means candidate worse
    return {
        "delta_nll": float(pr.get("delta", 0.0)),
        "ci_lo": float(pr.get("ci_lo", 0.0)),
        "ci_hi": float(pr.get("ci_hi", 0.0)),
        "tokens": int(pr.get("tokens", 0)),
        "excludes_zero": bool(pr.get("excludes_zero", False)),
        "favours_candidate": int(pr.get("favours_b", 0)),
        "favours_baseline": int(pr.get("favours_a", 0)),
        "rows": pr.get("rows", []),
        "bands": pr.get("bands"),
        "raw": pr,
    }


def _funcscreen_from_runs(baseline_json, candidate_json):
    # reuse compare logic if available; fall back to summary rates
    try:
        from tools.funcscreen.score import compare_runs as fs_compare
        pre = _load_json(baseline_json)
        post = _load_json(candidate_json)
        cmp = fs_compare(pre, post)
        return {"compare": cmp, "baseline": baseline_json, "candidate": candidate_json}
    except Exception as e:
        try:
            pre = _load_json(baseline_json)
            post = _load_json(candidate_json)
            def rate(x):
                s = x.get("summary") or {}
                n = s.get("items") or s.get("total") or len(x.get("rows", [])) or 0
                p = s.get("passed") or s.get("pass") or 0
                if isinstance(s.get("rate"), (int, float)):
                    return float(s["rate"]), int(n)
                return (float(p)/n if n else 0.0), int(n)
            rb, nb = rate(pre); rc, nc = rate(post)
            return {"baseline_rate": rb, "candidate_rate": rc, "delta": rc-rb, "items_b": nb, "items_c": nc, "note": str(e)}
        except Exception as e2:
            return {"not_run": "funcscreen_compare_failed:%s" % e2}


def _prepost_from_runs(baseline_json, candidate_json):
    try:
        from tools.prepost.run import compare_runs
        pre = _load_json(baseline_json)
        post = _load_json(candidate_json)
        return compare_runs(pre, post, log=lambda *a: None)
    except Exception as e:
        return {"not_run": "prepost_compare_failed:%s" % e}


def lossless_gate(baseline_pack=None, candidate_pack=None, corpus=None, tokens=0, ctx=0, block=32, prefill=0,
                  max_delta=0.02, funcscreen_baseline=None, funcscreen_candidate=None,
                  prepost_baseline=None, prepost_candidate=None, bands=None, log=print):
    out = {
        "baseline": os.path.abspath(baseline_pack) if baseline_pack else None,
        "candidate": os.path.abspath(candidate_pack) if candidate_pack else None,
        "corpus": corpus,
        "timestamp": time.time(),
        "not_run": [],
        "funcscreen": None,
        "prepost": None,
    }
    if not baseline_pack or not candidate_pack or not corpus:
        out.update({"pass": False, "score": -1e9, "delta_nll": None, "ci_lo": None, "ci_hi": None,
                    "tokens": 0, "items": 0, "verdict": "not_run"})
        out["not_run"].append("paired_nll_missing_inputs")
        return out

    nll = _paired_nll(baseline_pack, candidate_pack, corpus, tokens=tokens, ctx=ctx, block=block, prefill=prefill, bands=bands, log=log)
    delta = nll["delta_nll"]; lo = nll["ci_lo"]; hi = nll["ci_hi"]; ntok = nll["tokens"]
    out.update({"delta_nll": delta, "ci_lo": lo, "ci_hi": hi, "tokens": ntok, "items": 0, "nll": {k: v for k, v in nll.items() if k != "raw"}})

    # verdict from paired NLL (candidate worse = positive delta)
    resolved_better = hi < 0
    resolved_worse = lo > 0
    within_tol = (delta <= float(max_delta)) and (not resolved_worse)
    covers_zero = (lo <= 0 <= hi)
    if resolved_worse and delta > float(max_delta):
        verdict = "killed"
        passed = False
    elif covers_zero:
        verdict = "open"
        passed = False
    elif resolved_better or (delta <= float(max_delta) and hi <= float(max_delta)):
        verdict = "gated"
        passed = True
    else:
        verdict = "open"
        passed = False

    if funcscreen_baseline and funcscreen_candidate:
        fs = _funcscreen_from_runs(funcscreen_baseline, funcscreen_candidate)
        out["funcscreen"] = fs
        # if comparable regression is clear, downgrade
        d = fs.get("delta")
        if d is None:
            try:
                d = ((fs.get("compare") or {}).get("delta"))
            except Exception:
                d = None
        if isinstance(d, (int, float)) and d < 0 and verdict == "gated":
            verdict = "open"; passed = False
    else:
        out["not_run"].append("funcscreen")

    if prepost_baseline and prepost_candidate:
        pp = _prepost_from_runs(prepost_baseline, prepost_candidate)
        out["prepost"] = pp
        out["items"] = int(((pp.get("all") or {}).get("items")) or pp.get("items") or 0)
        if pp.get("same_dataset") is False:
            out["not_run"].append("prepost_different_datasets")
        try:
            allr = pp.get("all") or {}
            if allr.get("resolvable") and allr.get("delta", 0) < 0 and verdict == "gated":
                verdict = "open"; passed = False
        except Exception:
            pass
    else:
        out["not_run"].append("prepost")

    # score: higher is better. prefer lower/well-bounded delta and resolved evidence.
    score = -delta
    if verdict == "gated":
        score += 0.1
    elif verdict == "killed":
        score -= 1.0
    out.update({"pass": bool(passed), "verdict": verdict, "score": float(score), "max_delta": float(max_delta)})
    if log:
        log("paired_nll delta %+.5f [%+.5f,%+.5f] tokens=%d verdict=%s pass=%s"
            % (delta, lo, hi, ntok, verdict, passed))
        if out["not_run"]:
            log("not_run: %s" % ", ".join(out["not_run"]))
    return out



# --- status tracking (sidecar / MiniMinion-compatible rows) -------------------

STATUS_HOME = os.environ.get(
    "AUTORESEARCH_STATUS_HOME", os.path.join(os.getcwd(), "tools", "autoresearch_status")
)

def _row_path(run_id: str):
    return os.path.join(STATUS_HOME, f"{run_id}.json")

def record_status(run_id=None, status="gated", *, artifact=None, dataset=None, decision=None,
                  note=None, owner=None, version=None, extra=None):
    """Write one auditable status row for a gated experiment / sidecar run."""
    if run_id is None:
        import uuid
        run_id = str(uuid.uuid4())
    from datetime import datetime, timezone
    ts = datetime.now(timezone.utc).isoformat()
    row = {
        "run_id": run_id, "status": status, "ts": ts,
        "artifact": artifact, "dataset": dataset, "decision": decision,
        "note": note, "owner": owner, "version": version, "extra": extra or {},
    }
    os.makedirs(STATUS_HOME, exist_ok=True)
    path = _row_path(run_id)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    return row

def read_row(run_id):
    path = _row_path(run_id)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def list_rows(suffix=None):
    if not os.path.isdir(STATUS_HOME):
        return []
    out = []
    for name in sorted(os.listdir(STATUS_HOME)):
        if not name.endswith(".json"):
            continue
        if suffix is not None and not name.startswith(suffix):
            continue
        with open(os.path.join(STATUS_HOME, name), "r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out

def _status_cli(argv):
    if len(argv) < 2:
        print("usage: python -m tools.autoresearch_eval status <run_id> <status> [--note TEXT] [--extra K V ...]", file=sys.stderr)
        return 2
    run_id, status = argv[0], argv[1]
    note = None
    extra = {}
    rest = argv[2:]
    i = 0
    while i < len(rest):
        k = rest[i]
        if k == "--note":
            note = rest[i + 1]; i += 2
        elif k == "--extra":
            extra[rest[i + 1]] = rest[i + 2]; i += 3
        else:
            print(f"unrecognized token: {k}", file=sys.stderr); return 2
    row = record_status(run_id, status, note=note, extra=extra)
    print(json.dumps(row, indent=2, ensure_ascii=False))
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    # sidecar/status mode
    if argv and argv[0] == "status":
        return _status_cli(argv[1:])
    ap = argparse.ArgumentParser(prog="tools.autoresearch_eval")
    ap.add_argument("--baseline", help="baseline pack dir or file (reference arm)")
    ap.add_argument("--candidate", help="candidate pack dir or file")
    ap.add_argument("--corpus", help="held-out corpus file or directory for paired NLL")
    ap.add_argument("--tokens", type=int, default=0, help="cap tokens (0 = use corpus)")
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--prefill", type=int, default=0)
    ap.add_argument("--max-delta", type=float, default=0.02, help="max acceptable NLL regression (candidate worse)")
    ap.add_argument("--funcscreen-baseline", help="baseline funcscreen run JSON")
    ap.add_argument("--funcscreen-candidate", help="candidate funcscreen run JSON")
    ap.add_argument("--prepost-baseline", help="baseline prepost run JSON")
    ap.add_argument("--prepost-candidate", help="candidate prepost run JSON")
    ap.add_argument("--json", dest="out_json", help="write result JSON")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    log = (lambda *a: None) if args.quiet else print
    res = lossless_gate(args.baseline, args.candidate, args.corpus, tokens=args.tokens, ctx=args.ctx,
                        block=args.block, prefill=args.prefill, max_delta=args.max_delta,
                        funcscreen_baseline=args.funcscreen_baseline, funcscreen_candidate=args.funcscreen_candidate,
                        prepost_baseline=args.prepost_baseline, prepost_candidate=args.prepost_candidate, log=log)
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    if not args.quiet:
        v = res.get("verdict"); d = res.get("delta_nll"); lo = res.get("ci_lo"); hi = res.get("ci_hi")
        log("autoresearch_eval verdict=%s delta=%s ci=[%s,%s] tokens=%s pass=%s" % (v, d, lo, hi, res.get("tokens"), res.get("pass")))
        if res.get("not_run"):
            log("  not_run: %s" % ", ".join(res["not_run"]))
    if res.get("verdict") == "gated":
        return 0
    if res.get("verdict") == "killed":
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
