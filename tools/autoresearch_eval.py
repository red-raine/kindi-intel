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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools.autoresearch_eval", description="Mechanical evaluator for lossless conversion autoresearch")
    ap.add_argument("--baseline", help="baseline/reference pack path")
    ap.add_argument("--candidate", help="candidate pack path")
    ap.add_argument("--corpus", help="held-out corpus file or directory for paired NLL")
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--prefill", type=int, default=0)
    ap.add_argument("--max-delta", type=float, default=0.02)
    ap.add_argument("--funcscreen-baseline")
    ap.add_argument("--funcscreen-candidate")
    ap.add_argument("--prepost-baseline")
    ap.add_argument("--prepost-candidate")
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    log = (lambda *a: None) if args.quiet else print
    res = lossless_gate(
        baseline_pack=args.baseline, candidate_pack=args.candidate, corpus=args.corpus,
        tokens=args.tokens, ctx=args.ctx, block=args.block, prefill=args.prefill,
        max_delta=args.max_delta,
        funcscreen_baseline=args.funcscreen_baseline, funcscreen_candidate=args.funcscreen_candidate,
        prepost_baseline=args.prepost_baseline, prepost_candidate=args.prepost_candidate,
        log=log,
    )
    s = json.dumps(res, indent=2, sort_keys=True, ensure_ascii=False)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            f.write(s)
        log("wrote %s" % args.json_out)
    else:
        print(s)
    # exit 0 if gated/pass, 1 if killed, 2 if open/not_run (non-fatal but not a pass)
    if res.get("verdict") == "gated":
        return 0
    if res.get("verdict") == "killed":
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
