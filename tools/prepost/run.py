"""Run and compare pre/post outcome evaluations."""
import hashlib
import json
import os
import time

import numpy as np

from tools.nll import bootstrap_ci
from tools.prepost.dataset import ensure_dataset, load_jsonl
from tools.prepost.score import score_outcome

CODE = os.path.abspath(__file__)
ITERS = 2000
SEED = 7


def dataset_sha256(items):
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\0")
    return h.hexdigest()


def _tok(pack):
    from kindi.tokenizer import Tok
    vocab = json.load(open(os.path.join(pack, "vocab.json"), encoding="utf-8"))
    merges = os.path.join(pack, "merges.txt")
    if not os.path.isfile(merges):
        raise SystemExit("tools.prepost: %s has no merges.txt" % pack)
    return Tok(vocab, merges)


def run_arm(pack, items, ntokens=200, ctx=None, limit=0, log=print):
    from kindi.cpu import Engine
    if limit and limit > 0:
        items = items[:int(limit)]
    tok = _tok(pack)
    tagged = [(it, tok.encode(it["prompt"])) for it in items]
    ctx = int(ctx) if ctx else (max((len(ids) for _it, ids in tagged), default=0) + ntokens + 8)
    eng = Engine(pack, ctx=ctx, log=lambda *a: None)
    log("pack %s, %d items, %d greedy tokens each, ctx %d" % (pack, len(tagged), ntokens, ctx))
    rows = []
    t0 = time.time()
    for k, (it, ids) in enumerate(tagged):
        out_ids = eng.generate(list(ids), int(ntokens))
        output = tok.decode(list(out_ids))
        sc = score_outcome(it, output)
        rec = {
            "id": it.get("id"),
            "index": it.get("index", k),
            "category": it.get("category"),
            "chain": it.get("chain") or [],
            "prompt": it.get("prompt"),
            "output": output,
            "prompt_tokens": len(ids),
            "generated_tokens": len(out_ids),
            "passed": bool(sc.get("passed")),
            "score": 1.0 if sc.get("passed") else 0.0,
            "detail": sc.get("detail", ""),
            "outcome_type": sc.get("type") or (it.get("outcome") or {}).get("type"),
        }
        rows.append(rec)
        if log and (k < 5 or (k + 1) % 50 == 0 or k == len(tagged) - 1):
            log("  %4d %-14s %-16s %s  %s" % (k + 1, rec["id"], rec["category"], "PASS" if rec["passed"] else "fail", rec.get("detail", "")))
    body = {
        "pack": os.path.abspath(pack),
        "ntokens": int(ntokens),
        "ctx": ctx,
        "items": len(rows),
        "dataset_sha256": dataset_sha256(items),
        "seconds": time.time() - t0,
        "rows": rows,
        "summary": summarize(rows),
    }
    return body


def summarize(rows):
    out = {"all": _sum_kind(rows)}
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r.get("category") or "unknown", []).append(r)
    out["by_category"] = {k: _sum_kind(v) for k, v in sorted(by_cat.items())}
    return out


def _sum_kind(rows):
    n = len(rows)
    p = sum(1 for r in rows if r.get("passed"))
    return {"items": n, "passed": p, "rate": (p / n) if n else 0.0}


def compare_runs(pre, post, log=print):
    by_id = {r["id"]: r for r in post.get("rows", [])}
    pairs = []
    for r in pre.get("rows", []):
        b = by_id.get(r["id"])
        if b is not None:
            pairs.append((r, b))
    if not pairs:
        raise SystemExit("tools.prepost: no overlapping item ids between runs")
    def _cmp(subpairs, label):
        d = np.array([float(b.get("score", 1.0 if b.get("passed") else 0.0)) -
                      float(a.get("score", 1.0 if a.get("passed") else 0.0)) for a, b in subpairs], dtype=np.float64)
        lo, hi = bootstrap_ci(d, block=1, iters=ITERS, seed=SEED)
        return {
            "label": label,
            "items": int(d.size),
            "pre_rate": float(np.mean([1.0 if a.get("passed") else 0.0 for a, _ in subpairs])) if subpairs else 0.0,
            "post_rate": float(np.mean([1.0 if b.get("passed") else 0.0 for _, b in subpairs])) if subpairs else 0.0,
            "delta": float(d.mean()) if d.size else 0.0,
            "ci_lo": float(lo), "ci_hi": float(hi),
            "resolvable": bool(d.size and (lo > 0.0 or hi < 0.0)),
            "regressions": int((d < 0).sum()), "improvements": int((d > 0).sum()),
        }
    out = {"items": len(pairs), "dataset_sha256_pre": pre.get("dataset_sha256"), "dataset_sha256_post": post.get("dataset_sha256"),
           "same_dataset": pre.get("dataset_sha256") == post.get("dataset_sha256"), "all": _cmp(pairs, "all"), "by_category": {}}
    by_cat = {}
    for a, b in pairs:
        by_cat.setdefault(a.get("category") or "unknown", []).append((a, b))
    for cat, sub in sorted(by_cat.items()):
        out["by_category"][cat] = _cmp(sub, cat)
    if log:
        r = out["all"]
        log("pre/post %d items: pre %.4f post %.4f delta %+.4f [%+.4f,%+.4f] %s (reg %d imp %d)"
            % (r["items"], r["pre_rate"], r["post_rate"], r["delta"], r["ci_lo"], r["ci_hi"],
               "resolvable" if r["resolvable"] else "unresolved", r["regressions"], r["improvements"]))
        for cat, cr in out["by_category"].items():
            log("  %-18s %4d  % .4f -> % .4f  d %+.4f [%+.4f,%+.4f]"
                % (cat, cr["items"], cr["pre_rate"], cr["post_rate"], cr["delta"], cr["ci_lo"], cr["ci_hi"]))
    return out


def run_cli(argv, log=print):
    import argparse
    ap = argparse.ArgumentParser(prog="tools.prepost", description="1k pre/post outcome harness")
    ap.add_argument("--pack", help="run arm on a kindi pack")
    ap.add_argument("--dataset", default=os.path.join("data", "prepost", "prepost_1k.jsonl"), help="dataset JSONL (created if missing)")
    ap.add_argument("--build-dataset", action="store_true", help="build/write dataset and exit")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--ntokens", type=int, default=200)
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="run first N items (0=all)")
    ap.add_argument("--out", help="write run JSON")
    ap.add_argument("--compare", nargs=2, metavar=("PRE_JSON", "POST_JSON"), help="compare two saved runs")
    ap.add_argument("--compare-out", help="write comparison JSON")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest(log=log)

    if args.build_dataset:
        from tools.prepost.dataset import generate, write_jsonl
        items = generate(n=args.n, seed=args.seed)
        write_jsonl(args.dataset, items)
        log("wrote %d items to %s (sha256 %s)" % (len(items), args.dataset, dataset_sha256(items)))
        return 0

    if args.compare:
        pre = json.load(open(args.compare[0], encoding="utf-8"))
        post = json.load(open(args.compare[1], encoding="utf-8"))
        cmp = compare_runs(pre, post, log=log)
        if args.compare_out:
            with open(args.compare_out, "w", encoding="utf-8") as f:
                json.dump(cmp, f, indent=2, ensure_ascii=False)
        else:
            print(json.dumps(cmp, indent=2, ensure_ascii=False))
        return 0

    if args.pack:
        items = ensure_dataset(args.dataset, n=args.n, seed=args.seed)
        body = run_arm(args.pack, items, ntokens=args.ntokens, ctx=args.ctx, limit=args.limit, log=log)
        if args.out:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(body, f, indent=2, ensure_ascii=False)
            log("wrote %s" % args.out)
        s = body["summary"]["all"]
        log("summary: %d/%d (%.4f)" % (s["passed"], s["items"], s["rate"]))
        return 0

    ap.print_help()
    return 2


def selftest(log=print):
    from tools.prepost.dataset import generate
    items = generate(n=20, seed=1)
    assert len(items) == 20
    cats = set(i["category"] for i in items)
    assert {"arithmetic", "code", "action_json", "reasoning_outcome"}.issubset(cats)
    # scoring checks
    a = next(i for i in items if i["outcome"]["type"] == "number")
    r = score_outcome(a, "the answer is %s." % a["outcome"]["value"])
    assert r["passed"], r
    j = next(i for i in items if i["outcome"]["type"] == "json_eq")
    r = score_outcome(j, json.dumps(j["outcome"]["value"]))
    assert r["passed"], r
    c = next(i for i in items if i["outcome"]["type"] == "python_exec")
    fn = c["outcome"]["function"]
    # completion-style outputs (appended to prompt) for common templates
    completions = {
        "add": " a + b\n",
        "double": " n * 2\n",
        "triple": " n * 3\n",
        "is_even": " (n % 2) == 0\n",
        "clamp": " x\n",
        "square": " n * n\n",
        "inc": " n + 1\n",
        "abs_val": " n\n",
        "max2": " b\n",
        "min2": " b\n",
        "sum3": " a + b + c\n",
        "negate": " -n\n",
    }
    out = completions.get(fn, " None\n")
    r = score_outcome(c, out)
    assert r["passed"], (fn, r)
    # compare
    pre = {"dataset_sha256": "x", "rows": [{"id": "a", "category": "arithmetic", "passed": True, "score": 1.0}, {"id": "b", "category": "arithmetic", "passed": False, "score": 0.0}]}
    post = {"dataset_sha256": "x", "rows": [{"id": "a", "category": "arithmetic", "passed": True, "score": 1.0}, {"id": "b", "category": "arithmetic", "passed": True, "score": 1.0}]}
    cmp = compare_runs(pre, post, log=lambda *a: None)
    assert cmp["all"]["items"] == 2 and abs(cmp["all"]["delta"] - 0.5) < 1e-9
    log("prepost selftest: ok")
    return 0
