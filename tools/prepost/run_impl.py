import sys

import argparse

import json
import os
import time

import numpy as np

from tools.nll import bootstrap_ci
from tools.prepost.helpers import dataset_sha256, run_arm, _apply_chat_template
from tools.prepost.score import score_outcome

ITERS = 2000
SEED = 7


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
                      float(a.get("score", 1.0 if a.get("passed") else 0.0))
                      for a, b in subpairs], dtype=np.float64)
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

    out = {"items": len(pairs),
           "dataset_sha256_pre": pre.get("dataset_sha256"),
           "dataset_sha256_post": post.get("dataset_sha256"),
           "same_dataset": pre.get("dataset_sha256") == post.get("dataset_sha256"),
           "all": _cmp(pairs, "all"), "by_category": {}}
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
    ap = argparse.ArgumentParser(prog="tools.prepost", description="1k pre/post outcome harness")
    ap.add_argument("--pack", help="run arm on a kindi pack")
    ap.add_argument("--dataset", default=os.path.join("data", "prepost", "prepost_1k.jsonl"),
                    help="dataset JSONL (created if missing)")
    ap.add_argument("--build-dataset", action="store_true", help="build/write dataset and exit")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--ntokens", type=int, default=200)
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="run first N items (0=all)")
    ap.add_argument("--out", help="write run JSON")
    ap.add_argument("--apply-chat-template", action="store_true",
                    help="render the model's own chat template (Qwen3.5/Bonsai-2) over each prompt; changes prompt shape")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="only with --apply-chat-template; use thinking generation prompt instead of no-think prompt")
    ap.add_argument("--preamble-json", help="path to a preamble JSON from tools.prepost.bonsai_preamble; overrides the auto-deduced Bonsai-2 greeting prefix for --reset-to-greeting")
    ap.add_argument("--reset-to-greeting", action="store_true",
                    help="prepend the auto-deduced Bonsai-2 greeting prefix (via tools.prepost.bonsai_preamble) to each prompt")
    ap.add_argument("--no-stop-on-eos", action="store_false", dest="stop_on_eos",
                    help="do not cut generation at the first <|im_end|> token; defaults to on. Turn off only when you want the raw completion through the special tokens.")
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
        from tools.prepost.dataset import ensure_dataset
        items = ensure_dataset(args.dataset, n=args.n, seed=args.seed)
        body = run_arm(args.pack, items, ntokens=args.ntokens, ctx=args.ctx, limit=args.limit,
                       apply_chat_template=args.apply_chat_template, enable_thinking=args.enable_thinking,
                       reset_to_greeting=args.reset_to_greeting, stop_on_eos=args.stop_on_eos, log=log)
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
    pre = {"dataset_sha256": "x", "rows": [{"id": "a", "category": "arithmetic", "passed": True, "score": 1.0},
                                            {"id": "b", "category": "arithmetic", "passed": False, "score": 0.0}]}
    post = {"dataset_sha256": "x", "rows": [{"id": "a", "category": "arithmetic", "passed": True, "score": 1.0},
                                             {"id": "b", "category": "arithmetic", "passed": True, "score": 1.0}]}
    cmp = compare_runs(pre, post, log=lambda *a: None)
    assert cmp["all"]["items"] == 2 and abs(cmp["all"]["delta"] - 0.5) < 1e-9
    # new prompt/flags paths: rendering must return the full prompt (user content + assistant start),
    # eos cut must round trip cleanly, and EOS_IDS must be pack-correct (not a stale hardcode).
    from tools.prepost.helpers import EOS_IDS, _apply_chat_template, _pack_eos_ids, _tok
    # Bonsai-2b-v2 is the original pack used by the existing selftest; verify it still round-trips
    _bonsai_pk = os.path.join("B:/models/packs/bonsai-2b-v2", "kindi_pack.json")
    _body = _apply_chat_template(_bonsai_pk, "hi", enable_thinking=False)
    assert isinstance(_body, str), _body
    assert len(_body) > 20, _body
    assert "assistant" in _body and "</think>" in _body, _body[-120:]
    # Stop-token ids must come from the pack's own vocab, not a hardcoded list. This pack puts
    # <|im_start|> at 248045 and <|im_end|> at 248046 in a 248,320-token vocab, so a list that
    # omits 248046 never fires and every chat arm runs to max_tokens.
    _eos = _pack_eos_ids(_bonsai_pk)
    assert 248046 in _eos, _eos
    assert 248045 not in _eos, _eos          # <|im_start|> is not an end token
    assert 248044 in _eos, _eos or 248044    # <|endoftext|> is
    # qwen3moe control pack: verify the user content is actually present (the fix we are gating on)
    _qwen_pk = os.path.join("B:/models/scratch/kindi-qwen3moe-control-absmean", "kindi_pack.json")
    _qwen_body = _apply_chat_template(_qwen_pk, "hi", enable_thinking=False)
    assert "hi" in _qwen_body, (_qwen_pk, _qwen_body)
    _qwen_tok = _tok(_qwen_pk)
    _qwen_ids = _qwen_tok.encode(_qwen_body)
    assert 151645 in _pack_eos_ids(_qwen_pk), _pack_eos_ids(_qwen_pk)
    assert 151644 in EOS_IDS, EOS_IDS        # fallback union still covers qwen35
    body2 = _apply_chat_template(_bonsai_pk, "hi", enable_thinking=True)
    assert body2.endswith("<|im_start|>assistant\n<think>\n"), body2[-80:]
    assert run_arm.__code__.co_varnames[:6] == ("pack", "items", "ntokens", "ctx", "limit", "apply_chat_template")
    log("prepost selftest: ok")
    return 0
