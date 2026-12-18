import hashlib
import json
import os
import time

from tools.prepost.score import score_outcome

CODE = os.path.abspath(__file__)
ITERS = 2000
SEED = 7

def dataset_sha256(items):
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\0")
    return h.hexdigest()


EOS_IDS = frozenset((248046,))


PREAMBLE_IDS = None


def _load_preamble_ids(pack):
    global PREAMBLE_IDS
    if PREAMBLE_IDS is not None:
        return PREAMBLE_IDS
    from kindi.tokenizer import Tok
    vocab = json.load(open(os.path.join(pack, "vocab.json"), encoding="utf-8"))
    merges = os.path.join(pack, "merges.txt")
    tok = Tok(vocab, merges)
    body = _apply_chat_template(pack, "hi", enable_thinking=False)
    ids = tok.encode(body)
    PREAMBLE_IDS = ids
    return PREAMBLE_IDS


def _apply_chat_template(pack, prompt, enable_thinking=False):
    from kindi.chat import render, template_variant
    messages = [{"role": "user", "content": prompt}]
    _, gen_prompt = render(messages, enable_thinking=enable_thinking,
                           variant=template_variant(os.path.join(pack, "kindi_pack.json")))
    return gen_prompt


def _tok(pack):
    from kindi.tokenizer import Tok
    vocab = json.load(open(os.path.join(pack, "vocab.json"), encoding="utf-8"))
    merges = os.path.join(pack, "merges.txt")
    if not os.path.isfile(merges):
        raise SystemExit("tools.prepost: %s has no merges.txt" % pack)
    return Tok(vocab, merges)


def run_arm(pack, items, ntokens=200, ctx=None, limit=0, apply_chat_template=False,
            enable_thinking=False, reset_to_greeting=False, stop_on_eos=True, log=print):
    from kindi.cpu import Engine
    if limit and limit > 0:
        items = items[:int(limit)]
    tok = _tok(pack)
    tagged = []
    preamble_ids = None if not reset_to_greeting else _load_preamble_ids(pack)
    for it in items:
        if apply_chat_template:
            body = _apply_chat_template(pack, it["prompt"], enable_thinking=enable_thinking)
            ids = tok.encode(body)
            if preamble_ids is not None:
                ids = preamble_ids + ids[len(preamble_ids):]
        else:
            ids = tok.encode(it["prompt"])
        tagged.append((it, ids))
    ctx = int(ctx) if ctx else (max((len(ids) for _it, ids in tagged), default=0) + ntokens + 8)
    eng = Engine(pack, ctx=ctx, log=lambda *a: None)
    log("pack %s, %d items, %d greedy tokens each, ctx %d, chat-template=%s thinking=%s reset-to-greeting=%s eos-stop=%s"
        % (pack, len(tagged), ntokens, ctx, apply_chat_template, enable_thinking, bool(preamble_ids), stop_on_eos))
    rows = []
    t0 = time.time()
    for k, (it, ids) in enumerate(tagged):
        out_ids = eng.generate(list(ids), int(ntokens))
        if stop_on_eos:
            cut = 0
            for i, t in enumerate(out_ids):
                if t in EOS_IDS:
                    cut = i + 1
                    break
            out_ids = out_ids[:cut] if cut else out_ids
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
            _line = ("  %4d %-14s %-16s %s  %s" % (k + 1, rec["id"], rec["category"],
                   "PASS" if rec["passed"] else "fail", rec.get("detail", "")))
            _b = _line.encode("utf-8", errors="replace")
            try:
                log(_b.decode("utf-8"))
            except UnicodeEncodeError:
                log(("  %4d %-14s %-5s %s" % (k + 1, rec["id"], rec["category"],
                      "pass" if rec["passed"] else "fail")).encode("utf-8", errors="replace").decode("utf-8"))
    body = {
        "pack": os.path.abspath(pack),
        "ntokens": int(ntokens),
        "ctx": ctx,
        "items": len(rows),
        "dataset_sha256": dataset_sha256(items),
        "seconds": time.time() - t0,
        "rows": rows,
        "summary": _summarize(rows),
        "flags": {"apply_chat_template": apply_chat_template, "enable_thinking": enable_thinking,
                  "reset_to_greeting": bool(preamble_ids), "stop_on_eos": stop_on_eos,
                  "preamble_ids": preamble_ids if preamble_ids is not None else None},
    }
    return body


def _summarize(rows):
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
