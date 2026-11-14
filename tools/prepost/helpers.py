import hashlib
import json
import os
import re
import time

from tools.prepost.score import score_outcome


def classify_failure(row, arm_ntokens=None):
    """Best-effort failure attribution from row fields (and optional arm ntokens).
    Distinguishes truncation/harness/parse issues from a scored wrong answer so
    we do not label ambiguous cases as 'model wrong' without evidence."""
    if row.get("passed"):
        return "pass"
    detail = str(row.get("detail") or "")
    out = str(row.get("output") or "")
    gen = row.get("generated_tokens")
    stop = row.get("stop_reason")
    max_hit = row.get("max_tokens_hit")
    if stop == "max_tokens" or max_hit is True:
        trunc = True
    elif gen is not None and arm_ntokens is not None and gen >= arm_ntokens and stop != "eos":
        trunc = True
    else:
        trunc = False
    tail = out[-240:]
    degen = False
    if out:
        if re.search(r"(Question:.*\n){3,}", out[-400:]):
            degen = True
        if len(set(tail.split())) <= 4 and len(tail.strip()) > 40:
            degen = True
        if re.search(r"(.{8,40})\1{3,}", tail):
            degen = True
    ot = str(row.get("outcome_type") or "")
    if detail.startswith("no_json") or detail.startswith("json:"):
        return "truncated_before_valid_json" if trunc else "parse_no_json"
    if detail.startswith("no_function") or detail.startswith("not_callable") or detail.startswith("exec:"):
        return "code_extract_or_exec_error"
    if trunc and degen:
        return "truncated_degenerate"
    if trunc:
        return "hit_max_tokens_unresolved"
    if degen:
        return "degenerate_output"
    if detail.startswith("got=") or detail.startswith("contains=") or detail.startswith("regex=") or detail.startswith("test"):
        return "wrong_value_or_answer"
    return "fail_other"

CODE = os.path.abspath(__file__)
ITERS = 2000
SEED = 7

def dataset_sha256(items):
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\0")
    return h.hexdigest()


# End-of-turn token names. The id is NOT a constant across packs: Bonsai/Qwen-im packs put
# <|im_end|> at 248046 (vocab length 248320), qwen35 variants at 151645. A hardcoded id list is
# how a working harness silently stops stopping: derive the ids from each pack's own vocab.json.
EOS_NAMES = ("<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<|end|>")

# Fallback union for a pack whose vocab.json is unreadable. Never the only source: see _pack_eos_ids.
EOS_IDS = frozenset((151644, 151645, 248046))

_EOS_CACHE = {}


def _pack_dir(pack):
    p = os.path.abspath(pack)
    return os.path.dirname(p) if p.endswith("kindi_pack.json") else p


def _pack_eos_ids(pack):
    """Stop-token ids read from this pack's vocab.json (token -> id map), cached per pack dir."""
    d = _pack_dir(pack)
    if d in _EOS_CACHE:
        return _EOS_CACHE[d]
    ids = set()
    try:
        with open(os.path.join(d, "vocab.json"), encoding="utf-8") as f:
            vocab = json.load(f)
        # Two shapes ship in real packs: {token: id} (qwen-style) and [token, ...] where the
        # index is the id (Bonsai-2b-v2, 248,320 entries). Handle both or the read silently
        # falls back to the union and 248044 is lost.
        if isinstance(vocab, dict):
            for name in EOS_NAMES:
                v = vocab.get(name)
                if isinstance(v, int):
                    ids.add(v)
        elif isinstance(vocab, list):
            wanted = set(EOS_NAMES)
            for i, name in enumerate(vocab):
                if name in wanted:
                    ids.add(i)
    except (OSError, ValueError):
        pass
    out = frozenset(ids) if ids else EOS_IDS
    _EOS_CACHE[d] = out
    return out


PREAMBLE_IDS = None


def _load_preamble_ids(pack):
    global PREAMBLE_IDS
    if PREAMBLE_IDS is not None:
        return PREAMBLE_IDS
    from kindi.tokenizer import Tok
    # accept either a pack dir or a kindi_pack.json path; if it is a json, walk up to the pack dir
    _p = os.path.abspath(pack)
    if _p.endswith("kindi_pack.json"):
        _p = os.path.dirname(_p)
    vocab = json.load(open(os.path.join(_p, "vocab.json"), encoding="utf-8"))
    merges = os.path.join(_p, "merges.txt")
    tok = Tok(vocab, merges)
    body = _apply_chat_template(_p, "hi", enable_thinking=False)
    ids = tok.encode(body)
    # preamble = everything up to (not including) the first assistant start marker.
    # This mirrors how run_arm uses PREAMBLE_IDS to replace only the greeting/assistant-start
    # when reset_to_greeting is on, so the user message is not thrown away.
    _as = body.find("<|im_start|>assistant")
    if _as != -1:
        ids = ids[: _as]
    PREAMBLE_IDS = ids
    return PREAMBLE_IDS


def _apply_chat_template(pack, prompt, enable_thinking=False):
    from kindi.chat import render, template_variant
    # accept either a pack dir or a kindi_pack.json path
    _pk = os.path.abspath(pack)
    if _pk.endswith("kindi_pack.json"):
        _pk_dir = os.path.dirname(_pk)
    else:
        _pk_dir = _pk
    messages = [{"role": "user", "content": prompt}]
    add_g, gen_prompt = render(messages, enable_thinking=enable_thinking,
                               variant=template_variant(os.path.join(_pk_dir, "kindi_pack.json")))
    # Return the full prompt so the user message is actually fed to the model.
    # (qwen35-variant templates put user content only in add_g, so returning gen_prompt alone
    #  silently drops every user message and makes chat-mode runs degenerate.)
    return add_g + gen_prompt


def _tok(pack):
    from kindi.tokenizer import Tok
    # accept either a pack directory or a kindi_pack.json path; if it is a json, walk up to the pack dir
    _p = os.path.abspath(pack)
    if _p.endswith("kindi_pack.json"):
        _p = os.path.dirname(_p)
    vocab = json.load(open(os.path.join(_p, "vocab.json"), encoding="utf-8"))
    merges = os.path.join(_p, "merges.txt")
    if not os.path.isfile(merges):
        raise SystemExit("tools.prepost: %s has no merges.txt" % pack)
    return Tok(vocab, merges)


def _stream_generate(eng, tok, prompt_ids, ntokens, enable_thinking=False, stop_on_eos=True, eos_ids=None):
    """Token-by-token generation that watches the decoded stream live.

    If enable_thinking is True (chat template opened <think>), wait for </think> to close
    before treating subsequent output as the answer; stop on EOS only after think is closed
    and answer text has started (so we don't cut mid-think on stray EOS). This lets the
    harness know when thinking ended and when an answer was given, instead of post-hoc truncation.
    """
    eos = EOS_IDS if eos_ids is None else eos_ids
    eng.reset()
    for i, t in enumerate(prompt_ids[:-1]):
        eng.feed(t, i)
    pos = len(prompt_ids) - 1
    last = prompt_ids[-1]
    out_ids = []
    in_think = bool(enable_thinking)
    think_closed = (not enable_thinking)
    answer_started = (not enable_thinking)
    think_close_idx = None
    answer_start_idx = None
    hit_eos = False
    eos_index = None
    stop_reason = "end"
    for _ in range(int(ntokens)):
        nxt = eng.step(last, pos)
        out_ids.append(nxt)
        pos += 1
        last = nxt
        if nxt in eos:
            hit_eos = True
            eos_index = len(out_ids) - 1
        text = tok.decode(list(out_ids))
        if in_think and not think_closed:
            j = text.find("</think>")
            if j != -1:
                think_closed = True
                think_close_idx = len(out_ids) - 1
        if think_closed and not answer_started:
            j = text.find("</think>")
            tail = text[j + len("</think>"):] if j != -1 else text
            if tail.strip():
                answer_started = True
                answer_start_idx = len(out_ids) - 1
            elif hit_eos and stop_on_eos:
                answer_started = True
                answer_start_idx = len(out_ids) - 1
        if hit_eos and stop_on_eos:
            if not in_think:
                stop_reason = "eos"
                break
            if think_closed and answer_started:
                stop_reason = "eos"
                break
            # EOS while still thinking/before answer: ignore and continue to budget
            hit_eos = False
            eos_index = None
    else:
        stop_reason = "max_tokens"
    if stop_reason != "eos" and len(out_ids) >= int(ntokens):
        stop_reason = "max_tokens"
    max_tokens_hit = (len(out_ids) >= int(ntokens) and stop_reason == "max_tokens")
    meta = {
        "hit_eos": hit_eos and stop_reason == "eos",
        "eos_index": eos_index if (hit_eos and stop_reason == "eos") else None,
        "max_tokens_hit": max_tokens_hit,
        "stop_reason": stop_reason,
        "in_think_opened": bool(in_think),
        "think_closed": bool(think_closed),
        "think_close_token_index": think_close_idx,
        "answer_started": bool(answer_started),
        "answer_start_token_index": answer_start_idx,
    }
    return out_ids, meta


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
    eos_ids = _pack_eos_ids(pack)
    eng = Engine(pack, ctx=ctx, log=lambda *a: None)
    log("pack %s, %d items, %d greedy tokens each, ctx %d, chat-template=%s thinking=%s reset-to-greeting=%s eos-stop=%s stream=%s"
        % (pack, len(tagged), ntokens, ctx, apply_chat_template, enable_thinking, bool(preamble_ids), stop_on_eos,
           bool(apply_chat_template or stop_on_eos)))
    rows = []
    t0 = time.time()
    for k, (it, ids) in enumerate(tagged):
        if apply_chat_template or stop_on_eos:
            out_ids, meta = _stream_generate(eng, tok, list(ids), int(ntokens),
                                             enable_thinking=enable_thinking and apply_chat_template,
                                             stop_on_eos=stop_on_eos, eos_ids=eos_ids)
            raw_out_ids = list(out_ids)
            hit_eos = meta["hit_eos"]
            max_tokens_hit = meta["max_tokens_hit"]
            stop_reason = meta["stop_reason"]
        else:
            raw_out_ids = eng.generate(list(ids), int(ntokens))
            out_ids = raw_out_ids
            hit_eos = False
            max_tokens_hit = (len(raw_out_ids) >= int(ntokens))
            stop_reason = "max_tokens" if max_tokens_hit else "end"
            meta = {}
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
            "generated_tokens_raw": len(raw_out_ids),
            "hit_eos": hit_eos,
            "max_tokens_hit": max_tokens_hit,
            "stop_reason": stop_reason,
            "passed": bool(sc.get("passed")),
            "score": 1.0 if sc.get("passed") else 0.0,
            "detail": sc.get("detail", ""),
            "outcome_type": sc.get("type") or (it.get("outcome") or {}).get("type"),
        }
        rec.update({k2: v2 for k2, v2 in meta.items() if k2 not in rec})
        rec["failure_reason"] = classify_failure(rec, int(ntokens))
        rows.append(rec)
        if log and (k < 5 or (k + 1) % 50 == 0 or k == len(tagged) - 1):
            _line = ("  %4d %-14s %-16s %s  %s stop=%s think_closed=%s ans=%s" % (
                   k + 1, rec["id"], rec["category"],
                   "PASS" if rec["passed"] else "fail", rec.get("detail", ""),
                   rec.get("stop_reason"), rec.get("think_closed"), rec.get("answer_started")))
            try:
                log(_line)
            except UnicodeEncodeError:
                log(_line.encode("utf-8", errors="replace").decode("utf-8"))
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
                  "preamble_ids": preamble_ids if preamble_ids is not None else None,
                  "stream_generate": True, "eos_ids": sorted(eos_ids)},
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
