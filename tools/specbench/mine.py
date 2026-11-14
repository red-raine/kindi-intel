"""Mine on-policy draft-accept decisions (token-identical verifier) over a text corpus.

Runs greedy speculative decoding through cache.Runner with KINDI_SPEC_LOG enabled and
reports acceptance. Use this to quantify per-domain headroom for a learned drafter.
"""
import argparse
import json
import os
import time


def load_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def tokwindows(eng, txt, plen, toks, n, offset=0):
    ids = eng.tokenize(txt)
    start = max(0, min(offset, len(ids) - plen - toks - 1))
    return [ids[i:i + plen] for i in range(start, len(ids) - plen - toks, plen * 4)][:n]


class _prog(dict):
    def update(self, *a, **kw): self.update(kw or (a[0] if a else {}))


def run(prompt, ntok, eng, pack, state, ctx, log_path):
    from kindi.cache import Runner
    cfg = {"checkpoint_every": 1000000000, "park_max": 0, "checkpoint_budget_mb": 2048,
           "prefix_min": 1 << 30, "prefix_max": 0, "state_dir": state}
    os.environ["KINDI_SPEC_LOG"] = log_path
    runner = Runner(eng, cfg, "mine", print, _prog())
    eng.reset(); runner.tokens = []; runner.ckpt.clear(); runner.parked = []
    nxt, _ = runner.prepare(prompt, len(prompt))
    assert runner.spec_begin(True), "mine: spec_begin refused (KINDI_CPU_SPEC=0?)"
    for _ in range(ntok):
        nxt = runner.spec_next(nxt)
    st = runner.spec_stop()
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--plen", type=int, default=48)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--log", required=True, help="JSONL path for per-draft records (KINDI_SPEC_LOG)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    os.environ["KINDI_DEVICE"] = "cpu"
    os.environ["KINDI_CPU_SPEC"] = "1"
    os.environ.setdefault("KINDI_SPEC_GATE", "0")   # measure raw acceptance, not gated fallback
    from kindi.cpu import Engine
    from kindi.tokenizer import Tok
    eng = Engine(args.pack, ctx=args.ctx)
    tok = Tok(eng.vocab, os.path.join(args.pack, "merges.txt"))
    ids = tok.encode(load_text(args.corpus))
    start = max(0, min(args.offset, len(ids) - args.plen - args.tokens - 1))
    windows = [ids[i:i + args.plen] for i in range(start, len(ids) - args.plen - args.tokens, args.plen * 4)][:args.prompts]
    name = os.path.basename(args.corpus)
    state = os.path.join(args.pack, "..", "specbench-state")
    # truncate log
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    open(args.log, "w", encoding="utf-8").close()
    rows = []
    print("mine: %s, %d prompts of %d + %d, gate=%s (raw)" % (name, len(windows), args.plen, args.tokens, os.environ["KINDI_SPEC_GATE"]))
    for i, prompt in enumerate(windows):
        t0 = time.time()
        st = run(prompt, args.tokens, eng, args.pack, state, args.ctx, args.log)
        dt = time.time() - t0
        drafted = (st or {}).get("drafted", 0)
        accepted = (st or {}).get("accepted", 0)
        rate = (accepted / drafted) if drafted else 0.0
        rows.append({"prompt": i, "drafted": drafted, "accepted": accepted, "rate": round(rate, 4), "s": round(dt, 2)})
        print("  prompt %d: %d/%d = %.3f  %.2fs" % (i, accepted, drafted, rate, dt))
    td = sum(r["drafted"] for r in rows); ta = sum(r["accepted"] for r in rows)
    summary = {"corpus": name, "drafted": td, "accepted": ta, "rate": round((ta / td) if td else 0.0, 4), "rows": rows}
    print("  total: %d/%d = %.3f  (log %s)" % (ta, td, summary["rate"], args.log))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("  wrote %s" % args.json)


if __name__ == "__main__":
    main()
