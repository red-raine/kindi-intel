"""How often is a free drafter right, and does a static corpus spine buy anything?

`kc_step2` is now measured at 1.52x one step on nyx (docs/SPEC-RESEARCH-2026-11-13.md §13), so a one-token draft
pays only when its acceptance p clears ~0.52: a pass costs 1.52 steps and returns 1 + p tokens. Acceptance is
therefore the whole question, and it can be measured without touching the kernel: generate the greedy continuation
once with `Engine.generate`, then replay it offline against a drafter and count how many proposals it would have
accepted. The continuation is the sequence the shipped path must reproduce, so a proposal that matches it is exactly
a proposal `kc_step2` would have accepted - token identity is automatic, not asserted.

Three drafters are compared on the same continuations:

  dynamic   the shipped `cpu.Ngram(nmax=4)` over prompt + generated tokens (what the engine does today)
  spine     the same dynamic index, falling back to a static index built from a *disjoint* slice of the corpus
  longest   the longest contiguous suffix match in context (the A1 probe, kept here as a control)

The spine arm answers one question with a number: on this corpus, do tokens from a corpus slice the prompt never saw
predict the model's own continuation better than the context does? A spine indexed from the window it is evaluated on
would answer yes for the wrong reason, so `--spine-frac` splits the token stream and prompts are drawn only from the
part that is *not* in the spine.

  python -m tools.specbench.accept --pack B:/models/packs/bonsai-2b-v2 --corpus B:/models/corpora/scale-gate/pycode/pycode.txt
  python -m tools.specbench.accept --pack ... --corpus ... --spine-frac 0.5 --prompts 6 --tokens 64 --json out.json
"""
import argparse
import json
import os


class Spine(object):
    """pattern -> position of its most recent occurrence, over a fixed token stream (a static n-gram table)"""

    def __init__(self, ids, nmax=4, nmin=1):
        self.ids, self.nmax, self.nmin, self.idx = ids, nmax, nmin, {}
        for i in range(len(ids)):
            for n in range(nmin, nmax + 1):
                if i - n >= 0:
                    self.idx[tuple(ids[i - n:i])] = i

    def propose(self, hist, k):
        for n in range(min(self.nmax, len(hist)), self.nmin - 1, -1):
            j = self.idx.get(tuple(hist[-n:]))
            if j is not None and tuple(self.ids[j - n:j]) == tuple(hist[-n:]):
                return list(self.ids[j:j + k])
        return []


class Dynamic(object):
    """the shipped drafter, seeded with the prompt and fed the greedy token after every pass"""

    def __init__(self, prompt):
        from kindi.cpu import Ngram
        self.ng, self.hist = Ngram(), list(prompt)
        for t in prompt:
            self.ng.push(t)

    def push(self, t):
        self.ng.push(t)
        self.hist.append(t)

    def propose(self, k):
        return self.ng.propose(k)


class WithSpine(Dynamic):
    """the same dynamic index, then the static spine when the context has no match"""

    def __init__(self, prompt, spine):
        Dynamic.__init__(self, prompt)
        self.spine = spine

    def propose(self, k):
        return self.ng.propose(k) or self.spine.propose(self.hist, k)


class Longest(Dynamic):
    """the longest contiguous suffix match anywhere earlier in the sequence"""

    def __init__(self, prompt, nmax=128):
        Dynamic.__init__(self, prompt)
        self.nmax = nmax

    def propose(self, k):
        h, L = self.hist, len(self.hist)
        for n in range(min(self.nmax, L - 2), 0, -1):
            pat = h[L - n:]
            for j in range(L - n - 1, -1, -1):
                if h[j:j + n] == pat:
                    return list(h[j + n:j + n + k])
        return []


def walk(prompt, cont, make, k=1):
    """(accepted, drafted) for one continuation: every pass proposes k, the sequence advances by the greedy token"""
    d = make(prompt)
    acc = drf = 0
    for t in cont:
        p = d.propose(k)
        if p:
            drf += 1
            acc += int(p[0] == t)
        d.push(t)
    return acc, drf


def main(argv=None):
    ap = argparse.ArgumentParser(description="drafter acceptance over greedy continuations (offline, exact)")
    ap.add_argument("--pack", default=os.environ.get("KINDI_PACK"))
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=64, help="tokens of greedy continuation per prompt")
    ap.add_argument("--plen", type=int, default=48, help="prompt length in tokens")
    ap.add_argument("--spine-frac", type=float, default=0.5,
                    help="fraction of the token stream the spine is built from; prompts come from the rest")
    ap.add_argument("--offset", type=int, default=0,
                    help="skip this many tokens of the prompt side before the first window (default 0): acceptance "
                         "is text-dependent, so a slice has to be nameable")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--shipped", action="store_true",
                    help="also run the shipped generate_spec on the same windows, to check the walk against it")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if not a.pack:
        raise SystemExit("accept: give --pack (or set KINDI_PACK)")

    from kindi.cpu import Engine
    from kindi.tokenizer import Tok

    os.environ["KINDI_DEVICE"] = "cpu"
    eng = Engine(a.pack, ctx=a.ctx, log=lambda *x: None)
    tok = Tok(eng.vocab, os.path.join(a.pack, "merges.txt"))
    ids = tok.encode(open(a.corpus, encoding="utf-8", errors="replace").read())
    cut = int(len(ids) * a.spine_frac)
    spine = Spine(ids[:cut])
    rest = ids[cut:]
    if len(rest) < a.plen + a.tokens + 8:
        raise SystemExit("accept: %s leaves %d tokens after the spine cut, too few for %d-token prompts"
                         % (a.corpus, len(rest), a.plen))
    start = max(0, min(len(rest) - a.plen - a.tokens - 1, a.offset))
    windows = [rest[i:i + a.plen] for i in range(start, len(rest) - a.plen - a.tokens, a.plen * 4)][:a.prompts]
    print("accept: %s, %d tokens (%d in the spine), %d prompts of %d + %d generated"
          % (os.path.basename(a.corpus), len(ids), cut, len(windows), a.plen, a.tokens))

    arms = (("dynamic", lambda p: Dynamic(p)), ("spine", lambda p: WithSpine(p, spine)),
            ("longest", lambda p: Longest(p)))
    tot = dict((n, [0, 0]) for n, _ in arms)
    ship = [0, 0]
    per = []
    for i, w in enumerate(windows):
        cont = eng.generate(w, a.tokens)          # the reference the speculative path has to reproduce
        row = {"prompt": i}
        if a.shipped:
            from kindi.cpu import generate_spec
            st = {}
            sh = generate_spec(eng, w, a.tokens, k=1, stats=st)
            row["shipped"] = [st["accepted"], st["drafted"]]
            row["shipped_identical"] = list(sh[:a.tokens]) == list(cont)
            ship[0] += st["accepted"]
            ship[1] += st["drafted"]
        for name, make in arms:
            acc, drf = walk(w, cont, make)
            tot[name][0] += acc
            tot[name][1] += drf
            row[name] = [acc, drf]
        per.append(row)
        print("  prompt %d: dynamic %d/%d  spine %d/%d  longest %d/%d%s"
              % (i, row["dynamic"][0], row["dynamic"][1], row["spine"][0], row["spine"][1],
                 row["longest"][0], row["longest"][1],
                 "  shipped %d/%d%s" % (row["shipped"][0], row["shipped"][1],
                                        "" if row["shipped_identical"] else " (NOT identical!)") if a.shipped else ""))

    out = {"pack": os.path.basename(a.pack.rstrip("/\\")), "corpus": os.path.basename(a.corpus),
           "tokens": a.tokens, "prompts": len(windows), "plen": a.plen, "spine_frac": a.spine_frac,
           "per_prompt": per}
    for name, _ in arms:
        acc, drf = tot[name]
        out[name] = {"accepted": acc, "drafted": drf, "rate": round(acc / drf, 4) if drf else None}
        print("  %-8s %4d/%4d = %s" % (name, acc, drf, ("%.3f" % (acc / drf)) if drf else "-"))
    if a.shipped:
        out["shipped"] = {"accepted": ship[0], "drafted": ship[1],
                          "rate": round(ship[0] / ship[1], 4) if ship[1] else None}
        print("  %-8s %4d/%4d = %s   (the engine's own counter on the same windows)"
              % ("shipped", ship[0], ship[1], ("%.3f" % (ship[0] / ship[1])) if ship[1] else "-"))
    print("  break-even at a 1.52x pass: p > 0.52  (1 + p tokens per pass beats 1.52 plain steps)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print("  wrote %s" % a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
