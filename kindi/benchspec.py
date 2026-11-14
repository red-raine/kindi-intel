"""kindi bench-spec: speculative decode on real text, measured through the tokenizer.

The two arms are the shipped ones - `cpu.Engine.generate` (plain greedy) and `cpu.generate_spec` (n-gram draft, one
token per pass, verified by the two-token GEMV). The prompts are windows of a text file tokenised by the pack's own
tokenizer, so the numbers describe real text instead of synthetic token ids. The speculative arm must reproduce the
plain one token for token or the run fails.

Prefill is removed by cancellation rather than estimated: each arm also runs the same prompt with `--tokens 1`, and
the decode rate is (t(n) - t(1)) / (n - 1). At 48-token prompts prefill is a quarter of the time, so estimating it from
a separate read would swing the ratio by several points.

  kindi bench-spec README.md
  kindi bench-spec docs/BENCHMARKS.md --tokens 128 --prompts 8 --prompt-len 48
"""
import os
import time


def _load():
    """the host's 1-minute load, printed with the result: this box is shared, and load explains a bad run"""
    get = getattr(os, "getloadavg", None)      # absent on Windows
    if get is None:
        return float("nan")
    try:
        return get()[0]
    except OSError:
        return float("nan")


def run(cfg, log=print, text=None, n=128, prompts=8, plen=48, offset=0):
    if os.environ.get("KINDI_DEVICE", "gpu") != "cpu":
        raise SystemExit("kindi bench-spec measures the CPU engine's speculative path: set KINDI_DEVICE=cpu "
                         "(the GPU engines use KINDI_SPEC instead)")
    if not text:
        raise SystemExit("kindi bench-spec: give a text file to read prompts from (prose or code)")
    from .cpu import generate_spec
    from .engine import make_engine
    from .tokenizer import Tok

    pack = cfg["pack"]
    try:
        raw = open(text, encoding="utf-8", errors="replace").read()
    except OSError as e:
        raise SystemExit("kindi bench-spec: cannot read %s (%s)" % (text, e))
    eng = make_engine(pack, ctx=cfg["ctx"], log=log)
    tok = Tok(eng.vocab, os.path.join(pack, "merges.txt"))
    ids = tok.encode(raw)
    if len(ids) < plen + 8:
        raise SystemExit("kindi bench-spec: %s holds %d tokens, too few for %d-token prompts" % (text, len(ids), plen))
    # `offset` skips that many tokens before the first window: acceptance is text-dependent (0.715 on the first half
    # of a corpus file, 0.859 on the second, same model and drafter), so a slice has to be nameable to be compared.
    start = max(0, min(len(ids) - plen - n - 1, int(offset)))
    windows = [ids[i:i + plen] for i in range(start, len(ids) - plen, plen * 6)][:prompts]
    log("bench-spec: %s, %d tokens of text, %d prompts of %d tokens from token %d, %d new tokens each"
        % (text, len(ids), len(windows), plen, start, n))

    acc = drf = 0
    one_plain = one_spec = t_plain = t_spec = 0.0
    same = 0
    ratios = []
    load0 = _load()
    for i, ids_p in enumerate(windows):
        # each arm at n and at 1: the difference cancels the prefill and the first token
        t0 = time.time(); eng.generate(ids_p, 1); p1 = time.time() - t0
        t0 = time.time(); generate_spec(eng, ids_p, 1, k=1, stats={}); s1 = time.time() - t0
        t0 = time.time(); plain = eng.generate(ids_p, n); pn = time.time() - t0
        t0 = time.time()
        st = {}
        spec = generate_spec(eng, ids_p, n, k=1, stats=st)
        sn = time.time() - t0
        one_plain += p1; one_spec += s1; t_plain += pn; t_spec += sn
        # per-prompt ratio as well as the sums: on a shared host the drift between prompts is larger than the effect
        # being measured, and one slow prompt must not decide the answer by itself
        d_plain, d_spec = pn - p1, sn - s1
        # a non-positive delta means the cancellation produced noise (too few tokens, or a prefill that landed on a
        # core that changed speed); the prompt is printed but kept out of the median rather than inverting the sign
        ok = d_plain > 0 and d_spec > 0
        ratios.append(d_plain / d_spec if ok else float("nan"))
        log("  prompt %d: plain %.2fs - %.2fs = %+.2fs, spec %.2fs - %.2fs = %+.2fs  (%s)"
            % (i, pn, p1, d_plain, sn, s1, d_spec, ("%.3fx" % ratios[-1]) if ok else "unusable"))

        acc += st["accepted"]
        drf += st["drafted"]
        eq = list(plain[:n]) == list(spec[:n])
        same += eq
        if not eq:
            log("  prompt %d: the speculative arm differs from plain greedy at token %d"
                % (i, next(k for k in range(n) if plain[k] != spec[k])))

    per_arm = (n - 1) * len(windows)                 # tokens in the decode-only part of each arm
    dec_plain = t_plain - one_plain
    dec_spec = t_spec - one_spec
    good = sorted(r for r in ratios if r == r)
    med = (good[len(good) // 2] if len(good) % 2 else
           0.5 * (good[len(good) // 2 - 1] + good[len(good) // 2])) if good else float("nan")
    log("plain greedy         %6.2f tokens/s" % (per_arm / dec_plain))
    log("speculative (n-gram) %6.2f tokens/s  %.3fx" % (per_arm / dec_spec, dec_plain / dec_spec))
    log("per-prompt ratio     median %.3fx of %d usable prompts (%.3f..%.3f), load %.2f"
        % (med, len(good), good[0] if good else float("nan"), good[-1] if good else float("nan"), load0))
    log("draft acceptance     %d/%d = %.3f  (break-even is 0.52 at a 1.52x pass)" % (acc, drf, acc / max(1, drf)))
    log("identical to greedy  %d/%d prompts" % (same, len(windows)))
    if same != len(windows):
        log("kindi bench-spec: the speculative path changed the output - that is a bug, not a speed-up")
        return 1
    return 0
