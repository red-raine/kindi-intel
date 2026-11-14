"""Where does a two-token verify lose to two plain steps? A paired probe of `kc_step2`'s parts.

The question this answers is narrow on purpose. B0 stage timing on nyx showed the fused GEMV pass for two tokens costs
~1.45x one step (15.95 ms vs 10.96 ms) while the whole `kc_step2` call costs ~2.19x (28.33 ms vs 12.95 ms). So the
matmul fusion is *not* the loss; ~13 ms of per-pass work outside the GEMVs is. `kc_step2` copies the GDN recurrent
state of every GDN layer (18 x (NV*HK*HK + 3*CONV_CH) floats ~ 18.9 MB) after token 0 so a rejected draft can roll
back without replaying token 0, and it did that copy on one thread inside an `omp single`.

This measures, on the same state and the same tokens, in one process and in one run:

  step      one token, head => the plain decode step
  step2     two tokens in one weight pass, snapshot on (the shipped path)
  no-snap   the same call with snap = NULL: identical arithmetic, no rollback state written
  rollback  kc_state_load, the price a *rejected* draft pays on top of no-snap

`step2 - no-snap` is the snapshot's cost with everything else held fixed, and `no-snap` is the floor a cheaper
snapshot scheme can reach. Every arm starts from the same state (the prefix is re-fed untimed before each sample) and
the arms are checked against each other: no-snap must return the same tokens as step2, and step2's two tokens must
match two sequential steps.

  python -m tools.specbench.probe --pack B:/models/packs/bonsai-2b-v2 --corpus B:/models/corpora/scale-gate/pycode/pycode.txt
  python -m tools.specbench.probe --pack ... --prefix 60 --reps 7 --json out.json

Numbers are medians over `--reps` samples of the same call, and the min is printed beside it: on a shared machine the
median is the honest one and a median that is far above the min means the host was noisy, not that the kernel is slow.
"""
import argparse
import ctypes
import json
import os
import statistics
import time


def _times(lib):
    """the seven kc_times counters (seconds), see kc_get_times"""
    buf = (ctypes.c_double * 8)()
    lib.kc_get_times(buf)
    return list(buf)[:7]


def _pct(xs, q):
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def main(argv=None):
    ap = argparse.ArgumentParser(description="paired step / step2 / no-snapshot / rollback probe")
    ap.add_argument("--pack", default=os.environ.get("KINDI_PACK"), help="a CPU pack (default: KINDI_PACK)")
    ap.add_argument("--corpus", required=True, help="text file: the prefix is the first N tokens of it")
    ap.add_argument("--prefix", type=int, default=60, help="tokens of prefill before the measured calls")
    ap.add_argument("--reps", type=int, default=5, help="samples per arm; medians are reported")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--json", default=None, help="write the result to this path")
    ap.add_argument("--times", action="store_true",
                    help="also print the kernel's per-stage counters for one step and for one two-token pass")
    a = ap.parse_args(argv)
    if not a.pack:
        raise SystemExit("probe: give --pack (or set KINDI_PACK)")

    from kindi.cpu import Engine
    from kindi.tokenizer import Tok

    os.environ["KINDI_DEVICE"] = "cpu"
    eng = Engine(a.pack, ctx=a.ctx, log=lambda *x: None)
    tok = Tok(eng.vocab, os.path.join(a.pack, "merges.txt"))
    ids = tok.encode(open(a.corpus, encoding="utf-8", errors="replace").read())
    if len(ids) < a.prefix + 4:
        raise SystemExit("probe: %s holds %d tokens, too few for a %d-token prefix"
                         % (a.corpus, len(ids), a.prefix))
    pre = ids[:a.prefix]
    t1 = ids[a.prefix + 1]          # the token the pass drafts; the step's own target is `pre[-1]`'s successor
    pos = a.prefix
    lib, m, m2 = eng.lib, ctypes.byref(eng.m), ctypes.byref(eng.m2)
    snap = eng.snap.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    PF = ctypes.POINTER(ctypes.c_float)

    def restore():
        """the same state for every sample: replay the prefix, untimed"""
        eng.reset()
        for i, t in enumerate(pre[:-1]):
            eng.feed(t, i)

    def step_one():
        return int(lib.kc_step(m, int(pre[-1]), pos - 1, 1))

    def step_two_seq():
        x = int(lib.kc_step(m, int(pre[-1]), pos - 1, 1))
        return x, int(lib.kc_step(m, int(t1), pos, 1))

    def step2(snap_ptr):
        out = (ctypes.c_int * 2)()
        lib.kc_step2(m, m2, int(pre[-1]), int(t1), pos - 1, 1, ctypes.byref(out),
                     snap_ptr if snap_ptr is not None else ctypes.cast(None, PF))
        return int(out[0]), int(out[1])

    def rollout():
        lib.kc_state_load(m, snap)

    arms = [("step", step_one), ("step2 (snapshot)", lambda: step2(snap)),
            ("step2 (no snapshot)", lambda: step2(None)), ("rollback", rollout)]
    times = dict((n, []) for n, _ in arms)
    tokens = {}
    for r in range(a.reps):
        for name, fn in arms:
            restore()
            if name.startswith("rollback"):
                step2(snap)                     # a rollback only happens after a two-token pass
            t = time.perf_counter()
            got = fn()
            times[name].append((time.perf_counter() - t) * 1e3)
            if name != "rollback":
                tokens.setdefault(name, got)
                if tokens[name] != got:
                    raise SystemExit("probe: %s returned %s on rep %d, %s on rep 0 - the state is not the same "
                                     "before every sample" % (name, got, r, tokens[name]))

    want = tokens["step2 (snapshot)"]
    restore()                              # step_two_seq advances two positions, so it runs once, off the timers
    seq = step_two_seq()
    if seq != want:
        raise SystemExit("probe: step2 returned %s but two sequential steps returned %s" % (want, seq))
    if tokens["step2 (no snapshot)"] != want:
        raise SystemExit("probe: the no-snapshot arm returned %s, the shipped path %s - snap changed the arithmetic"
                         % (tokens["step2 (no snapshot)"], want))

    base = statistics.median(times["step"])
    rows = []
    for name, _ in arms:
        xs = times[name]
        med, mn = statistics.median(xs), min(xs)
        rows.append({"arm": name, "median_ms": round(med, 2), "min_ms": round(mn, 2),
                     "p84_ms": round(_pct(xs, 0.84), 2), "reps": len(xs),
                     "x_step": round(med / base, 3) if base else None})
    out = {"pack": os.path.basename(a.pack.rstrip("/\\")), "corpus": os.path.basename(a.corpus),
           "prefix": a.prefix, "tokens": [int(pre[-1]), int(t1)], "pos": pos - 1, "threads": os.environ.get("OMP_NUM_THREADS"),
           "reps": a.reps, "rows": rows,
           "snapshot_cost_ms": round(statistics.median(times["step2 (snapshot)"])
                                     - statistics.median(times["step2 (no snapshot)"]), 2),
           "step2_over_step": round(statistics.median(times["step2 (snapshot)"]) / base, 3),
           "nosnap_over_step": round(statistics.median(times["step2 (no snapshot)"]) / base, 3)}

    print("probe: %s, %s, prefix %d, %d reps%s" % (out["pack"], out["corpus"], a.prefix, a.reps,
                                                   ", OMP_NUM_THREADS=%s" % out["threads"] if out["threads"] else ""))
    print("  %-20s %9s %9s %9s %7s" % ("arm", "median ms", "min ms", "p84 ms", "x step"))
    for r in rows:
        print("  %-20s %9.2f %9.2f %9.2f %7.3f" % (r["arm"], r["median_ms"], r["min_ms"], r["p84_ms"], r["x_step"]))
    STAGES = ["embed", "norm+fold", "gemv", "gdn-other", "attn-other", "ffn-other", "head"]
    if a.times:
        print("  stage counters (ms of thread 0 between sync points; gemv2's own time is the `gemv` row)")
        print("    %-12s %9s %9s %9s" % ("stage", "step", "step2", "step2-step"))
        st = {}
        for name, fn in (("step", step_one), ("step2", lambda: step2(None))):
            vals = []
            for _ in range(max(3, a.reps)):
                restore()
                lib.kc_reset_times()
                fn()
                vals.append(list(_times(lib)))
            st[name] = [round(statistics.median([v[i] for v in vals]) * 1e3, 2) for i in range(7)]
        for i, s in enumerate(STAGES):
            print("    %-12s %9.2f %9.2f %9.2f" % (s, st["step"][i], st["step2"][i], st["step2"][i] - st["step"][i]))
        out["stages_ms"] = st
    print("  step2 / step            %.3fx" % out["step2_over_step"])
    print("  step2(no snap) / step   %.3fx   (the floor a cheaper snapshot can reach)" % out["nosnap_over_step"])
    print("  snapshot cost           %.2f ms per pass (%+.2f of a step)"
          % (out["snapshot_cost_ms"], out["snapshot_cost_ms"] / base))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print("  wrote %s" % a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
