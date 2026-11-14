"""Does the acceptance gate pay? Three arms through the *serving* loop, timed on real text.

`kindi bench-spec` measures `cpu.generate_spec`, which is a re-implementation of the loop; the loop the server
actually runs is `cache.Runner.spec_begin/spec_next` (with `spec_stop` for the stop path). This tool drives that one,
so a change to the gate is measured where it ships. Three arms over the same prompt windows:

  plain     `Runner.step` only, speculation off
  gated     `spec_next` with KINDI_SPEC_GATE (default 0.55): a request below the floor stops drafting
  ungated   `spec_next` with the gate off, i.e. what the branch measured before the gate existed

Prefill is removed by cancellation, as in `bench-spec`: each arm also runs the same prompt with `--tokens 1`, and the
rate is (t(n) - t(1)) / (n - 1). The three arms must emit identical tokens; a mismatch stops the run, because a
speed number on a different output is not a comparison.

  python -m tools.specbench.gate --pack B:/models/packs/bonsai-2b-v2 \
      --corpus B:/models/corpora/scale-gate/prose/prose.txt --tokens 96 --prompts 4
"""
import argparse
import json
import os
import time


def _runner(eng, cfg, log):
    from kindi.cache import Runner
    rc = dict(cfg)
    rc.update(state_dir=os.path.join(eng.pack, "..", "specbench-state"), checkpoint_every=10 ** 9,
              park_max=0, prefix_max=0, prefix_min=10 ** 9)
    return Runner(eng, rc, "specbench", log)


def _run(eng, runner, prompt, n, spec, log):
    """greedy `n` tokens from `prompt` through the shipped loop; returns (time, tokens, counters)"""
    runner.tokens = []
    eng.reset()
    t = time.perf_counter()
    nxt = None
    for tok in prompt:
        nxt = runner.step(tok)                       # prepare(): the prompt, then one step
    spec_on = runner.spec_begin(True) if spec else False
    if spec and not spec_on:
        raise SystemExit("gate: spec_begin refused to start (KINDI_CPU_SPEC=0?) - the two spec arms would be plain")
    seq = [nxt]
    while len(seq) < n:
        nxt = runner.spec_next(nxt) if spec_on else runner.step(nxt)
        seq.append(nxt)
    dt = time.perf_counter() - t
    st = runner.spec_stop() if spec_on else None
    return dt, seq, st


def main(argv=None):
    ap = argparse.ArgumentParser(description="the acceptance gate, measured through cache.Runner")
    ap.add_argument("--pack", default=os.environ.get("KINDI_PACK"))
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--plen", type=int, default=48)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--gate", type=float, default=0.55)
    ap.add_argument("--gate-n", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if not a.pack:
        raise SystemExit("gate: give --pack (or set KINDI_PACK)")

    os.environ["KINDI_DEVICE"] = "cpu"
    os.environ["KINDI_CPU_SPEC"] = "1"          # the server's switch; this tool measures the loop behind it
    from kindi.cpu import Engine
    from kindi.tokenizer import Tok

    eng = Engine(a.pack, ctx=a.ctx, log=lambda *x: None)
    tok = Tok(eng.vocab, os.path.join(a.pack, "merges.txt"))
    ids = tok.encode(open(a.corpus, encoding="utf-8", errors="replace").read())
    start = max(0, min(len(ids) - a.plen - a.tokens - 1, a.offset))
    windows = [ids[i:i + a.plen] for i in range(start, len(ids) - a.plen, a.plen * 6)][:a.prompts]
    log = lambda *x: print(*x) if x else None
    runner = _runner(eng, {"ctx": a.ctx}, log)
    print("gate: %s, %d prompts of %d + %d, gate %.2f after %d drafts"
          % (os.path.basename(a.corpus), len(windows), a.plen, a.tokens, a.gate, a.gate_n))

    rows, tot = [], {}
    for i, w in enumerate(windows):
        got = {}
        for name, spec, gate in (("plain", False, 0.0), ("gated", True, a.gate), ("ungated", True, 0.0)):
            os.environ["KINDI_SPEC_GATE"], os.environ["KINDI_SPEC_GATE_N"] = str(gate), str(a.gate_n)
            _, _, _ = _run(eng, runner, w, 1, spec, log)          # the prefill sample, untimed
            t1, _, _ = _run(eng, runner, w, 1, spec, log)
            tn, seq, st = _run(eng, runner, w, a.tokens, spec, log)
            got[name] = (tn - t1, seq, st)
        dec = dict((k, max(1e-9, v[0])) for k, v in got.items())
        same = got["plain"][1] == got["gated"][1] == got["ungated"][1]
        if not same:
            raise SystemExit("gate: the arms emitted different tokens on prompt %d - not a comparison" % i)
        row = {"prompt": i, "plain_s": round(dec["plain"], 3), "gated_s": round(dec["gated"], 3),
               "ungated_s": round(dec["ungated"], 3), "gated_x": round(dec["plain"] / dec["gated"], 4),
               "ungated_x": round(dec["plain"] / dec["ungated"], 4)}
        g = got["gated"][2]
        if g:
            row.update(drafted=g["drafted"], accepted=g["accepted"], gate_off_at=g.get("gate_off_at"))
        rows.append(row)
        print("  prompt %d: plain %.2fs  gated %.2fs (%.3fx)  ungated %.2fs (%.3fx)  drafts %s accepted %s%s"
              % (i, dec["plain"], dec["gated"], row["gated_x"], dec["ungated"], row["ungated_x"],
                 row.get("drafted"), row.get("accepted"),
                 ("  gate off after %d" % row["gate_off_at"]) if row.get("gate_off_at") else ""))
        for k, v in got.items():
            t = tot.setdefault(k, [0.0, 0])
            t[0] += dec[k]
            t[1] += a.tokens - 1

    out = {"corpus": os.path.basename(a.corpus), "prompts": len(windows), "tokens": a.tokens,
           "gate": a.gate, "gate_n": a.gate_n, "per_prompt": rows}
    for k in ("plain", "gated", "ungated"):
        t, n = tot[k]
        out[k] = {"seconds": round(t, 3), "tok_s": round(n / t, 2)}
        if k != "plain":
            out[k]["x"] = round(tot["plain"][0] / t, 4)
        print("  %-8s %7.2f tok/s%s" % (k, n / t, "" if k == "plain" else "  %.3fx" % out[k]["x"]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print("  wrote %s" % a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
