"""Does the engine's ternary form fit a Q4_0 MoE at all? The precondition P2 never measured.

`kindi/moeconv.py` turns a `qwen3moe` GGUF into a pack the CPU engine serves, and the P2 screen plan rests on one
sentence: both arms are re-quantised the same way, so the difference between them is the edit under test. That
sentence has a precondition nothing had measured - that the shared quantiser leaves a model **worth screening**. A
quantiser that destroys the model destroys both arms equally and leaves the screen with no separation to find.

This probe walks the **reference** forward (`tools.expert_merge.moe.Qwen3Moe`, the one that produced the 3.4854
baseline) over the same tokens twice: once on the weights the GGUF holds, once on those weights passed through the
engine's own quantiser (`kindi.quant.quantise`, group 128, the scheme the pack was written at). It reads no kindi
pack, so:

  * reference-source vs reference-ternary is the **quantiser's** cost, at the precision the engine would run;
  * reference-ternary vs the pack's own NLL (`python -m tools.nll --pack ...`) is the **writer's** cost.

Without the first number the second cannot be read: a pack 10 nats behind its source is a broken writer or a broken
quantiser, and only one of those is fixable in `moeconv`.

    python -m tools.moe_requant.probe --gguf MODEL.gguf --corpus FILE --tokens 40
    python -m tools.moe_requant.probe --selftest
"""
import os
import sys

import numpy as np

from kindi import quant

SCHEMES = ("absmean", "lsq", "gsq")


class RequantPack(object):
    """a `Moepack` whose matrices are passed through the engine's quantiser on read, then cached

    Only 2-D matrices are quantised: the engine stores norms verbatim in f32 and the quantiser has no meaning for a
    1-D vector. `__getattr__` forwards everything else (`n_layer`, `n_expert`, `require_complete`, ...), so this is a
    drop-in for the model's `pack` attribute rather than a second reader.
    """

    def __init__(self, pack, scheme="absmean", group=128):
        self._p = pack
        self.scheme = scheme
        self.group = int(group)
        self._cache = {}

    def __getattr__(self, k):
        return getattr(self._p, k)

    def _q(self, key, w, dims):
        got = self._cache.get(key)
        if got is None:
            a = np.ascontiguousarray(w, dtype=np.float32)
            got = quant.quantise(a, self.group, self.scheme)[2] if a.ndim == 2 else a
            if got.shape != a.shape:                       # the quantiser pads rows to 8; the model wants its own
                got = got[:dims[0], :dims[1]] if a.ndim == 2 else got[:dims[0]]
            self._cache[key] = got
        return got

    def tensor(self, name):
        w = self._p.tensor(name)
        return self._q(("t", name), w, w.shape)

    def expert_weight(self, name, e):
        w = self._p.expert_weight(name, e)
        return self._q(("e", name, int(e)), w, w.shape)

    def forget(self):
        """drop the cache so a second arm reads the weights again (the model also caches attention per layer)"""
        self._cache = {}


def walk(model, ids, log=None):
    from tools.expert_merge.prune import nll_moe
    return nll_moe(model, ids, log=log)


def arms(gguf, ids, schemes=("absmean",), log=print):
    """NLL of the source weights and of each re-quantised arm on one token sequence

    One model, one tokenisation, one forward path: the arms differ only in the weights the reader returns, which is
    what makes the difference between them the quantiser. The `_attn` cache and the probe's own cache are cleared
    between arms, or the second arm would partly score the first arm's weights.
    """
    from tools.expert_merge.moe import Qwen3Moe
    m = Qwen3Moe(gguf, log=log)
    rows = []
    src = walk(m, ids, log=log)
    rows.append({"arm": "source", "nll": src["nll"], "tokens": src["tokens"], "per_token": src["per_token"]})
    log("  source            nll %.4f over %d tokens" % (src["nll"], src["tokens"]))
    base = src["per_token"]
    rp = RequantPack(m.pack, schemes[0] if schemes else "absmean")
    for scheme in schemes:
        rp.scheme = scheme
        rp.forget()
        m.pack = rp
        m._attn = {}
        r = walk(m, ids, log=log)
        d = np.asarray(r["per_token"]) - np.asarray(base)
        from tools.nll import bootstrap_ci
        lo, hi = bootstrap_ci(d, block=8, iters=2000, seed=7)
        rows.append({"arm": scheme, "nll": r["nll"], "tokens": r["tokens"], "delta": float(d.mean()),
                     "ci_lo": float(lo), "ci_hi": float(hi), "per_token": r["per_token"]})
        log("  %-17s nll %.4f over %d tokens, %+.4f vs source (95%% CI %+.4f..%+.4f)"
            % (scheme, r["nll"], r["tokens"], d.mean(), lo, hi))
    return rows


def _selftest():
    """the wrapper's two promises: 2-D goes through the quantiser, 1-D is untouched, and the values are the engine's"""
    class Fake(object):
        n_layer = 1
        n_expert = 1

        def tensor(self, name):
            if name.endswith("norm.weight"):
                return np.ones(4, np.float32)
            return (np.arange(8 * 128, dtype=np.float32).reshape(8, 128) / 1024.0) - 0.5

        def expert_weight(self, name, e):
            return (np.arange(8 * 128, dtype=np.float32).reshape(8, 128) / 1024.0) - 0.5 + e

    p = Fake()
    rp = RequantPack(p, "absmean")
    n = rp.tensor("blk.0.attn_norm.weight")
    w = rp.tensor("blk.0.attn_q.weight")
    ok = []
    ok.append(("1-D is passed through verbatim", np.array_equal(n, p.tensor("blk.0.attn_norm.weight"))))
    ok.append(("2-D is the engine's quantisation of the weights",
               np.array_equal(w, quant.quantise(p.tensor("blk.0.attn_q.weight"), quant.GROUP, "absmean")[2])))
    ok.append(("shape survives", w.shape == p.tensor("blk.0.attn_q.weight").shape))
    ok.append(("the cache returns the same array, not a re-quantisation",
               rp.tensor("blk.0.attn_q.weight") is w))
    ok.append(("attributes forward to the pack", rp.n_expert == 1))
    rp.forget()
    ok.append(("forget() forces a fresh read", rp.tensor("blk.0.attn_q.weight") is not w and
               np.array_equal(rp.tensor("blk.0.attn_q.weight"), w)))
    for name, good in ok:
        print(("ok   " if good else "FAIL ") + name)
    passed = sum(1 for _n, g in ok if g)
    print("\n%d/%d checks passed" % (passed, len(ok)))
    return 0 if passed == len(ok) else 1


def main(argv):
    if "--selftest" in argv:
        return _selftest()

    def arg(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    gguf, corpus = arg("--gguf"), arg("--corpus")
    if not gguf or not corpus:
        print(__doc__.strip())
        return 2
    from tools.nll import tokenise
    text = open(corpus, encoding="utf-8", errors="replace").read()
    ids = tokenise(_packdir_with_tokenizer(gguf), text)
    ids = ids[:int(arg("--tokens", 40)) + 1]
    schemes = [s for s in arg("--schemes", "absmean").split(",") if s]
    bad = [s for s in schemes if s not in SCHEMES]
    if bad:
        raise SystemExit("tools.moe_requant.probe: --schemes is a comma list of %s" % ", ".join(SCHEMES))
    print("%s, %d tokens, arms: source, %s" % (os.path.basename(gguf), len(ids) - 1, ", ".join(schemes)))
    rows = arms(gguf, ids, schemes=schemes, log=lambda *a: print(*a, flush=True))
    out = arg("--json")
    if out:
        import json
        small = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows]
        with open(out, "w") as f:
            json.dump({"gguf": gguf, "corpus": corpus, "tokens": len(ids) - 1, "arms": small}, f, indent=1)
        print("wrote %s" % out)
    return 0


def _packdir_with_tokenizer(gguf):
    """`tools.nll.tokenise` reads a pack's `vocab.json`/`merges.txt`; a GGUF carries the same two lists, so the
    probe writes them beside a temporary directory and tokenises exactly as the pack path would."""
    import json
    import tempfile

    from kindi.gguf import GGUF
    g = GGUF(gguf)
    d = tempfile.mkdtemp(prefix="moe-requant-tok-")
    with open(os.path.join(d, "vocab.json"), "w") as f:
        json.dump(g.kv.get("tokenizer.ggml.tokens") or [], f)
    with open(os.path.join(d, "merges.txt"), "w", encoding="utf-8") as f:
        for m in g.kv.get("tokenizer.ggml.merges", []):
            f.write(m + "\n")
    return d


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
