"""One command that runs the CPU checks this fork adds, and refuses to pass quietly.

    python -m tools.selftest              # the gate: nonzero exit if anything regressed
    python -m tools.selftest --verbose    # list every check
    python -m tools.selftest --step2-only # internal: the kc_step2 check in one process (for KINDI_CPU_KERNEL variants)

Checks:
  * kindi.convert.selftest()        - the trit/byte pack round trip;
  * step2 bit-exactness             - kc_step2 produces the same greedy tokens, logits and state as two kc_step calls,
                                      and kc_state_load rolls the state back to after the first token, under the default
                                      kernel, the AVX (rows8_b2_ref) kernel and the scalar kernel;
  * kindi spec-check                - the serving loop's Runner.spec_begin/spec_next/spec_stop and the
                                      KINDI_CPU_SPEC path in server.Kindi.generate, on the synthetic fixture;
  * CLI                             - `kindi --version` and `kindi info` run end to end on a CPU-only host.

This fork's upstream 1.1.4 has no pytest and no tools/selftest.py; this runner covers the CPU two-token pass and its
serving-loop wiring. It does not test model quality or the GPU engines.
"""
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class Result(object):
    def __init__(self, name, status, detail=""):
        self.name, self.status, self.detail = name, status, detail


def _run(cmd, env=None, timeout=300):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or ""), time.perf_counter() - t0


def check_engine_selftests():
    results = []
    try:
        import kindi.convert as convert
        convert.selftest()
        results.append(Result("kindi.convert.selftest", "ok"))
    except Exception as e:                                  # noqa: BLE001
        results.append(Result("kindi.convert.selftest", "FAIL", "%s: %s" % (type(e).__name__, e)))
    for mod in ("kindi.cpu", "kindi.synthpack", "kindi.speccheck", "kindi.cache", "kindi.server"):
        try:
            __import__(mod)
            results.append(Result("import %s" % mod, "ok"))
        except Exception as e:                              # noqa: BLE001
            results.append(Result("import %s" % mod, "FAIL", "%s: %s" % (type(e).__name__, e)))
    return results


def _step2_once(log=None):
    """Build the fixture and compare kc_step2 against two kc_step calls in this process."""
    import numpy as np
    from kindi import synthpack
    from kindi.cpu import Engine

    td = tempfile.mkdtemp(prefix="kindi-step2-")
    try:
        pack = synthpack.build(os.path.join(td, "pack"), log=lambda *a: None)
        eng = Engine(pack, ctx=128, log=lambda *a: None)
        R = int(eng.m.head.R)

        def logits(m):
            return np.ctypeslib.as_array(m.logits, shape=(R,)).copy()

        def state(nkv):
            return ([a.copy() for a in eng.M] + [a.copy() for a in eng.conv],
                    [k[:nkv].copy() for k in eng.Kc], [v[:nkv].copy() for v in eng.Vc])

        def same(a, b):
            return (len(a[0]) == len(b[0]) and len(a[1]) == len(b[1]) and len(a[2]) == len(b[2])
                    and all(np.array_equal(x, y) for x, y in zip(a[0] + a[1] + a[2], b[0] + b[1] + b[2])))

        prefix, tok0, tok1 = [7, 9, 4], 11, 5
        pos = len(prefix)

        def prime():
            eng.reset()
            for i, t in enumerate(prefix):
                eng.feed(t, i)

        prime()
        o0 = eng.step(tok0, pos)
        l0 = logits(eng.m)
        o1 = eng.step(tok1, pos + 1)
        l1 = logits(eng.m)
        st = state(pos + 2)

        prime()
        r = eng.step2(tok0, tok1, pos)
        if r != (o0, o1):
            raise AssertionError("kc_step2 returned %r, two kc_step calls returned %r" % (r, (o0, o1)))
        if not np.array_equal(logits(eng.m), l0):
            raise AssertionError("the first token's logits differ between kc_step2 and kc_step")
        if not np.array_equal(logits(eng.m2), l1):
            raise AssertionError("the second token's logits differ between kc_step2 and kc_step")
        if not same(state(pos + 2), st):
            raise AssertionError("the state after kc_step2 differs from the state after two kc_step calls")

        prime()
        eng.step(tok0, pos)
        st0 = state(pos + 1)
        prime()
        eng.step2(tok0, tok1, pos)
        eng.rollback()
        if not same(state(pos + 1), st0):
            raise AssertionError("kc_state_load did not restore the state after the first token")
        log("kc_step2 == two kc_step calls (tokens, logits, state); rollback restores the first-token state; "
            "kernel %s" % eng.kernel)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def check_step2():
    results = []
    try:
        _step2_once(lambda m: None)
        results.append(Result("cpu:step2 default kernel", "ok"))
    except Exception as e:                                  # noqa: BLE001
        results.append(Result("cpu:step2 default kernel", "FAIL", "%s: %s" % (type(e).__name__, e)))
    if platform.machine().lower() not in ("x86_64", "amd64", "x86"):
        return results
    for kern in ("avx", "scalar"):
        env = dict(os.environ, KINDI_DEVICE="cpu", KINDI_CPU_KERNEL=kern)
        rc, out, dt = _run([sys.executable, "-m", "tools.selftest", "--step2-only"], env=env)
        ok = rc == 0
        results.append(Result("cpu:step2 %s kernel" % kern, "ok" if ok else "FAIL",
                              "%.1fs" % dt if ok else out.strip()[-400:]))
    return results


def check_spec_check():
    env = dict(os.environ, KINDI_DEVICE="cpu")
    rc, out, dt = _run([sys.executable, "-m", "kindi", "spec-check", "--tokens", "8"], env=env)
    ok = rc == 0 and "the serving loop's pass is transparent" in out
    detail = "%.1fs" % dt if ok else (out.strip()[-800:] or "rc %d" % rc)
    return [Result("kindi spec-check", "ok" if ok else "FAIL", detail)]


def check_cli():
    results = []
    env = dict(os.environ, KINDI_DEVICE="cpu")
    rc, out, _ = _run([sys.executable, "-m", "kindi", "--version"], env=env)
    results.append(Result("cli:--version", "ok" if rc == 0 and "kindi " in out else "FAIL", out.strip()[:200]))
    rc, out, _ = _run([sys.executable, "-m", "kindi", "info"], env=env)
    results.append(Result("cli:info", "ok" if rc == 0 else "FAIL", out.strip()[-400:] if rc else ""))
    return results


def main(argv):
    verbose = "--verbose" in argv or "-v" in argv
    if "--step2-only" in argv:
        try:
            _step2_once(print)
        except Exception as e:                              # noqa: BLE001
            print("FAIL %s: %s" % (type(e).__name__, e))
            return 1
        return 0
    t0 = time.perf_counter()
    results = []
    for part in (check_engine_selftests, check_step2, check_spec_check, check_cli):
        try:
            results += part()
        except Exception as e:                              # noqa: BLE001
            results.append(Result(part.__name__, "FAIL", "%s: %s" % (type(e).__name__, e)))
    fails = [r for r in results if r.status == "FAIL"]
    oks = [r for r in results if r.status == "ok"]
    for r in fails:
        print("FAIL %s\n     %s" % (r.name, r.detail.replace("\n", "\n     ")))
    if verbose:
        for r in oks:
            print("ok   %-34s %s" % (r.name, r.detail))
    print("\n%d ok, %d failed in %.1fs" % (len(oks), len(fails), time.perf_counter() - t0))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
