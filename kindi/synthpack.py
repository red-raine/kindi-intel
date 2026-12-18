"""A tiny random pack in this engine's own file format, so the CPU kernels can be tested without a real model.

It writes the same file set as `kindi convert` for a Ternary-Bonsai-shaped pack (bcodes.bin, dpm.bin, f32.bin,
signs_*.f32, skip), with three small layers and random ternary weights:
bcodes.bin is the PTQ1_0 4-trits-per-byte code laid out slot-major ([C/4][rows]), dpm.bin the fp16 scales
layout-entry per (row block of 8, 128-column group) laid out [group][rows], f32.bin the float tensors.
The weights are noise: the logits mean nothing, the fixture is for equivalence and serving-loop tests.

  python -m kindi.synthpack /tmp/tinypack            # 3 layers, width 256, ffn 512, vocab 256
  python -m kindi.synthpack /tmp/tinypack --layers 5 --width 512
"""
import json
import os

import numpy as np

from . import __version__

DIMS = {"layers": 3, "width": 256, "ffn": 512, "heads": 4, "kv_heads": 2, "head_dim": 64, "groups": 2,
        "state_size": 64, "gdn_inner": 128, "rope_dim": 32, "rope_base": 1e4, "full_attention_interval": 2}
HADAMARD_BLOCK = 128
VOCAB = 256


def _dims(**kw):
    d = dict(DIMS)
    for k in DIMS:
        if kw.get(k) is not None:
            d[k] = kw[k]
    for k, n in (("width", d["width"]), ("ffn", d["ffn"]), ("gdn_inner", d["gdn_inner"]),
                 ("heads*head_dim", d["heads"] * d["head_dim"]),
                 ("kv_heads*head_dim", d["kv_heads"] * d["head_dim"])):
        if n % 128:
            raise SystemExit("kindi synthpack: %s (%d) must be a multiple of 128 (the pair-code group)" % (k, n))
    return d


def _codes_bytes(w):
    """trits (rows, cols) in {-1, 0, +1} -> bytes [cols/4][rows]: byte c = t0 + 3 t1 + 9 t2 + 27 t3, t = w + 1."""
    rows, cols = w.shape
    t = (w + 1).astype(np.uint8).reshape(rows, cols // 128, 32, 4)
    b = t[..., 0] + 3 * t[..., 1] + 9 * t[..., 2] + 27 * t[..., 3]      # [rows][G*32] = [rows][cols/4]
    return np.ascontiguousarray(b.reshape(rows, cols // 4).T).tobytes()


def build(out_dir, seed=7, log=print, **kw):
    """Write the synthetic pack into out_dir and return out_dir."""
    d = _dims(**kw)
    D, NL, NFF = d["width"], d["layers"], d["ffn"]
    NH, NHKV, HD = d["heads"], d["kv_heads"], d["head_dim"]
    NK, HK = d["groups"], d["state_size"]
    NV = d["gdn_inner"] // HK
    CC = 2 * NK * HK + NV * HK
    interval = d["full_attention_interval"]
    vocab = int(kw.get("vocab") or VOCAB)
    if vocab % 8:
        raise SystemExit("kindi synthpack: vocab (%d) must be a multiple of 8" % vocab)
    rng = np.random.RandomState(seed)
    tern, flt = {}, {}

    def t(rows, cols):
        return rng.randint(-1, 2, size=(rows, cols)).astype(np.int8)

    def v(n, scale=0.35):
        return (rng.randn(n) * scale + 1.0).astype(np.float32)

    tern["token_embd.weight"] = t(vocab, D)
    tern["output.weight"] = t(vocab, D)
    flt["output_norm.weight"] = v(D)
    for il in range(NL):
        p = "blk.%d." % il
        flt[p + "attn_norm.weight"] = v(D)
        flt[p + "post_attention_norm.weight"] = v(D)
        tern[p + "ffn_gate.weight"] = t(NFF, D)
        tern[p + "ffn_up.weight"] = t(NFF, D)
        tern[p + "ffn_down.weight"] = t(D, NFF)
        if (il + 1) % interval == 0:
            tern[p + "attn_q.weight"] = t(NH * 2 * HD, D)        # query and per-head gate
            tern[p + "attn_k.weight"] = t(NHKV * HD, D)
            tern[p + "attn_v.weight"] = t(NHKV * HD, D)
            tern[p + "attn_output.weight"] = t(D, NH * HD)
            flt[p + "attn_q_norm.weight"] = v(HD)
            flt[p + "attn_k_norm.weight"] = v(HD)
        else:
            tern[p + "attn_qkv.weight"] = t(CC, D)
            tern[p + "attn_gate.weight"] = t(NV * HK, D)
            tern[p + "ssm_out.weight"] = t(D, NV * HK)
            flt[p + "ssm_beta.weight"] = (rng.randn(NV * D) * 0.05).astype(np.float32)
            flt[p + "ssm_alpha.weight"] = (rng.randn(NV * D) * 0.05).astype(np.float32)
            flt[p + "ssm_dt.bias"] = (rng.randn(NV) * 0.1).astype(np.float32)
            flt[p + "ssm_a"] = (-np.abs(rng.randn(NV)) - 0.5).astype(np.float32)
            flt[p + "ssm_conv1d.weight"] = (rng.randn(4 * CC) * 0.2).astype(np.float32)
            flt[p + "ssm_norm.weight"] = v(HK)

    os.makedirs(out_dir, exist_ok=True)
    index = {"tensors": {}, "base": 0, "hadamard": {"tied_output": False, "sign_widths": []}}
    bindex = {"tensors": {}}
    bc_off = dpm_off = f32_off = 0
    with open(os.path.join(out_dir, "bcodes.bin"), "wb") as fb, \
            open(os.path.join(out_dir, "dpm.bin"), "wb") as fd, \
            open(os.path.join(out_dir, "f32.bin"), "wb") as ff:
        for name, w in tern.items():
            rows, cols = w.shape
            G = cols // 128
            scales = (0.05 + 0.35 * rng.rand(rows // 8, G, 8)).astype(np.float16)
            code = _codes_bytes(w)
            dp = scales.transpose(1, 0, 2).reshape(G, rows).astype("<f2").tobytes()   # [group][rows]
            fb.write(code)
            fd.write(dp)
            rec = {"dims": [cols, rows], "type": 143, "folded": True, "rows": rows, "ne0": cols,
                   "bc_off": bc_off, "dpm_off": dpm_off}
            index["tensors"][name] = rec
            bindex["tensors"][name] = {"bc_off": bc_off, "dpm_off": dpm_off, "rows": rows, "ne0": cols}
            bc_off += rows * (cols // 4)
            dpm_off += rows * G * 2
        for name, a in flt.items():
            a = np.ascontiguousarray(a, dtype="<f4")
            ff.write(a.tobytes())
            rows, cols = (1, a.size) if a.ndim == 1 else a.shape
            index["tensors"][name] = {"dims": list(a.shape), "type": 0, "folded": False, "rows": rows,
                                      "ne0": cols, "f32_off": f32_off, "nfloats": a.size}
            f32_off += 4 * a.size
    widths = sorted({D, NV * HK, NH * HD, NFF})
    for width in widths:
        s = np.where(rng.rand(width) > 0.5, 1.0, -1.0).astype(np.float32)
        s.tofile(os.path.join(out_dir, "signs_%d.f32" % width))
    from .tokenizer import _B2U
    with open(os.path.join(out_dir, "vocab.json"), "w") as f:
        json.dump([_B2U[b] for b in range(256)] + ["t%d" % i for i in range(256, vocab)], f)
    with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f)
    with open(os.path.join(out_dir, "bcodes_index.json"), "w") as f:
        json.dump(bindex, f)
    man = {"kindi_version": __version__, "pack_format": 1, "model": "kindi-tiny-fixture", "source_file": "synth",
           "source_sha256": None, "tensors": len(tern) + len(flt), "vocab": vocab, "context_length": 256,
           "head": "output.weight", "hadamard_block": HADAMARD_BLOCK, "synthetic": True,
           "dimensions": {k: d[k] for k in DIMS}}
    with open(os.path.join(out_dir, "kindi_pack.json"), "w") as f:
        json.dump(man, f, indent=2)
    (log or (lambda *a: None))("kindi synthpack: %d ternary + %d f32 tensors -> %s (layers %d, width %d, vocab %d)"
                               % (len(tern), len(flt), out_dir, NL, D, vocab))
    return out_dir


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(prog="kindi.synthpack", description="write a tiny random pack for kernel tests")
    p.add_argument("out")
    p.add_argument("--layers", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--ffn", type=int)
    p.add_argument("--vocab", type=int)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    kw = {k: getattr(a, k) for k in ("layers", "width", "ffn", "vocab") if getattr(a, k)}
    build(a.out, seed=a.seed, log=print, **kw)
