"""Ground truth for the kernel: the same unpack, tiling and dot, written in numpy.

`gemm_int` is the exact statement of what the kernel computes - activations and ternary weights multiplied and summed
in integers, where tiling cannot change the answer, so a tiled result that differs from the dense one is a bug and not
rounding. `gemm_packed` adds the scales and the float conversion that the epilogue does.

`tile_unpack` is a line-for-line transcription of the unpack inside the Triton kernel. The kernel cannot be built on a
machine without an XPU or CUDA device, so this transcription is how its arithmetic gets tested: same shifts, same
mask, same reshape order.
"""
import numpy as np

from .packing import MASK, decode


def tile_unpack(packed_tile):
    """(BLOCK_N, BLOCK_K // 4) uint8 -> (BLOCK_N, BLOCK_K) int32 in {-1, 0, 1}: the kernel's unpack."""
    p = np.asarray(packed_tile).astype(np.int32)
    shifts = np.array([0, 2, 4, 6])[None, None, :]
    codes = (p[:, :, None] >> shifts) & MASK          # (N, K/4, 4), field order low to high
    values = (codes & 1) - ((codes >> 1) & 1)         # 0 -> 0, 1 -> +1, 2 -> -1, 3 -> 0
    return values.reshape(p.shape[0], p.shape[1] * 4)


def tile_unpack_words(word_tile):
    """(BLOCK_N, BLOCK_K // 16) uint32 -> (BLOCK_N, BLOCK_K) int32: the unpack the kernel actually runs."""
    p = np.asarray(word_tile).astype(np.uint32)
    shifts = np.arange(16, dtype=np.uint32)[None, None, :] * 2
    codes = (p[:, :, None] >> shifts) & MASK
    values = (codes & 1).astype(np.int32) - ((codes >> 1) & 1).astype(np.int32)
    return values.reshape(p.shape[0], p.shape[1] * 16)


def gemm_int(a, w):
    """(M, K) int activations times (N, K) ternary weights -> (M, N) int32."""
    return np.asarray(a).astype(np.int32) @ np.asarray(w).astype(np.int32).T


def gemm_tiled(a, packed, block_m=32, block_n=64, block_k=64, out=None):
    """The kernel's loop nest, on the host: dense int32 answer, tile by tile, loading weight words."""
    from .packing import as_words, from_words
    a = np.asarray(a).astype(np.int32)
    words = as_words(packed)
    M, K = a.shape
    N = words.shape[0]
    if K % 16 or block_k % 16 or K % block_k:
        raise ValueError("K must be a multiple of 16 and of block_k")
    c = np.zeros((M, N), np.int32) if out is None else out
    for m0 in range(0, M, block_m):
        rows = min(block_m, M - m0)
        for n0 in range(0, N, block_n):
            cols = min(block_n, N - n0)
            acc = np.zeros((rows, cols), np.int32)
            for k0 in range(0, K, block_k):
                w_tile = tile_unpack_words(words[n0:n0 + cols, k0 // 16:(k0 + block_k) // 16])
                acc += a[m0:m0 + rows, k0:k0 + block_k] @ w_tile.T
            c[m0:m0 + rows, n0:n0 + cols] = acc
    return c


def gemm_packed(a, packed, scale_a=None, scale_w=None):
    """The full statement, including the epilogue: C = (A @ W^T) * scale_a[:, None] * scale_w[None, :]."""
    w = decode(packed)
    out = np.asarray(a).astype(np.float32) @ w.astype(np.float32).T
    return apply_scales(out, scale_a, scale_w)


def gemm_dense(a, w, scale_a=None, scale_w=None):
    """The same with an unpacked ternary matrix, for the round-trip test."""
    out = np.asarray(a).astype(np.float32) @ np.asarray(w).astype(np.float32).T
    return apply_scales(out, scale_a, scale_w)


def to_fp16(x):
    """Round to IEEE binary16 and back to float32 - `x.to(tl.float16).float()` on the host."""
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def simulate_fp16_epilogue(a, packed, scale_a=None, scale_w=None, block_k=64, accum="fp32", out="fp16"):
    """Host simulation of the kernel's arithmetic, without a GPU.

    The kernel casts `a` to fp16, multiplies exact ternary weights with the accumulator in `accum` (fp32 in the
    current kernel: `acc = tl.zeros(..., float32)` and `tl.dot(..., acc)`), applies the scales in fp32, and stores
    `acc.to(tl.float16)`. Each arm here is one of those choices, so the epilogue's error can be read against the
    fp32 reference before any device run.
    """
    from .packing import decode
    w = decode(packed).astype(np.float32)
    A = to_fp16(a)                                    # a.to(tl.float16)
    C = np.zeros((A.shape[0], w.shape[0]), np.float32)
    for k0 in range(0, A.shape[1], block_k):
        part = A[:, k0:k0 + block_k] @ w[:, k0:k0 + block_k].T
        if accum == "fp16":
            part = to_fp16(part)
        C = C + part
        if accum == "fp16":
            C = to_fp16(C)
    C = apply_scales(C, scale_a, scale_w)
    if out == "fp16":
        C = to_fp16(C)
    return C.astype(np.float32)


def _error(ref, got):
    d = np.abs(got - ref)
    rms = float(np.sqrt(np.mean(np.square(ref))))
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()),
                max_abs_over_rms=float(d.max() / max(rms, 1e-12)),
                rel_l2=float(np.linalg.norm(d) / max(np.linalg.norm(ref), 1e-12)),
                argmax_mismatch=int((np.argmax(got, axis=1) != np.argmax(ref, axis=1)).sum()))


def epilogue_report(k=1024, m=64, n=256, seed=7, scales=True):
    """Error of each simulated fp16 choice against the fp32 reference at K (default 1024).

    Activations are standard normal, weights are random ternary, and when `scales` is set the epilogue also applies
    per-row and per-column scales in [0.5, 1.5] in fp32 before the output cast - the order the kernel uses.
    """
    from .packing import encode
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, k)).astype(np.float32)
    w = rng.integers(-1, 2, size=(n, k)).astype(np.int8)
    packed = encode(w)
    sa = (rng.random(m).astype(np.float32) + 0.5) if scales else None
    sw = (rng.random(n).astype(np.float32) + 0.5) if scales else None
    ref = gemm_packed(a, packed, sa, sw)
    arms = {
        "a fp16, acc fp32, out fp32": simulate_fp16_epilogue(a, packed, sa, sw, accum="fp32", out="fp32"),
        "a fp16, acc fp32, out fp16 (kernel)": simulate_fp16_epilogue(a, packed, sa, sw, accum="fp32", out="fp16"),
        "a fp16, acc fp16, out fp16": simulate_fp16_epilogue(a, packed, sa, sw, accum="fp16", out="fp16"),
        "a fp32, acc fp32, out fp16 (epilogue only)": to_fp16(ref),
    }
    return dict(k=k, m=m, n=n, seed=seed, scales=bool(scales),
                arms={name: _error(ref, got) for name, got in arms.items()})


def apply_scales(out, scale_a=None, scale_w=None):
    out = np.asarray(out, np.float32)
    if scale_a is not None:
        sa = np.asarray(scale_a, np.float32).reshape(-1)
        if sa.size == 1:
            out = out * sa[0]
        else:
            out = out * sa[:, None]
    if scale_w is not None:
        sw = np.asarray(scale_w, np.float32).reshape(-1)
        if sw.size == 1:
            out = out * sw[0]
        else:
            out = out * sw[None, :]
    return out
