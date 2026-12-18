# gemm, _words, environment

> 13 nodes · cohesion 0.18

## Key Concepts

- **kernel.py** (7 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **gemm()** (4 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **environment()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **_words()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **compile_report()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **gemm_numpy()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **Triton ternary GEMM: packed 2-bit weights, unpacked in registers, multiplied on** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **uint8 (N, K // 4) or int32 (N, K // 16) -> the int32 view the kernel reads.** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **C = (A @ W^T) * scale_a[:, None] * scale_w[None, :] on the device `a` lives on.** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **The same call on the host, so a caller can pick a path without branching on the** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **Compile the kernel for `target` and report what came out - no device, no executi** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **What this machine has, in the words the error message uses.** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`
- **_ternary_gemm_kernel()** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`

## Relationships

- No strong cross-community connections detected

## Source Files

- `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\kernel.py`

## Audit Trail

- EXTRACTED: 28 (100%)
- INFERRED: 0 (0%)
- AMBIGUOUS: 0 (0%)

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*