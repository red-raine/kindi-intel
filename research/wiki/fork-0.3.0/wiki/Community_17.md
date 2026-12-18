# Community 17

> 37 nodes · cohesion 0.06

## Key Concepts

- **packing.py** (13 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **reference.py** (9 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\reference.py`
- **_torch()** (4 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **torch_as_words()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **torch_decode()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **torch_encode()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **apply_scales()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\reference.py`
- **gemm_dense()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\reference.py`
- **gemm_packed()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\reference.py`
- **gemm_tiled()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\reference.py`
- **tile_unpack_words()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\reference.py`
- **as_words()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **decode()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **decode_lut()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **encode()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **encode_bits()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **from_words()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **gemm_int()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\reference.py`
- **tile_unpack()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\reference.py`
- **_build_table()** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **2-bit ternary packing: four weights per byte, in K order.      code 0 -> 0** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **decode() through a 256-entry table: one gather, no per-field arithmetic.** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **The same packing as two bit planes, (bit0, bit1) per field - what a kernel loads** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **torch mirror of encode(): int8 tensor in {-1, 0, 1} -> uint8 (N, K // 4).** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- **torch mirror of decode(): uint8 (N, K // 4) -> int8 (N, K).** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- *... and 12 more nodes in this community*

## Relationships

- No strong cross-community connections detected

## Source Files

- `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\packing.py`
- `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\reference.py`

## Audit Trail

- EXTRACTED: 84 (100%)
- INFERRED: 0 (0%)
- AMBIGUOUS: 0 (0%)

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*