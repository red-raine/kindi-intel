# selftest, level_table, block_of

> 24 nodes · cohesion 0.13

## Key Concepts

- **packio.py** (13 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **selftest()** (8 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **level_table()** (6 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **block_of()** (4 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **load_scales()** (4 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **tensor_scales()** (4 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **_assign()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **decode()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **encode()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **log_grid()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **tensor_write_order()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **worst_error()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **check()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **How a pack stores a block's scale, and how it comes back.  A ternary tensor is** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **fp16 block scales -> (table fp16, index uint8 with the shape of `scales`, exact)** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **(table, index) -> the fp16 scales the blocks stand for.** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **The block offset of a tensor's scales: `dblk` in a v2 record, `dpm_off` at 2 byt** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **Pack write order with each MoE expert's gate/up/down matrices back to back.** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **One tensor's block scales out of the array `load_scales` returned, phase-major (** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **The pack's block scales as float16, one element per block, whichever way they ar** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **k levels evenly spaced in log2 over [min, max] of the positive values: the minim** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **The largest relative error these levels can give any value in [lo, hi]: half the** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **Index of the nearest table entry for each positive value, compared in log2 (ties** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`
- **(n,) block scales -> (table fp16 (K,), index uint8 (n,), exact).      `exact`** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`

## Relationships

- No strong cross-community connections detected

## Source Files

- `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\packio.py`

## Audit Trail

- EXTRACTED: 70 (100%)
- INFERRED: 0 (0%)
- AMBIGUOUS: 0 (0%)

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*