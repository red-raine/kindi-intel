# t_column, sliced_attention, check

> 21 nodes · cohesion 0.18

## Key Concepts

- **heads.py** (14 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **t_column()** (8 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **sliced_attention()** (7 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **check()** (6 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **ref_attention()** (6 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **t_slice()** (5 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **_problem()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **slice_cols()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **slice_rows()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **t_fused()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **t_hook()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **t_metric()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **softmax()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **Attention-head slicing: what is exact about it, and what the supplied profiler g** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **o_proj must be sliced on columns for the kept heads; rows would mix other heads'** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **The supplied profiler's hook cannot run: o_proj's gradient is 3-D and dim 3 does** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **|grad * activation| and ||grad|| rank heads differently, so the code is not comp** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **Packed QKV rows are 3 * h * d_head apart, not h * d_head.** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **Explicit per-head attention. Returns (total output, list of per-head contributio** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **A block with only heads `idx` kept: q/k/v rows, o_proj columns, and its own head** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`
- **selftest()** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`

## Relationships

- No strong cross-community connections detected

## Source Files

- `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\exodus\heads.py`

## Audit Trail

- EXTRACTED: 74 (100%)
- INFERRED: 0 (0%)
- AMBIGUOUS: 0 (0%)

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*