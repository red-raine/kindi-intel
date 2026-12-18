# main, rows8_gemv, compare

> 18 nodes · cohesion 0.18

## Key Concepts

- **libcompare.py** (11 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **main()** (6 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **rows8_gemv()** (6 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **compare()** (4 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **correctness()** (4 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **fixture()** (4 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **sweep()** (4 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **lib()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **pack_pair()** (3 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **_f()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **_u()** (2 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **One matrix, one activation vector, two decoders, one process - pinned and paired** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **both kernels against an exact integer reference, and against each other** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **interleaved paired walk: every arm every round, ratio and interval against the p** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **Does the shipped kernel stop scaling before the machine does?      The pair ta** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **build (or reuse) libkcpu and return it with the harness entry's signature declar** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **(R, C) int8 in {-1, 0, 1} -> the engine's pair codes [R/8][C/128][64] u32 and sc** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`
- **the two arms' inputs, built once: a repack inside a timing loop is not the kerne** (1 connections) — `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`

## Relationships

- No strong cross-community connections detected

## Source Files

- `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\tools\bitnet_gemm\libcompare.py`

## Audit Trail

- EXTRACTED: 56 (100%)
- INFERRED: 0 (0%)
- AMBIGUOUS: 0 (0%)

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*