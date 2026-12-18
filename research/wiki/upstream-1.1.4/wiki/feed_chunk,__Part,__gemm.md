# feed_chunk, _Part, _gemm

> 21 nodes · cohesion 0.15

## Key Concepts

- **chunk1.py** (11 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **feed_chunk()** (8 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **_Part** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **_gemm()** (5 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **Chunk1Kernels** (4 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **_fold()** (4 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **feed_batch()** (3 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **_gemm1()** (3 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **_gemm_mma()** (3 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **reserve()** (3 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **_T()** (3 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **.__enter__()** (2 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **.__exit__()** (2 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **.__init__()** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **.__init__()** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **Prompt reading in chunks on the single-card engine (engine.py: the 2B, 4B and 9B** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **same_x: X is unchanged since the previous _gemm call (KINDI_CHUNK_XQ_REUSE=1, op** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **the int8 tensor-core GEMM (chunk1mma.cu): X quantized per (token, 128 columns),** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **a fold kernel (Hadamard blocks of HB; above 512: 512-point chunks, then k_fwht_h** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **Feed prompt tokens: whole chunks (at least KINDI_CHUNK_MIN tokens) through feed_** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`
- **the chunk buffers, before the engine fits its context into the free memory** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`

## Relationships

- No strong cross-community connections detected

## Source Files

- `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\chunk1.py`

## Audit Trail

- EXTRACTED: 66 (100%)
- INFERRED: 0 (0%)
- AMBIGUOUS: 0 (0%)

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*