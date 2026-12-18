# _module, _stream, prepare

> 29 nodes · cohesion 0.13

## Key Concepts

- **dense_tc.py** (17 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **_module()** (9 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **prepare()** (8 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **_stream()** (8 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **enabled()** (6 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **tcv()** (6 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **_cc()** (5 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **check_pass()** (5 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **gemm()** (5 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **mm()** (5 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **add_rms_q8()** (4 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **quant()** (4 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **simt()** (4 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **swiglu_q8()** (4 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **reserve_q6()** (3 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **usable()** (2 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **freeze_q6()** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **Prompt products of the dense engine on int8 tensor cores: the activations go to** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **x (T, cols) fp32 -> (T, rows) fp32 through int8 tensor cores** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **fp32 rows (T, cols) -> int8 runs of 32 and their scales, into fixed buffers (row** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **y[t * ldy + r] = W[r] . x[t] for the T quantized rows (a graph-safe launch: no a** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **x += add (when add is given), then x -> RMS norm * w -> int8 runs: one launch (t** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **gu rows (gate | up) -> SiLU(gate) * up -> int8 runs** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **y[t * ldy + r] = W[r] . x[t] for n <= 8 quantized rows (the check pass of specul** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- **sm_61-75: the prompt GEMMs on dp4a tiles, opt-in (KINDI_DENSE_SIMT=1). Off by de** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`
- *... and 4 more nodes in this community*

## Relationships

- No strong cross-community connections detected

## Source Files

- `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\dense_tc.py`

## Audit Trail

- EXTRACTED: 108 (100%)
- INFERRED: 0 (0%)
- AMBIGUOUS: 0 (0%)

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*