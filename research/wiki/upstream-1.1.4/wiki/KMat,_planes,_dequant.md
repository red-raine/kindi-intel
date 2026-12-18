# KMat, planes, dequant

> 15 nodes · cohesion 0.16

## Key Concepts

- **KMat** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **kquant.py** (5 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **.append()** (4 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **planes()** (3 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **dequant()** (2 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **.args()** (2 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **.__init__()** (2 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **.kernel()** (2 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **quant256()** (2 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **K-quant weights (Q4_K, Q6_K) on the Arc card: the plane repack of kindi/arc/kq.c** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **the planes of a [rows, K] tensor from its file bytes (uint8, rows * K / 256 bloc** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **fp32 [rows, K] from the file bytes** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **the activation quantization of k_quant256 in numpy: (int8 [.., K], fp32 scales [** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **one K-quant matrix [rows, K] in card memory** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`
- **y[c * ystride + r] (+)= W[r] . x[c] for c < nc (xq, xs: the quantized activation** (1 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`

## Relationships

- No strong cross-community connections detected

## Source Files

- `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\arc\kquant.py`

## Audit Trail

- EXTRACTED: 35 (100%)
- INFERRED: 0 (0%)
- AMBIGUOUS: 0 (0%)

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*