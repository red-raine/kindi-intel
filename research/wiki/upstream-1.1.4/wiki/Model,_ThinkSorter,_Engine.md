# Model, ThinkSorter, Engine

> 162 nodes · cohesion 0.02

## Key Concepts

- **Model** (47 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\fn_cpu.py`
- **Model** (41 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\a3b_cpu.py`
- **ThinkSorter** (40 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\lightning_gen.py`
- **Engine** (28 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **CPUDecode** (23 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **DraftSampler** (15 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **fn_cpu.py** (12 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\fn_cpu.py`
- **qwen4exp_gen.py** (11 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **qwen4exp_cli.py** (10 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_cli.py`
- **.__init__()** (9 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\fn_cpu.py`
- **.prefill_mtp()** (9 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\fn_cpu.py`
- **Tensor** (9 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\fn_cpu.py`
- **.reset()** (9 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **lib()** (8 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\fn_cpu.py`
- **._read_once()** (8 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **.step()** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **Qwen3.8-Flash-Next (the qwen4exp card engine, kindi.qwen4exp_gpu) in Kindi's ser** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **The interface the Lightning backend drives (reset, prefill, step, snapshot, rest** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **the state at the last assistant header: the small states copied, the K/V (and in** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **the snapshot's state; False (nothing changed) when the live state no longer hold** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **Reuse the retained prompt state after the backend matches the complete token seq** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **read ids at positions start ..; returns the greedy next token** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **reply of ids with MTP drafts (kindi.qwen4exp_mtp.GraphDrafter.stream; greedy, or** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **write tok at the next position (the decoder, loaded from the kept state at the f** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- **a drafted reply is running: step() hands out the drafter's tokens (sampled alrea** (7 connections) — `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`
- *... and 137 more nodes in this community*

## Relationships

- No strong cross-community connections detected

## Source Files

- `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\a3b_cpu.py`
- `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\fn_cpu.py`
- `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\lightning_gen.py`
- `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_cli.py`
- `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_gen.py`

## Audit Trail

- EXTRACTED: 480 (61%)
- INFERRED: 312 (39%)
- AMBIGUOUS: 0 (0%)

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*