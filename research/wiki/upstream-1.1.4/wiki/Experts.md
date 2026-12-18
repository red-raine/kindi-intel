# Experts

> God node · 113 connections · `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qx_cpu.py`

## Connections by Relation

### contains
- [[qx_cpu.py]] `EXTRACTED`

### inherits
- [[object]] `EXTRACTED`

### method
- [[.__init__()]] `EXTRACTED`
- [[.forward()]] `EXTRACTED`
- [[.forward_parts()]] `EXTRACTED`
- [[.pool_profile()]] `EXTRACTED`
- [[.stats()]] `EXTRACTED`

### rationale_for
- [[the routed experts of every MoE layer of a qwen4exp GGUF (all shards), on the CP]] `EXTRACTED`

### uses
- [[GGUF]] `INFERRED`
- [[GraphDecoder]] `INFERRED`
- [[Model]] `INFERRED`
- [[RemoteExperts]] `INFERRED`
- [[_HipBlas]] `INFERRED`
- [[_CopyAttributes]] `INFERRED`
- [[Qwen3.8-Flash-Next (qwen4exp) on cards: the layer split over one or more CUDA ca]] `INFERRED`
- [[Q8_0 blocks (34 bytes: f16 scale, 32 int8) -> Q8R: per 8 consecutive blocks thei]] `INFERRED`
- [[queries per attention step for a cache of npos positions]] `INFERRED`
- [[a setting: the environment's value, else the prompt-read profile's, else default]] `INFERRED`
- [[the fast mode (lossy, ON by default since 11-22, Amir: defaults give speed unles]] `INFERRED`
- [[one line for the start-up log: which fast items are on]] `INFERRED`
- [[where the adaptive cache keeps its decode set between sessions: KINDI_QXG_HOTSET]] `INFERRED`
- [[{layer: [experts]} from a saved decode set, or None]] `INFERRED`
- [[the card kernels (kindi/qx_gpu.cu through kindi/qx_gpu.py: NVRTC + the driver AP]] `INFERRED`
- [[the tile list of the tiled expert GEMM (k_xtile_*): int32 [n, 4] rows (expert, f]] `INFERRED`
- [[the prompt's experts u0 .. u1 - 1 on int8 tensor cores (mats_d, pstart_d: of exp]] `INFERRED`
- [[_xmm on float activations (KINDI_QXG_FACT, Q4_K): the tiled k_xf_q4k over the sa]] `INFERRED`
- [[numpy arrays to card dv in one copy: packed (16-byte aligned) into one page-lock]] `INFERRED`
- [[q, k [T, nk, dk]; v, out [T, nv, dv]; g (log decay), beta [T, nv]; S [nv, dk, dv]] `INFERRED`

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*