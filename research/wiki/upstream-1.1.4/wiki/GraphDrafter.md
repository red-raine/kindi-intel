# GraphDrafter

> God node · 141 connections · `C:\Users\myste\AppData\Local\Temp\kindi-114\kindi\qwen4exp_mtp.py`

## Connections by Relation

### contains
- [[qwen4exp_mtp.py]] `EXTRACTED`

### inherits
- [[Drafter]] `EXTRACTED`

### method
- [[._passes()]] `EXTRACTED`
- [[._prompt()]] `EXTRACTED`
- [[.stream()]] `EXTRACTED`
- [[.generate()]] `EXTRACTED`

### rationale_for
- [[the drafter on the fast path: the head drafts k tokens (on the card), the main m]] `EXTRACTED`

### uses
- [[GraphDecoder]] `INFERRED`
- [[Model]] `INFERRED`
- [[FlashNextBackend]] `INFERRED`
- [[Engine]] `INFERRED`
- [[CPUDecode]] `INFERRED`
- [[DraftSampler]] `INFERRED`
- [[RemoteExperts]] `INFERRED`
- [[_HipBlas]] `INFERRED`
- [[Qwen3.8-Flash-Next (the qwen4exp card engine, kindi.qwen4exp_gpu) in Kindi's ser]] `INFERRED`
- [[(token ids, logits as float64) of the tokens of logit row z within 16 temperatur]] `INFERRED`
- [[the sampler's distribution for logit row z: (token ids, probabilities) after the]] `INFERRED`
- [[speculative sampling for the drafted stream (kindi.qwen4exp_mtp.GraphDrafter, sa]] `INFERRED`
- [[The interface the Lightning backend drives (reset, prefill, step, snapshot, rest]] `INFERRED`
- [[the state at the last assistant header: the small states copied, the K/V (and in]] `INFERRED`
- [[the snapshot's state; False (nothing changed) when the live state no longer hold]] `INFERRED`
- [[Reuse the retained prompt state after the backend matches the complete token seq]] `INFERRED`
- [[read ids at positions start ..; returns the greedy next token]] `INFERRED`
- [[reply of ids with MTP drafts (kindi.qwen4exp_mtp.GraphDrafter.stream; greedy, or]] `INFERRED`
- [[write tok at the next position (the decoder, loaded from the kept state at the f]] `INFERRED`
- [[a drafted reply is running: step() hands out the drafter's tokens (sampled alrea]] `INFERRED`

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*