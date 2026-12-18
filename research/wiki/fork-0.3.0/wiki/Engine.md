# Engine

> God node · 46 connections · `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\gemma4.py`

## Connections by Relation

### contains
- [[gemma4.py]] `EXTRACTED`

### inherits
- [[object]] `EXTRACTED`

### method
- [[.forward()]] `EXTRACTED`
- [[.forward_batch()]] `EXTRACTED`
- [[._forward_graph()]] `EXTRACTED`
- [[.__init__()]] `EXTRACTED`
- [[._f32()]] `EXTRACTED`
- [[._linq()]] `EXTRACTED`
- [[._graph_forward()]] `EXTRACTED`
- [[.close()]] `EXTRACTED`
- [[._linear()]] `EXTRACTED`
- [[._attend_batch()]] `EXTRACTED`
- [[.repack_iq4()]] `EXTRACTED`
- [[.pad_kquants()]] `EXTRACTED`
- [[._attend()]] `EXTRACTED`
- [[._attend_batch_h()]] `EXTRACTED`
- [[._xch()]] `EXTRACTED`
- [[._attend_dev()]] `EXTRACTED`
- [[._xch_b()]] `EXTRACTED`
- [[.step()]] `EXTRACTED`
- [[.reset()]] `EXTRACTED`

### rationale_for
- [[Single-stream Kindi Gemma 4 E4B CUDA decoder; packed GGUF weights stay resident.]] `EXTRACTED`

### uses
- [[GGUF]] `INFERRED`
- [[Kindi]] `INFERRED`
- [[TPEngine]] `INFERRED`
- [[Shard]] `INFERRED`
- [[SliceFile]] `INFERRED`
- [[Kindi OpenAI-compatible server.\n\n  GET  /health                 status, live p]] `INFERRED`
- [[True when the last tokens are one block of 4..256 tokens repeated (at least 4 ti]] `INFERRED`
- [[Gemma 4 in tensor parallel: KINDI_G4_TP=1 always, 0 never; auto (the default) wh]] `INFERRED`
- [[Engine + tokenizer + cache + sampler, shared by the HTTP layer and `kindi chat`.]] `INFERRED`
- [[exact | fast: the state file (written by `kindi head`) wins over the config.]] `INFERRED`
- [[the next token: already drawn by speculative sampling, or sampled now]] `INFERRED`
- [[the next token inside a tool call: the best candidates that keep the call syntax]] `INFERRED`
- [[Yields ("text", piece) while generating, then ("done", info). cancel: a threadin]] `INFERRED`
- [[An engine error other than a bad request. Drop the cache state (it may be half u]] `INFERRED`
- [[Kindi Gemma 4 on two cards in tensor parallel (Nemotron 3.5 Bolt E4B on two Quad]] `INFERRED`
- [[the GGUF tensors as one card sees them: split tensors are cut to this card's row]] `INFERRED`
- [[which tensors are split, and how]] `INFERRED`
- [[one card's engine: half the heads and half the FFN, with the exchange hooks fill]] `INFERRED`
- [[Nemotron / Gemma 4 on two cards; forward() and forward_batch() as Engine's]] `INFERRED`
- [[prompt path: card 0's partial + card 1's, in that order, on both cards]] `INFERRED`

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*