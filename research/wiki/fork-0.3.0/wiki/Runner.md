# Runner

> God node · 38 connections · `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\cache.py`

## Connections by Relation

### contains
- [[cache.py]] `EXTRACTED`

### inherits
- [[object]] `EXTRACTED`

### method
- [[.prepare()]] `EXTRACTED`
- [[._save_ckpt1()]] `EXTRACTED`
- [[._park()]] `EXTRACTED`
- [[._enforce()]] `EXTRACTED`
- [[._restore()]] `EXTRACTED`
- [[._unpark()]] `EXTRACTED`
- [[.__init__()]] `EXTRACTED`
- [[._dense()]] `EXTRACTED`
- [[._save_ckpt()]] `EXTRACTED`
- [[._held()]] `EXTRACTED`
- [[._set_state()]] `EXTRACTED`
- [[._resume_in()]] `EXTRACTED`
- [[.step()]] `EXTRACTED`
- [[.spec_next()]] `EXTRACTED`
- [[.idle()]] `EXTRACTED`
- [[.spec_begin()]] `EXTRACTED`
- [[.spec_stop()]] `EXTRACTED`

### rationale_for
- [[The engine plus the cache. self.tokens = the tokens whose effect is in the engin]] `EXTRACTED`

### uses
- [[Ngram]] `INFERRED`
- [[Kindi]] `INFERRED`
- [[Scripted]] `INFERRED`
- [[Kindi OpenAI-compatible server.\n\n  GET  /health                 status, live p]] `INFERRED`
- [[True when the last tokens are one block of 4..256 tokens repeated (at least 4 ti]] `INFERRED`
- [[Gemma 4 in tensor parallel: KINDI_G4_TP=1 always, 0 never; auto (the default) wh]] `INFERRED`
- [[Engine + tokenizer + cache + sampler, shared by the HTTP layer and `kindi chat`.]] `INFERRED`
- [[exact | fast: the state file (written by `kindi head`) wins over the config.]] `INFERRED`
- [[the next token: already drawn by speculative sampling, or sampled now]] `INFERRED`
- [[the next token inside a tool call: the best candidates that keep the call syntax]] `INFERRED`
- [[Yields ("text", piece) while generating, then ("done", info). cancel: a threadin]] `INFERRED`
- [[An engine error other than a bad request. Drop the cache state (it may be half u]] `INFERRED`
- [[kindi spec-check: does the serving loop's two-token pass leave the state where a]] `INFERRED`
- [[the state one `step` leaves: the recurrent state, and the K/V the fed tokens wro]] `INFERRED`
- [[A drafter that proposes what the plain run produced, so acceptance is determinis]] `INFERRED`
- [[greedy through `Runner.step`: the tokens, and the state at each of them (states[]] `INFERRED`
- [[One request through the loop the server runs: emit, test for the stop, and disca]] `INFERRED`
- [[The same greedy request twice through the server's own loop (server.Kindi.genera]] `INFERRED`

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*