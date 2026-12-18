# Kindi

> God node · 27 connections · `C:\Users\myste\.freebuff\worktrees\5b5aa0d9\cfd4443d-708c-45e0-965b-28754197a1f8\kindi\server.py`

## Connections by Relation

### calls
- [[_make_engine()]] `EXTRACTED`

### contains
- [[server.py]] `EXTRACTED`

### inherits
- [[object]] `EXTRACTED`

### method
- [[._generate_gemma()]] `EXTRACTED`
- [[.generate()]] `EXTRACTED`
- [[._pick()]] `EXTRACTED`
- [[._g4_call_token()]] `EXTRACTED`
- [[.head_mode()]] `EXTRACTED`
- [[._g4_text()]] `EXTRACTED`
- [[.__init__()]] `EXTRACTED`

### rationale_for
- [[Engine + tokenizer + cache + sampler, shared by the HTTP layer and `kindi chat`.]] `EXTRACTED`

### uses
- [[Engine]] `INFERRED`
- [[Runner]] `INFERRED`
- [[TPEngine]] `INFERRED`
- [[G4Cache]] `INFERRED`
- [[Cancelled]] `INFERRED`
- [[Sampler]] `INFERRED`
- [[Scripted]] `INFERRED`
- [[Entrypoint so `python -m tools.minion_lab` runs the CLI.]] `INFERRED`
- [[kindi spec-check: does the serving loop's two-token pass leave the state where a]] `INFERRED`
- [[the state one `step` leaves: the recurrent state, and the K/V the fed tokens wro]] `INFERRED`
- [[A drafter that proposes what the plain run produced, so acceptance is determinis]] `INFERRED`
- [[greedy through `Runner.step`: the tokens, and the state at each of them (states[]] `INFERRED`
- [[One request through the loop the server runs: emit, test for the stop, and disca]] `INFERRED`
- [[The same greedy request twice through the server's own loop (server.Kindi.genera]] `INFERRED`
- [[Kernel caches under state_dir, set before CUDA starts: CuPy's (CUDA C -> PTX) an]] `INFERRED`
- [[Checkpoints are dozens of 2 MB host arrays per state copy. glibc raises its mmap]] `INFERRED`

---

*Part of the graphify knowledge wiki. See [[index]] to navigate.*