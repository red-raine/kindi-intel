# funcscreen: a functional acceptance screen beside the NLL gate (masterplan P2)

A converted pack can be lossless on likelihood and still write code that does not run. This screen scores what the
model *produces*, not what it predicts: 40 fixed items (`prompts.py`, sha256 recorded in every run), greedy
generation at a fixed token budget, outputs stored so a later arm is compared against the same generations.

```
python -m tools.funcscreen --pack PACK --tokens 200 --out run.json
python -m tools.funcscreen --compare a.json b.json     # paired pass-rate delta with a 95% interval over items
python -m tools.funcscreen --selftest
```

## What each item is scored on

- **Code (20 items):** a prompt prefix, a function name, and declared input/output facts. Three layers, kept apart:
  1. **parse** — the longest line-prefix of prompt + continuation that parses and defines the function. A free
     continuation does not stop at the end of the function: it repeats definitions and ends mid-expression, so
     whole-text parse punishes length, not wrongness (measured: 15 of 20 bonsai-2b continuations failed whole-text
     parse with a correct function in the first lines).
  2. **astvalid** — `tools.astvalid` over the scored prefix: TRUE / FALSE / UNKNOWN. UNKNOWN is an abstention,
     reported as such, never counted as a pass.
  3. **exec** — the one function node is executed against the declared facts. A parseable function that does the
     wrong thing fails here, which is the failure mode a parser cannot see.
- **Arithmetic (20 items):** exact-match on the first number in the continuation.

## Measured (2026-11-07)

- Selftest: 11/11 checks — the three layers on known-good / fluent-nonsense / wrong-but-parseable / self-contradictory
  outputs, the kill property, a zero-width interval for a pack against itself, and determinism on the synthetic
  fixture (random weights: plumbing only).
- Kill property on **real generations** (`prism-ml/Ternary-Bonsai-2-2B`, 40 items × 200 greedy tokens, ctx 263):
  the pack's own outputs pass 32/40 (code 16/20, arithmetic 16/20); the same outputs with tokens shuffled pass
  6/40. Paired pass-rate delta **−0.65, 95% interval [−0.80, −0.50]** over the 40 items — resolvable. The four code
  failures are genuinely wrong functions (a Celsius conversion that returns −491.7 at 0, `word_count` returning a
  list, `swap` returning its inputs, `flatten` with the wrong signature), and the four arithmetic failures are
  wrong numbers, not format misses. Run JSON: `B:/models/scratch/funcscreen-bonsai2b.json` (pre-prefix-scoring
  outputs; rescoring the stored generations with the prefix rule gives the 32/40 above).

## What is not yet measured

- **The plan's kill test — control vs the 64-way merge (+1.08 nats) — has not been run.** The merge and control
  arms on this host are GGUFs under `B:/models/scratch` (`qwen3moe-control-q4.gguf`,
  `qwen3moe-merged64-k4-q4.gguf`); no converted kindi packs for them exist here, and the engine runs kindi packs.
  The converter was the blocker until 2026-11-10, when `kindi/moeconv.py` landed (`kindi convert` now routes
  `qwen3moe` there): it streams a MoE GGUF layer by layer into the names the CPU layout reads, and its selftest loads
  the result through `Engine`. **It is a lossy 2-bit re-quantisation of a Q4_0 source, not an import** — the manifest
  records `requant_mse` — so the screen's two arms are both damaged by the same quantiser and the comparison is still
  paired, but nothing may be called lossless about it. If both arms floor to ~0/40 the screen has told us the
  re-quantisation is what broke the model, and that is a result to report, not a failure to hide.

### The control arm now exists (2026-11-10)

`B:/models/scratch/kindi-qwen3moe-control-absmean` is the full **48-layer, 128-expert x 8-active** control pack built
from `qwen3moe-control-q4.gguf`: **8.11 GB**, 18,432 pair-coded matrices, `requant_mse` **1.2e-4** over
30,531,911,680 weights, written in **2,401 s**. The scale scheme is `absmean`, and that is a measured choice rather
than a default: `lsq` costs 0.62 s per expert matrix (3.2 h for this model) against 0.03 s, and the two arms of a
screen must share one scheme or their difference is partly the quantiser.

The engine loads it (`kindi.cpu.Engine`, AVX2 tier bit-exact against scalar, 16 threads, 491 s to load 8 GB from
disk) and greedily decodes two tokens in 0.5 s at ctx 64. What that establishes is plumbing: a real 30B MoE is now a
pack this engine serves. **The 40 items have not been run on it, and no arm has been packed yet** - so the screen is
still a capable gate rather than a proven one on these arms. Command once a pack exists: the two `--pack` runs, then
  `--compare`. Until that run exists, every
  lossless claim in this repo is still a likelihood claim, and this screen is a *capable* gate, not yet a
  *proven* one on the arms it was built to reject.

### The arm exists, and the shared quantiser is not neutral (2026-11-11)

`B:/models/scratch/kindi-qwen3moe-merged64-absmean` is the merge-64 arm as a pack the engine serves: **4.26 GB**,
48 layers, **64 experts x 4 active**, 9,216 pair-coded matrices, `requant_mse` **9.67e-05** over 16,030,105,600
weights, 886 s at `absmean`. It is the arm P3 scored at +1.0770 on the 1,270-token walk. Writing it needed
`kindi convert --scheme`: the converter hardcoded `lsq` for `qwen3moe`, so a pack asked for at absmean came back at
lsq and the two arms would not have shared a quantiser (now threaded; `python -m kindi.moeconv SRC PACK --scheme
absmean` is the same writer as a command).

That pre-run says the premise of this comparison is false: **the quantiser both arms share is not a cost they can be
compared through, it is a model-destroying step.** One model, one tokenisation, one forward path, the arms differing
only in the weights the reader returns (`tools/moe_requant/probe.py`):

| arm | forward | tokens | NLL |
|---|---|---:|---:|
| Q4_0/Q2_K source | reference (`Qwen3Moe`, float) | 40 | 5.6749 |
| the same weights, ternary-rounded (absmean, group 128) | the same reference forward | 40 | **13.0547** |
| the control pack, as `Engine` serves it | `kindi.cpu.Engine` | 40 | 13.4931 |
| the control pack, four held-out documents | `Engine` | 1,016 | 13.3940 (source: 3.8268) |

The quantiser costs **+7.3798 [+6.6584, +8.5821]** nats a token (40 tokens, paired block bootstrap); the writer and the
engine add **+0.44** on top of a reference ternary forward - 17x smaller, which is the residue of two implementations
under one lossy step, not a writer bug.

Two consequences, both measured:

- **The pack is worse than uninformative.** Uniform over the 151,936-token vocabulary is ln(151936) = **11.93** nats.
  The pack reads 13.39 over 1,016 tokens, so its predictions are not "noisy but centred", they are confidently wrong.
  `requant_mse` 1.2e-4 sounds small and is not: against these weights it is ~50% relative error, which is what
  collapsing sixteen levels to three without training does.
- **This screen cannot separate the arms it was written for.** Both arms carry the collapse, so both floor at ~0/40 and
  the paired delta is bounded at zero by construction. P2 stays a *capable* gate - its kill property is measured on real
  generations, 32/40 vs 6/40 - but it cannot be *proven* on these arms, and **no merge verdict may be read through it**.

What would unblock it is a ternary **MoE**: a QAT checkpoint, or a refit against the source's own outputs
(`kindi/refit.py`'s route, which recovers the Bonsai QAT original to +0.021 nats). No converter flag gets there, and
at 2 bits a weight the pack is not a fair vehicle for any edit.

### Status of the run itself

The control arm's 40 items at 200 greedy tokens are run: **0/40 overall** (code 0/20, arithmetic 0/20); `astvalid`
over the code arm reported 7 true, 0 false, 13 unknown (abstained), 7 parse failures
(`B:/models/scratch/funcscreen-qwen3moe-control.json`). The merged arm's screen is not started and should not be: the
control already floors, so the paired delta cannot move, and the number that matters is the quantiser's +7.38. The
kill property remains what the README states above (32/40 vs 6/40 on real generations) - this run establishes the
precondition, not a rejection of the gate.
- One pack (bonsai-2b, 2B) has been screened. No interval is quoted for its pass rates across packs; the paired
  bootstrap is over items within one comparison.
