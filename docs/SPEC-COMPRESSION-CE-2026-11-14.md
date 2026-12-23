# Spec decoding as compression & cross-entropy — CAPC-inspired ideas (2026-11-14)

Status: research note / hypothesis map. No new timed speed win claimed; all empirical numbers cited are from measured runs documented in `thoughts/references/spec-findings-2026-11-14.md` and `docs/SPEC-RESEARCH-2026-11-13.md`.

## 1. Framing: drafting = compressing the target’s next tokens

Greedy speculative decoding verifies a cheap draft against the target and commits only the prefix the target would have produced (token-identical). Read through a compression/cross-entropy lens:

- **Draft quality = predictability of the target under the drafter.** For a 1-token draft, each step proposes `d_t = argmax draft(·|x_{<t})` and the target accepts iff `d_t == argmax target(·|x_{<t})`. The acceptance rate `p = E[1{accepted}]` is the drafter’s greedy-match accuracy on the target’s path. A probabilistic drafter’s per-token cross-entropy on the target path, `H_t = -log p_draft(t*_t | x_{<t})`, lower-bounds how “compressible” that token is by the drafter; high acceptance ⇔ low conditional surprisal / low cross-entropy gap on the realized tokens.
- **Verification work as the “uncompressed” cost.** One fused 2-token pass costs `r = t_step2/t_step = 1.52×` one plain step (`bonsai-2b-v2`, nyx). Expected progress per pass is `1+p` target tokens, so effective speed is `(1+p)/r` vs plain: **break-even `p > r-1 = 0.52`**, ceiling **`2/r = 1.316×` unreachable; `1.24×` at `p=0.88`** (compute/latency-bound pass: marginal token +5.69 ms, §13). Acceptance is therefore the “compression ratio” of verification compute; below 0.52 the draft is net-negative overhead (like spending decode/encode cost to achieve expansion).
- **Non-stationary compressibility.** Acceptance is window/domain dependent: pycode 0.619 (0.26–0.94), docs 0.785, goqa 0.811, prose narrative 0.529 with prompts at 0.348/0.341, prose offsets 0.79–0.92, and within-request recovery (off11560: 11/32 early = 0.344, 37/66 overall = 0.561). Some spans are highly predictable/repetitive (low CE under a 4-gram/context drafter), others are high-surprisal for that drafter.

## 2. Ideas borrowed (analogically) from CAPC / prompt-caching × compression

Source context: arXiv:2607.15516 (Cache-Aware Prompt Compression). It treats a **static, cache-compatible (query-agnostic) prefix** as reusable and shows per-query mutation can destroy prefix reuse; under a real (non-ideal, tiered) cache, over-aggressive local optimization can move you into a worse regime, so a **tier-/stability-preserving bound** beats naive maximization.

| CAPC idea | Spec-decoding analogue (compression/CE view) | Status / evidence here |
|---|---|---|
| **Query-agnostic / prefix-stable preserves reuse** | A drafter state that is stable/reusable amortizes build cost. The in-context n-gram is “free” and updates online; a **static spine** over a corpus is query-agnostic/reusable but gave only small gains (+7 accepted for +25 drafts on goqa, ~+1% e2e elsewhere). A per-request heavy index (suffix automaton, large tree) has build/maintenance cost — worth it only if acceptance gain × saved passes exceeds overhead (not yet shown; §9 longer contiguous match gave 0.508→0.508 on one sample). | Spine measured small/neutral; SA headroom unproven on tested samples. |
| **Breaking the prefix/cache = per-query adaptation cost** | Adapting the drafter to the current request can help on “hot” spans but costs compute/memory now. Analogue: spending drafter work when the segment is incompressible (low `p`) is doubly bad — you pay overhead and get rejections. Prefer cheap/static proposals, escalate adaptation only where measured CE/acceptance justifies it. | Hypothesis; no adaptive-drafter prototype measured. |
| **Tier-preserving bound / don’t over-compress into a worse tier** | The break-even `p>0.52` is a hard tier: below it spec is slower than plain. The acceptance **gate** enforces this tier. But a **fixed early checkpoint** can mis-tier a recovering request: off11560 was 0.344 at draft 32 (gate trips) yet 0.561 overall — an **early-trip false positive** that disabled a span that, in aggregate, cleared break-even. This mirrors “over-compression drops you out of the good cache tier”: a local decision creates a globally worse outcome. | **Measured** (2 runs @128 tok: gated 0.900/0.887×, ungated 0.872/0.855× on that noisy slice; the classification error is clear even where timing is noisy). |
| **Two-tier / non-uniform hit behavior** | Acceptance is bimodal over windows (0.26 vs 0.94 in pycode; 0.348 vs 0.9+ in prose). A single global policy is suboptimal: high-CE spans want plain decode, low-CE spans want speculation. Policy should be **segment-aware / non-stationary**. | Observed across corpora/windows. |

## 3. Hypotheses (falsifiable)

- **H1 — Checkpoint false positives are policy, not fate.** On recovering traces (early rate < floor, cumulative rate ≥ floor, e.g. off11560 shape: 11/32 then 26/34), a policy with (a) a later/sliding decision window, or (b) one re-enable probe after cooldown, will classify the request as “net speculative” more often than the current single checkpoint, **without** re-enabling on consistently-low traces (off11176 shape: 12/32, stayed low/no win). *Kill if* it increases time-in-spec on consistently-bad windows or regresses pycode no-regress cases.
- **H2 — Acceptance is an empirical cross-entropy signal usable for control.** The running accept/reject sequence estimates local match probability `\hat p_t`; its variance/non-stationarity predicts whether a fixed gate will mis-tier. A hysteresis/sliding estimate (e.g. EWMA or windowed rate over last W drafts) should reduce tiering error vs a one-shot count-at-N, at negligible overhead. *Measure:* classification vs mined ground-truth cumulative rate on logged windows (offline replay) and timed A/B on nyx.
- **H3 — “Cache-stable” drafter artifacts help only where reuse amortizes.** Static/global n-gram stats (query-agnostic) are cheap and reusable across requests but low-ceiling; request-local adaptation helps only on spans whose CE reduction × pass savings > adaptation cost. Given `r=1.52`, a drafter improvement matters only insofar as it moves `p` across 0.52 or materially toward 0.88 on targeted slices. *Kill if* a heavier drafter’s overhead exceeds `(Δp)/r` gain on the windows that actually trip/lose.
- **H4 — Segment the stream by compressibility.** Since spans range 0.26–0.95, a segmenting policy (speculate while `\hat p` high, fall back while low, re-probe periodically) dominates a single irreversible trip on mixed traces, provided re-probes are cheap and token-identical. *This is the direct “tier-preserving under non-stationarity” analogue.*

## 4. Executable next steps (measured)

1. **Offline gate-policy replay (no GPU, uses existing logs/numbers):** formalize policies — `fixed@N` (current), `sliding(W)`, `fixed@N + cooldown + re-probe once`, `hysteresis` — and evaluate against the known trace shapes (off11560: recoverer, off11176: consistently low, pycode-off0: high). Record false-positive/false-negative tiering vs cumulative break-even. *(analysis; establishes H1 direction before timing)*
2. **Implement a candidate policy behind an env flag** (token-identical; plain-step fallback unchanged) and run `tools/specbench/gate.py`/targeted A/B on the same nyx windows with ≥4 runs and per-prompt medians: must not regress pycode-off0, must reduce mis-tiering on off11560-class windows, must still trip off11176-class.
3. **Per-domain “compressibility” profile:** mine `KINDI_SPEC_LOG` over more narrative/Fable/Qwen domains to estimate `p` distributions (mean, variance, run lengths above/below 0.52). This quantifies how much time is spent in the “good tier” and bounds H4 headroom.
4. **Adaptive/escalation drafter only if H3 pencils out:** compare acceptance lift of a heavier proposer on logged low-`p` spans against its per-draft cost; reject if it cannot cross 0.52 on those spans within overhead.

## 5. What this does *not* claim

- No proof that any alternative gate is faster end-to-end yet (timing dominated by host noise in small samples). 
- No claim that cross-entropy can be computed exactly here without target/draft logprobs; `p` (greedy match rate) is the operative, measured proxy.
- No equivalence between API prompt-cache economics and local decode compute — only the structural reuse/tiering/non-stationarity analogies above, each tied to a local measurement or a falsifiable test.
- Token-identical output and paired comparison remain mandatory for any “win”.
