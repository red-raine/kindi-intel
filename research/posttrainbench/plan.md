# PostTrainBench — experiment entry (gated)

Sources:
- Repo README title read this session via GitHub page curl: "Measuring how well CLI agents like Claude Code or Codex CLI can post-train base LLMs on a single H100 GPU in 10 hours"
- arXiv v5 HTML read this session: https://arxiv.org/html/2603.24647v5

Status: gated research — past first GitHub page read, not yet reconciled

What changed this session:
- The GitHub repo page title reframes this entry more sharply than the arXiv title alone: this looks more like a **CLI-agent post-training task/benchmark** (how well can an agent post-train a base LLM on one H100 in 10 hours) rather than a generic artifact-benchmark fetch.
- That is closer to what the branch cares about than the arXiv HPO-only read, but it also raises a new gating question: is this a benchmark we run **once** to score a given artifact/setup, or is it a setup where the repo’s point is to test *agent-driven* post-training.
- Either way, the right next move is to reconcile the repo README/structure with the arXiv v5 read and decide whether any slice is usable here without turning it into eval contamination or a training-on-eval trap.

What the v5 HTML said (still valid, restated):
- Title: "Can LLMs Beat Classical Hyperparameter Optimization Algorithms? A Study on autoresearch"
- Core: benchmark LLM-based HPO agents vs classical HPO on an autoresearch-style training-code optimization task under a fixed compute budget.
- Main read: under a fixed search space, classical methods like CMA-ES and TPE beat LLM agents; code-editing LLMs close part of the gap; the hybrid Centaur shares CMA-ES state with an LLM and wins in their experiments.
- Conclusion read here: LLMs look most effective as a complement to classical optimizers, not a replacement.

What the GitHub landing page said this session:
- Title: "Measuring how well CLI agents like Claude Code or Codex CLI can post-train base LLMs on a single H100 GPU in 10 hours"
- Landing-page tag counts this session: PostTrain 151, agent 147, codex 34, post-train 32, benchmark 28, Claude Code 23, CLI agent 17, posttrain 21, Post-Train 10, AGENT 10.
- Artifact: `research/posttrainbench/github_page_read.txt`.

Planned steps:
1. Read the repo README and repo structure enough to say, in our own words, what the benchmark measures, what an agent must produce, and what counts as a pass.
2. Decide whether there is a useful adapter for kindi packs / our eval harness, or whether the repo is primarily an agent-training-task bench and therefore only indirectly relevant.
3. If useful, run on at least one local setup/artifact we already have and report with interval/token count/limitations.
4. If not, log the mismatch explicitly and stop at "not the right tool for this claim," without pretending the GitHub title alone settled it.

Notes:
- So far we have: an arXiv paper about HPO for a small LM training task, plus a GitHub page that reads like a CLI-agent post-training task/benchmark.
- The two are related in theme but not obviously identical artifacts; the repo README is the decision point.
- Until then, this entry stays gated.

Session readiness note (why this stays open):
- This entry was copied here as the final write-up, not resolved. The README/structure read has not happened yet, so the item is still **gated**, not done.
- If you want the next real step, it is one focused read of the repo README/structure and then either (a) a concrete adapter plan or (b) a closed mismatch note.
