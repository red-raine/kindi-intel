# Doing (updated 2026-12-18)

Short-lived log of what is in flight right now. When an item is finished, move it to `research/TODO.md`
(done) or to the status board in `research/masterplan.md` and delete it here.

## Now

1. **CPU port to `intel-1.1.4` — core DONE (2026-12-18).** `rows8_b2`, `kc_step2`, `kc_state_load`,
   `Runner.spec_*`, `KINDI_CPU_SPEC`, `generate_spec` and `kindi spec-check` are on `intel-1.1.4`,
   dispatched through 1.1.4's `rows8_impl` with the scalar reference kept. `python -m tools.selftest`
   (12 ok) and `kindi spec-check --tokens 8` pass on the synthetic fixture. Still open: `kc_vlut_gemv`
   measurement surface (with `tools/vlut`), MoE `moe_fetch`/`kc_stage` after diffing 1.1.4 `moe_cpu.c`,
   `cputune.py` remainder from `intel-npu-gpu-acceleration-7749e`, and token-exactness on a real 2B pack
   (8 threads).
2. **Training/conversion pipeline plan is caught up** — `research/PIPELINE-PLAN.md` now has S0 (kernel
   catch-up), S2b (RCO+GSQ converter), S2c (post-quant KL distill + tangential LoRA + NLM projection +
   draft-head distillation), S4 (datasets: local diffs/logs, `B:/datasets` cleaned, Lean 4 APRIL),
   S5b (lm-eval/lighteval + Harbor two-tier evals in kiri), S7 (`knowledge.klut`), S6 tests and E1-E12.
3. **DONE today on this branch:** fp16 epilogue simulated at K=1024 (2.94e-4 rel L2 fp16 out vs 2.08e-4
   fp32 out, 0 argmax changes; keep fp16 store, fp32 only for bit-exact logits); 235 wiki files converted
   to UTF-8; root README refreshed; `tools/bitnet_gemm` now 10 checks. The research docs, wiki, scripts,
   infra compose and `tools/bitnet_gemm` are now on `intel-1.1.4` as well as the 0.3.0 research branch.

## Next (needs a machine or a root prompt)

- `nyx`: kiri has no cluster yet (`kiri k8s status`: not created), no k3s binary, docker inactive. Joining
  `tye`/`lyre` needs k3s join token + server URL from a root shell; see `research/INFRA-RUNBOOK.md`.
- `tye` / `lyre`: k3s v1.37.2 active, kubeconfig `/etc/rancher/k3s/k3s.yaml` root-only (`6443` open,
  `lyre` peer `2380`). Join + node list + kubeconfig for `zcoder` need root.
- `lyre` gitea is up on `http://192.168.8.117:3000` (v28.1.0, verified 2026-12-18); data drive is
  `/mnt/media` (3.6T USB). Old remote `192.168.8.217:3005` is dead; `lair/kindi-intel` returns 404 on the
  new host. Migrate/move repo + PV onto k3s with the USB path; update local git remote.
- `crystal eyes`: not in `~/.ssh/config`; install path via kiri TBD.
- Harbor/lighteval: local kiri 0.3.2 doctor is ok (`engine/docker/http/https/storage`); compose stub is at
  `research/infra/docker-compose.eval.yml`; run needs a model endpoint and (for Harbor) a Docker socket.
