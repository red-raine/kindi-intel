# Integration map: one runner, multiple devices, MoE wired in

Audience: the working session that turns this branch into our Strata/llama.cpp-class runner.
Purpose: decide *what* we are integrating before we move code, so NVIDIA/Intel/CPU/MoE each land
behind the same harness instead of as another one-off path.

## 1. The target, restate

A single serving stack where these are first-class devices, chosen by the same harness semantics:

- **CPU** — the AVX2 host path we already run.
- **NVIDIA dGPU** — the upstream CUDA stack we already carry.
- **Intel iGPU** — free on the ultra PCs; measured here as *not a decode win on DDR5*, but still a first-class device slot.
- **Intel dGPU (Arc Pro B50-class)** — the realistic Intel win; needs a non-CUDA path.
- **Intel NPU** — optional offload target, not a general LLM decode pillar until proven.

And MoE must be wired into the runner, not sit beside it.

## 2. What the harness already has

- `kindi/server.py:Kindi.__init__` is the real device bootstrap today:
  - it imports CuPy,
  - reads `kindi_pack.json` `backend`,
  - for `backend == "kindi_gemma4"` it uses the Gemma-4 CUDA engine path directly,
  - otherwise it calls `make_engine(pack, ...)` and builds the CPU runner/sampler around that engine.
- `kindi/engine.py:make_engine` is the Qwen-family device gate:
  - `KINDI_DEVICE=cpu` or no CuPy → `cpu.Engine`,
  - else GPU `Engine`, or `tp.TPEngine` for two-card tensor parallel.
- The speculative machinery is also split:
  - GPU side: `kindi/spec.py` + CUDA-side `spec.cu` + the tensor-core plan path.
  - CPU side: `cpu.Engine.step2`, `cache.py:Runner.spec_begin/spec_next/spec_stop`, `cpu.generate_spec`.
  - Extra drafters already exist as env-selected modes: `kindi/mtp.py` (MTP head) and `kindi/dspine.py` (neural drafter).
- The CPU-side MoE story exists but is a separate engine family:
  - `kindi/moe_cpu.c` + `kindi/moe_cpu.py` — DeepSeek-V4.1-Flash-style MXFP4 routed experts, own persistent thread pool, NUMA placement, combine/parts API.
  - This is not the ternary Bonsai `cpu.Engine` MoE path.

So the repo already has enough to be “multi-device,” but only if you already know which backend is which. The missing piece is a *single* device story a user/server can reason about.

## 3. The integration risk in this branch

- **Two CPU-side MoE surfaces.** `cpu.Engine` already reads MoE tensors from a kindi pack; `moe_cpu.c` is a different runtime for a different model class. If “MoE engine integrated” means both, we need an owner decision: one runner, one MoE runtime per device, or an explicit “this device runs this MoE runtime” map.
- **Speculative path is not one path.** CPU `step2`, GPU tensor-core `spec.py`, plus `mtp`/`dspine` drafters. Before we advertise speculative decoding as a feature, the harness should route speculation through one consistent interface per device.
- **New branch-only files are not all “the runner.”** Files like `moe_cpu.c/.py`, `mtp.py`, `dspine.py`, `tcp.cu`, `tcl.cu`, `nbq_mtp.cu`, `f16p.cu`, `hostram.py`, `lookup.py`, `container.py`, `lightning_*`, `spm.py` are real additions, but they are a mix of backend research, one-off kernels, and infra. We should label each as:
  - core runner,
  - device backend,
  - research scratch,
  - or candidate to prune.
- **NVIDIA is blocked by the host, not by the code.** On this Windows box there is no usable NVIDIA driver stack; the K6000 path is really a `nyx` path. So “test NVIDIA” is a remote-host gate, not a local compile gate.

## 4. Proposed device model

A minimal, honest first-class-device model for this branch:

- Every device exposes the same *serving contract* the harness already uses where possible:
  - load a pack/model,
  - prefill,
  - decode one token or a verified batch,
  - optional speculative mode,
  - token-exactness check against a reference where one exists.
- `KINDI_DEVICE` stays, but it is a *class* selector, not just `cpu` vs `gpu`:
  - `cpu` → ternary Bonsai CPU engine,
  - `cuda` → upstream CUDA path,
  - `intel-igpu` → Level Zero / SYCL / OpenCL path (if/when we build it),
  - `intel-dgpu` → Arc dGPU path,
  - `intel-npu` → NPU offload path if/when we validate it.
- MoE lives *inside* the device backend that can run it:
  - ternary MoE on the CPU engine,
  - MXFP4/DeepSeek-style MoE on the `moe_cpu` runtime,
  - GPU MoE on the CUDA path that already exists for the relevant model class.
- Speculative decoding is a *policy* on top of a device, not a separate backend:
  - same interface per device,
  - env/flag-selected drafter where a drafter exists,
  - acceptance + token-identity guarded.

## 5. Split NVIDIA + Intel in one step: the explicit definition before any code

I will not build a generic “split step” until the boundary is defined and the economics are measurable. For this branch, “split” must mean one of these, stated up front:

- **Model split across two devices** — one model sharded across NVIDIA + Intel, with a step boundary inside the model, residual/V/C crossing policy, and a measured per-step copy tax.
- **Expert/pipeline split** — some MoE work on one device, some on another; requires routing + expert transfer policy.
- **Prompt/generation split** — prefill on one device, decode on another; cheaper than a mid-step split and already a plausible Intel iGPU offload case.
- **Draft/verify split** — drafter on one device, verifier on another; this is closer to what speculative decoding already does.

Until one of those is picked and priced, “split NVIDIA + Intel in one step” stays a documented design option, not implemented code.

## 6. What “finished integrating” should mean here

Integration is done when:

1. The harness picks a device from one place and the choice is visible to the server/chat path.
2. Each first-class device has an owner backend, even if that backend is “not built yet, here is the ticket.”
3. MoE is behind the device model, not beside it.
4. Speculative decoding has one interface per device, with token-identity guarded.
5. There is a written, non-ambiguous NVIDIA test gate for when the card is reachable.
6. Intel GPU/NPU/I-GPU are represented as device slots with honest status, not as prose only.

## 7. Immediate next actions for this session

- Write the device-selection/intercept point proposal for the Qwen-family path, starting from `make_engine` + `server.py:Kindi`.
- Decide whether `moe_cpu` is a separate device/runtime or a research helper, and label the file tree accordingly.
- Consolidate the speculative interface question: CPU `step2` vs GPU `spec.py` vs `mtp`/`dspine`, and what the harness should call.
- Prepare the NVIDIA test gate now, so it is runnable when the card is reachable:
  - token-identity vs CPU on a fixed prompt,
  - then tok/s,
  - then a paired NLL walk if we claim same model.
- Do not claim speedup yet; the branch already says not to.

## 8. Out of scope for this session unless asked

- A full new kernel port for Intel dGPU/iGPU here on the Windows host.
- A generic two-device mid-step sharding rewrite before the split policy is chosen and measured.
- Committing large integration changes unless the user explicitly asks after reviewing this map.
