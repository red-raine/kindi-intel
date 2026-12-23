# Intel / local-inference research notes (feasibility hypotheses)

Short-lived capture of the session's new external leads. Hypotheses only until an experiment with an interval says otherwise.

External links folded in this session:
- https://arxiv.org/html/2508.06753v2
- https://www.intel.com/content/dam/www/public/us/en/documents/product-briefs/9th-gen-core-desktop-brief.pdf
- https://premioinc.com/pages/ai-edge-inference-computer-with-9th-gen-intel-core
- https://community.intel.com/t/different-segmentation-model-result-by-openvino-between-skylake-and-cascadelake-cpu/121637/4
- https://www.reddit.com/r/LocalLLaMA/comments/1nhcsmz/free_10_speedup_for_cpuhybrid_inference_on_intel/
- https://www.intel.com/content/www/us/en/support/articles/000099192/processors/intel-core-processors.html

## New Intel / local-inference research leads (feasibility notes, not measurements)

These came in during the current session. None of them is a kindi result yet; they are candidates to gate behind exactness/CI or behind a single concrete experiment.

### H-cpu-bitwidth — arXiv 2508.06753v2 (AVX2 VNNI4-interleaved int2/int1, low-bit up-convert-and-compute)

- Concrete claim worth reading against our form: a 4-way VNNI-interleaved layout for int2/int1 that up-converts and computes on AVX2 VNNI, on CPUs without AVX-512.
- Gate for kindi: relevance is only real if a comparable low-bit *pack* can be made token-exact for kindi's current ternary pair-code GEMV path. kindi's kernel arithmetic is settled on fp32 pair tables (and a non-exact int8 prototype off by default); the question is not "is low-bit faster on AVX2" but "can we hold exactness on our models with a different storage layout, and is the roofline then worth it".
- Actionable next step only after a microbench surface exists: the repo already has `tools/bitnet_gemm/stream_probe.py` and friends; if a low-bit layout is to be considered at all, it is measured there first, and any kernel work is behind a paired identical-input exactness check, same tokens same order, with the interval stated. Do not assume VNNI int8-dot helps the current ternary pair-table GEMV.

### H-cpu-gen — Intel 9th-gen Core desktop brief + Premio 9th-gen edge page + Intel DL Boost / VNNI KB

- These are platform framing: target-class description (9th-gen Core desktop, AVX2, no AVX-512, DDR4, the memory-bandwidth-bound decode picture) and one commercial edge box that markets the same class.
- The KB is the ISA/asking context for VNNI (and why "does VNNI help" has to be answered by what the kernel computes, not by the flag existing).
- Not Lyre/host measurements. The actual target measurement for this branch is the i9-9980HK host and/or the Lyre N100; these docs help scope the question, they do not answer it.

### H-openvino-nondeterminism — Intel forum thread on different segmentation results between Skylake and Cascade Lake under OpenVINO

- Relevance if we ever bring OpenVINO GenAI (or another CPU runtime that ships its own kernels/optimisations) onto the i9 Ultra target: cross-CPU-gen and cross-version results can differ.
- Operational consequence: any such run must be verified with paired identical-input checks across the hosts/version we care about, not assumed equal. This is the same gate discipline as everything else here — same tokens, same order, both arms, interval.

### H-ferro-igpu — Lyre rusticl + /dev/dri

- Lyre's Ubuntu 24.04 image can load `mesa-opencl-icd ocl-icd-libopencl1 clinfo`, and `clinfo -l` has shown rusticl.
- Hypothesis only: if ferro's OpenCL path accepts rusticl / the Lyre iGPU, a GPU compute check may be doable in `ubuntu:24.04 --device /dev/dri`.
- Do not assume it works. The verification is to run the ferro OpenCL entry point on Lyre and read the result/errors; if it refuses rusticl or the device, that is the finding.

### H-cpu-thread/hybrid — repo already contains the relevant result direction

- The upstream diff to `kindi/kcpu.c` and `kindi/cpu.py` already carries hybrid-part topology work (P-core-only pinning, `topo_threads`, tier selection, per-channel calibration hooks, K/V cache quant formats, two-token exact path `kc_step2`, VLUT measurement surface).
- Treat the research links as context for *why* that class of issue matters; the repo's numbers are the repo's numbers, and new external claims do not replace them.
