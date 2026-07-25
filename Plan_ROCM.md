# Laguna ROCm Backend Plan

## Goal

Run the current Laguna model on an AMD Radeon RX 7900 XTX (`gfx1100`) with
24 GiB of VRAM, using the machine's 128 GiB of DDR RAM as the primary backing
store for offloaded weights and direct SSD streaming as a fallback.

The first release target is the current 63.56 GiB revised Laguna model with Q8
signal weights and Q4 routed experts. Support for the legacy 70.01 GiB mixed
Q4/Q6 model follows after the revised model is correct and stable.

There is no CPU backend, and implementing one is explicitly out of scope. The
existing Metal backend is the accuracy reference for the ROCm implementation.

## Implementation Status

Phases 1-7 are implemented and have been exercised on the RX 7900 XTX with the
full 63.56 GiB model: `gfx1100` builds, Laguna HIP attention/RoPE/KV kernels,
graph wiring, bounded routed-weight caching, explicit RAM and SSD weight
sources, memory guards, startup diagnostics, decode streaming with transfer
counters, and the Metal-to-ROCm primitive accuracy harness are present.

An earlier revision of this section claimed the backend was implemented when
Phase 6 (decode streaming) had never been wired up and two defects made the
model unusable on hardware. Both were found by running the model and are fixed:

- The Laguna routed-MoE wrapper drew its gate/up/down scratch from the shared
  `cuda_tmp_alloc` slab, which `routed_moe_launch()` also uses for sorted-pair
  and expert-tile metadata. The two aliased, the mid quantize overwrote the
  tile metadata, and prefill died with an illegal memory access on the first
  MoE layer. The wrapper now has its own slab.
- `cuda_stream_selected_finish_pending_missing()` could complete a load and
  compaction after `routed_moe_launch()` had already taken its upload-ready
  wait, leaving stream 0 unordered against the upload stream. Decode read a
  half-written expert cache and produced NaN on the first routed layer. The
  function now re-orders stream 0 behind the upload stream before returning.

Routed experts requantized to Q2_K or Q3_K are also supported, including
per-layer mixes, which required adding a Q3_K block/dot implementation, a
`q3k_path` with three kernels, and per-layer routed expert sizing throughout
the streaming cache accounting. Q3_K currently has no sorted or expert-tile
kernels, so it always takes the one-block-per-pair route; adding those is a
performance follow-up.

Remaining before the backend is complete: the automated Metal-reference
accuracy suite still has to be generated on the M3 Max and run here, and the
legacy F16/Q6 recipe and performance tuning remain follow-up work. Neither is
required to exercise the current Q8/Q4 recipe.

### Hardware results (RX 7900 XTX, 63.56 GiB Q4_K_M)

- 54-token prompt at `-c 32768`, `--prefill-chunk 4096`: coherent output,
  roughly 8 tok/s prefill and 4 tok/s generation.
- `--ram-offload` and `--ssd-streaming` produce bit-identical greedy output
  (24 steps, 20 alternatives each, maximum logit difference 0).
- Expert-cache budgets of 16 and 256 experts, the latter forcing about 11k
  evictions and 55 GiB of re-reads with a zero hit rate, produce output
  bit-identical to the default budget. Cache misses do not change output.

## Recommended Architecture

Use RAM-backed expert paging by default:

```text
128 GiB RAM / GGUF mmap
        |
        v
small pinned staging buffers
        | asynchronous HIP copies
        v
9.5-12 GiB routed-expert VRAM cache
        |
        v
Laguna ROCm kernels
```

Retain the existing direct SSD path as a lower-memory fallback:

```text
GGUF on SSD
        |
        v
O_DIRECT/pread into pinned staging buffers
        |
        v
shared routed-expert VRAM cache
```

RAM and SSD modes should differ only in how weight bytes reach pinned staging
buffers. They should share the same device cache, slab allocator, LRU,
selected-expert tables, upload streams, and GPU dispatch.

Do not make managed memory or direct GPU access to mapped host memory the
default. On a discrete GPU, explicit copies from small pinned buffers provide
better control over residency, transfer overlap, and failure handling.

References:

- [AMD HIP host-memory guidance](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/how-to/hip_runtime_api/memory_management/host_memory.html)
- [AMD Radeon ROCm compatibility](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.1/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html)
- [rocWMMA hardware support](https://rocm.docs.amd.com/projects/rocWMMA/en/docs-7.2.4/install/installation.html)

## Memory Budget

The revised Laguna model is approximately 63.56 GiB. About 59.5 GiB is routed
expert data, leaving approximately 4.1 GiB of token embeddings, attention,
router, shared-expert, normalization, and output weights that should remain
resident.

A provisional 24 GiB VRAM budget at 32K context is:

| Allocation | Approximate size |
|---|---:|
| Permanently resident non-routed weights | 4.1 GiB |
| Graph, KV cache, and scratch with 4096-token prefill chunks | 3.0 GiB |
| Two routed-layer prefill buffers | 2.5 GiB |
| ROCm/runtime safety reserve | 4.0 GiB |
| Dynamic routed-expert cache | 9.5-10 GiB |

At smaller contexts, the dynamic expert cache should be able to grow to roughly
11-12 GiB.

These values are planning estimates. Startup must compute the actual tensor
spans, graph allocations, requested context, and free VRAM. It must not rely on
hardcoded model-size assumptions.

The current fixed 16K Laguna prefill capacity requires about 5.7 GiB of scratch
by itself. A VRAM-aware and user-configurable prefill chunk is therefore
required. A 2048- or 4096-token default is more appropriate for a 24 GiB card.

## Phase 1: Establish the RDNA3 Baseline

1. Add a `rocm-gfx1100` or `rocm-rdna3` Make target while retaining the current
   Strix Halo target.
2. Validate the supported ROCm version and operating system on the target
   machine.
3. Probe and report:
   - total and free VRAM;
   - `asyncEngineCount`;
   - host-memory registration support;
   - measured pinned host-to-device bandwidth.
4. Adapt the discrete-GPU reserve logic from local commit `a7992c4`. A discrete
   device should reserve approximately `max(4 GiB, 5% of VRAM)` instead of the
   current fixed 16 GiB.
5. Add startup reporting for:
   - permanent weights;
   - graph, scratch, and KV allocations;
   - prefill buffers;
   - runtime reserve;
   - resulting routed-expert cache capacity.

### Exit Gate

The `gfx1100` build passes the existing ROCm smoke tests and can produce a
credible Laguna allocation plan before allocating the full model.

## Phase 2: Implement Laguna ROCm Primitives

Create `rocm/ds4_rocm_laguna.cuh`, include it from the ROCm compilation unit,
and replace the Laguna compatibility stubs in `ds4_rocm_compat.cu`.

Implement:

1. Per-head RMS normalization.
2. NeoX/YaRN rotary embedding.
3. Combined Q/K normalization and rotary embedding.
4. F16 ring-KV storage and wrap handling.
5. Decode GQA attention for both Laguna head layouts.
6. Causal prefill attention that stages the current chunk before committing it
   to the sliding ring.
7. Gated attention output using the existing softplus gate.

Begin with simple correctness-oriented HIP kernels. Add wave32, grouped-GQA,
and rocWMMA optimizations only after reference output agrees.

Tests must cover:

- 48 attention heads with 8 KV heads;
- 72 attention heads with 8 KV heads;
- positions near and beyond the 512-token sliding-window boundary;
- global-attention layers;
- causal prefill at chunk and ring-wrap boundaries;
- gate and softplus behavior.

### Exit Gate

Kernel fixtures agree with Metal-generated reference results within the
selected precision tolerances.

## Phase 3: Build the Automated Metal-to-ROCm Accuracy Suite

Add an automated, deterministic cross-machine test suite that can be run on
the 64 GiB M3 Max MacBook Pro to generate reference artifacts and on the ROCm
machine to validate the new implementation.

The 63.56 GiB model is too close to the Mac's total unified-memory capacity to
make loading the complete model a requirement. The mandatory test suite must
therefore validate the real Laguna Metal kernels and graph operations without
requiring the entire model to be resident.

Add:

- `tests/test_laguna_accuracy.c` as the backend-neutral test driver;
- `tests/run_laguna_metal_reference.sh` to build and run the suite on the Mac;
- `tests/run_laguna_rocm_accuracy.sh` to build and compare on the ROCm machine;
- `tests/test-vectors/laguna/manifest.json` to version the cases, shapes,
  tolerances, seeds, and artifact format;
- Make targets such as `test-laguna-metal-reference` and
  `test-laguna-rocm-accuracy`.

The driver must have two modes:

1. **Reference mode:** run the cases through Metal and write portable,
   versioned result artifacts.
2. **Candidate mode:** run the same seeded inputs through ROCm and compare its
   outputs with the copied Metal artifacts.

The host-side artifact reader and numerical comparator are test utilities, not
a model backend. They must not implement Laguna inference operations on the
CPU or create a second reference implementation.

Use deterministic seeded inputs and record:

- test-suite and artifact-format versions;
- source revision;
- tensor names, shapes, and data types;
- Metal device and build metadata;
- exact random seed;
- absolute and relative error summaries;
- the first failing tensor and index;
- checksums for all input and reference tensors.

The mandatory cases must include:

1. Per-head RMS normalization.
2. NeoX/YaRN rotary embedding at short, long, and boundary positions.
3. Combined Q/K normalization and rotary embedding.
4. F16 KV store, load, and 512-token ring wrap.
5. Decode attention for both 48/8 and 72/8 head configurations.
6. Causal prefill attention before, at, and across chunk boundaries.
7. Global-attention and sliding-window-attention layer cases.
8. Gated attention output and softplus behavior.
9. Q8 projection, router, Q4 routed-expert, and Q8 shared-expert integration.
10. A deterministic one-layer Laguna trace that records selected intermediate
    tensors after attention, routing, shared expert, routed experts, and the
    final residual.
11. A short multi-layer synthetic graph case that exercises orchestration and
    KV state without allocating the complete model.
12. Snapshot/restore and repeated-decode state transitions.

Use actual Laguna head dimensions and both attention layouts where practical.
For MoE integration, restrict the deterministic fixture to a small selected
expert set so that it fits comfortably in unified memory while still invoking
the production quantized kernels.

Define per-operation tolerances in the manifest instead of using one global
tolerance. Comparisons should report maximum absolute error, maximum relative
error, RMS error, and cosine similarity where appropriate. Router tests must
also compare selected expert IDs and ordering.

Expected manual workflow:

```bash
# On the M3 Max
make test-laguna-metal-reference
tests/run_laguna_metal_reference.sh out/laguna-metal-reference

# Copy out/laguna-metal-reference to the ROCm machine.

# On the RX 7900 XTX machine
make test-laguna-rocm-accuracy
tests/run_laguna_rocm_accuracy.sh \
    out/laguna-metal-reference \
    out/laguna-rocm-results
```

The scripts must return non-zero on a missing case, metadata mismatch,
checksum failure, numerical failure, unexpected expert selection, crash, or
timeout. They must print a compact pass/fail table suitable for attaching to a
bug report.

If a smaller compatible Laguna GGUF becomes available, add an optional
end-to-end prompt/logit test to the same workflow. It is not required for the
initial suite and must not turn into a CPU-backend task.

### Exit Gate

The user can run one command on the M3 Max to generate a complete reference
bundle, copy that bundle to the ROCm machine, and run one command that
automatically validates all mandatory ROCm cases against Metal.

## Phase 4: Enable Revised Laguna on ROCm

Reuse the generic ROCm operations already suitable for the revised model:

- Q8 attention projections and output matrices;
- the GLM router;
- Q4 routed-expert kernels;
- Q8 shared-expert kernels.

Update the Laguna engine checks in `ds4.c` to allow the ROCm backend for the
supported revised model. Connect the existing backend-neutral Laguna graph to
the new ROCm kernels.

Make prefill allocation dynamic:

1. Respect `--prefill-chunk`.
2. Default to 2048 or 4096 tokens on a 24 GiB device.
3. Reduce the default automatically when context, graph, and cache allocations
   cannot coexist.
4. Before allocating, fail with a detailed memory-budget report when no safe
   layout is possible.

### Exit Gate

The revised Laguna graph runs through the ROCm backend with a deliberately
constrained expert cache, and its kernel and layer traces pass the automated
Metal-reference suite.

## Phase 5: Add RAM-Backed Weight Offloading

Generalize the source side of the existing ROCm streaming cache:

```c
typedef enum {
    DS4_WEIGHT_SOURCE_RESIDENT,
    DS4_WEIGHT_SOURCE_RAM,
    DS4_WEIGHT_SOURCE_SSD,
} ds4_weight_source;
```

Expose RAM-backed operation as `--ram-offload`. Retain `--ssd-streaming` for
the existing direct file-backed mode. Internally, both options should select a
weight source for the same cache implementation.

For RAM mode:

1. Keep the GGUF mapping open for the lifetime of the model.
2. Prefault or page-touch the mapped model and use an appropriate `madvise`
   policy so its pages remain useful.
3. Copy requested ranges from the mmap into the existing small pinned staging
   pool.
4. Upload them with `hipMemcpyAsync` on the existing upload streams.
5. Do not pin or duplicate the entire 64-70 GiB model.
6. Do not use `O_DIRECT`, `pread`, or page-cache eviction in RAM mode.
7. Check available host memory before prefaulting. Preserve at least 16-24 GiB
   for the operating system, the process, staging, and runtime overhead.
8. If RAM mode was automatically selected and the memory guard fails, fall
   back to SSD mode. If explicitly selected, report the requirement and fail
   clearly.

For SSD mode, retain the current explicit read-worker and pinned-buffer path.

### Exit Gate

RAM and SSD modes produce identical logits and generated tokens under forced
cache misses, cache hits, and repeated eviction.

## Phase 6: Integrate Decode Streaming

Reuse the established asynchronous routed-expert sequence:

1. Run the router on the GPU.
2. Signal and read back selected expert IDs.
3. Start asynchronous RAM or SSD loads for missing experts.
4. Compute the shared expert while transfers are in flight.
5. Wait only for the required cache entries.
6. Dispatch the routed-expert kernel using the selected-address table.

Extract or generalize the existing GLM orchestration rather than maintaining a
second Laguna-specific loader implementation.

Add counters for:

- expert-cache hits, misses, and evictions;
- bytes copied from RAM or read from SSD;
- bytes uploaded to the GPU;
- time waiting for expert loads;
- overlap achieved by shared-expert execution;
- cache fragmentation and allocation failures.

### Exit Gate

Decode remains stable with tiny, normal, and nearly full cache budgets, and
cache misses do not change output.

## Phase 7: Implement Prefill Streaming

For the first correct implementation:

1. Load one complete Q4 routed layer at a time.
2. Allocate two approximately 1.27 GiB routed-layer device buffers.
3. Double-buffer the layer payload.
4. Overlap loading layer `N+1` with attention and shared-expert work for layer
   `N`.
5. Bound all allocations independently of prompt length.

After the full-layer implementation is stable, profile it. If routed-layer
traffic dominates, add Q4 selected-address batch kernels so prefill uploads
only the unique selected experts. The optimized path must cope with the large
unique-expert set that long prompt batches can produce.

### Exit Gate

Prefill and decode complete without OOM at 4K and 32K contexts, including
sliding-window wraparound, global-attention layers, and chunk boundaries.

## Phase 8: Optimize the 24 GiB Configuration

Profile:

- host-to-device bandwidth;
- bytes transferred per generated token;
- routed-expert cache hit rate;
- time stalled on missing weights;
- prefill layer-transfer overlap;
- cache fragmentation;
- prefill and decode tokens per second.

Tune:

- expert-cache capacity;
- upload-stream and read-worker counts;
- pinned staging-buffer count and size;
- prefetch distance;
- one versus two full-layer prefill slots;
- the automatic prefill-chunk choice.

Keep Q8 weights compressed initially. Disable or tightly budget optional
Q8-to-F16 dequantization caches because they can consume the VRAM needed by
routed experts.

Performance changes must not alter model output beyond the defined numerical
tolerance.

## Phase 9: Add Legacy Laguna Parity

After the revised model is correct and usable, implement the remaining legacy
requirements:

1. Q6_K matrix multiplication.
2. Mixed Q4/Q6 routed experts.
3. Legacy F16 attention-projection paths.
4. Legacy shared-expert combinations.
5. RAM and SSD streaming for the 70.01 GiB layout.

Legacy support should not delay the first revised-model ROCm release.

## Validation Matrix

Before declaring the backend complete, run:

1. The automated ROCm accuracy suite against artifacts generated by the Metal
   backend on the M3 Max.
2. All primitive, attention-layout, ring-wrap, layer-trace, and synthetic-graph
   cases listed in Phase 3.
3. RAM-offload output against SSD-streaming output on the ROCm machine.
4. Cache budgets of zero, tiny, normal, and near maximum.
5. Repeated cache eviction and reload.
6. Contexts at 4K and 32K on the full ROCm model.
7. Prefill chunks crossing sliding-window ring boundaries.
8. Global- and sliding-attention layers.
9. Session batching.
10. KV snapshot and restore.
11. Clean pre-allocation failure for impossible memory layouts.
12. Existing Metal Laguna regression tests on the M3 Max.
13. Existing ROCm GLM streaming regression tests.
14. CUDA compilation and regression on an available CUDA machine.

No validation item requires or permits implementing a CPU inference backend.

## Definition of Done

The first ROCm release is complete when:

- the revised 63.56 GiB Laguna model runs on the RX 7900 XTX;
- startup computes a safe allocation for the requested context;
- 128 GiB RAM-backed offloading is the recommended/default large-model mode;
- direct SSD streaming remains available as a fallback;
- both modes produce equivalent model output;
- the automated M3 Max Metal-reference suite passes on ROCm;
- 4K and 32K contexts run without VRAM exhaustion;
- cache and transfer metrics make stalls and memory use diagnosable;
- existing Metal, ROCm, and CUDA paths do not regress.

Expected usage should resemble:

```bash
make rocm-gfx1100

./ds4 --rocm --ram-offload --ctx 32768 MODEL.gguf

./ds4 --rocm --ssd-streaming --ctx 32768 MODEL.gguf
```
