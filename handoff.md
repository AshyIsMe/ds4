# ROCm Laguna Backend Handoff

## Current State

- Branch: `laguna-s2.1`
- Starting commit: `7e3dbef`
- Target GPU: Radeon RX 7900 XTX, 24 GiB VRAM (`gfx1100`)
- Host memory: 128 GiB DDR
- ROCm toolchain used for the successful build: HIP 7.2.53211 / AMD clang
  22.0.0
- The work is present as uncommitted changes. Preserve the existing working
  tree.

The current Laguna Q8/Q4 recipe now has a ROCm backend with bounded routed
expert caching and two weight-source modes:

- `--ram-offload`: prefault the GGUF mapping into host RAM and page routed
  weights through the GPU cache.
- `--ssd-streaming`: leave routed weights SSD-backed and load them on demand.

There is no CPU backend, and implementing one is not part of this work. Metal
is the reference implementation used for accuracy comparisons.

## Implemented Work

- Added the `rocm-gfx1100` and `rocm-rdna3` build targets.
- Added Laguna ROCm graph wiring and HIP implementations for the revised Q8/Q4
  model, including attention, RoPE, KV handling, routed experts, shared
  experts, and output operations.
- Added a VRAM-bounded routed-expert cache shared by RAM offload and SSD
  streaming.
- Added explicit `--ram-offload` CLI handling across the CLI, agent, server,
  benchmark, and evaluation executables.
- Added host-memory prefaulting, source-mode validation, VRAM budget checks,
  cache diagnostics, and ROCm startup error reporting.
- Added configurable Laguna prefill chunk support suitable for a 24 GiB
  discrete GPU.
- Added a Metal-to-ROCm primitive accuracy harness and runner scripts.
- Updated `README.md` with Laguna ROCm build, execution, streaming, and
  accuracy-test instructions.
- Added `Plan_ROCM.md`, which records the architecture, memory budget,
  validation matrix, completed first implementation, and follow-up work.

The main new implementation file is `rocm/ds4_rocm_laguna.cuh`. Related
integration changes are in `ds4.c`, `ds4_rocm.cu`,
`rocm/ds4_rocm_runtime.cuh`, the command frontends, and the `Makefile`.

## Model

The official pinned Laguna Q4 model has been downloaded:

```text
gguf/laguna-s-2.1-Q4_K_M.gguf
68,248,759,648 bytes (63.56 GiB)
```

Its header was verified as `GGUF`. The convenience symlink is:

```text
ds4flash.gguf -> /home/aaron/codebases/ds4/gguf/laguna-s-2.1-Q4_K_M.gguf
```

The model is downloaded by:

```bash
./download_model.sh laguna-q4
```

## Build and Smoke Test

The RDNA3 build completed successfully:

```bash
make -j2 rocm-gfx1100
```

This produced `ds4`, `ds4-agent`, `ds4-bench`, `ds4-eval`, and `ds4-server`.

An executable smoke-test wrapper is available:

```bash
./smoketest.sh
```

It runs:

```bash
./ds4 --rocm --ram-offload \
  --prefill-chunk 4096 \
  -m gguf/laguna-s-2.1-Q4_K_M.gguf \
  -c 32768 \
  -n 8 \
  -p 'Reply with exactly: Laguna ROCm smoke test passed.'
```

The smoke test was attempted in the Codex execution environment. It
successfully mapped and prefaulted all 63.56 GiB in 7.6 seconds, but that
environment does not expose `/dev/kfd` or `/dev/dri`, so execution stopped at
GPU initialization:

```text
ds4: ROCm RAM offload: prefaulting 63.56 GiB GGUF mapping
ds4: warmed tensor pages in 7.600s
ds4: ROCm set device failed: no ROCm-capable device is detected
ds4: rocm backend unavailable; aborting startup
```

The captured output is `/tmp/ds4-laguna-rocm-smoke.log`. Run
`./smoketest.sh` from a normal host terminal with access to the 7900 XTX to
complete the hardware smoke test.

Before running, device visibility can be confirmed with:

```bash
rocminfo
ls -l /dev/kfd /dev/dri
```

## Accuracy Tests

The automated accuracy workflow uses the Metal backend as the reference.

On the 64 GiB M3 Max MacBook Pro:

```bash
make test-laguna-metal-reference
```

Copy `out/laguna-metal-reference` to the ROCm machine. Then run:

```bash
make test-laguna-rocm-accuracy \
  DS4_LAGUNA_REFERENCE_DIR=out/laguna-metal-reference
```

The underlying scripts and test data are:

- `tests/run_laguna_metal_reference.sh`
- `tests/run_laguna_rocm_accuracy.sh`
- `tests/test_laguna_accuracy.c`
- `tests/test-vectors/laguna/`

The Metal reference generation and the ROCm comparison still require their
respective physical machines.

## Hardware Run (completed)

`./smoketest.sh` now passes on the RX 7900 XTX and the model generates coherent
text. Two defects had to be fixed first; both are described in the
"Implementation Status" section of `Plan_ROCM.md`:

1. Prefill died with an illegal memory access on the first MoE layer because
   the Laguna routed-MoE wrapper shared the `cuda_tmp_alloc` slab with the
   sorted-pair/expert-tile metadata. Fixed with a dedicated
   `cuda_moe_tmp_alloc()` slab.
2. Decode produced NaN on the first routed layer because the selected-expert
   load could finish and compact after `routed_moe_launch()` had already taken
   its upload-ready wait. Fixed by re-ordering stream 0 behind the upload
   stream inside `cuda_stream_selected_finish_pending_missing()`.

Phase 6 (decode streaming) had never been wired up for Laguna and is now
implemented: the router result is read back per layer, the missing experts are
loaded asynchronously, the Q8 shared expert runs while those transfers are in
flight, and the routed dispatch waits only on the entries it needs. Set
`DS4_LAGUNA_NO_MOE_OVERLAP=1` to disable the overlap when bisecting.

Measured: ~8 tok/s prefill, ~4 tok/s generation at `-c 32768`. The overlap is
worth roughly 3% today because expert transfers dominate the shared expert
(`DS4_ROCM_STREAM_CACHE_STATS=1` reports the in-flight/stalled/overlapped
split).

Verified equivalence, all bit-identical greedy output with `--temp 0`:
`--ram-offload` vs `--ssd-streaming`, and expert-cache budgets of 16 and 256
against the default. The non-ROCm build still compiles (`make cpu`); the new
decode path is confined to `DS4_ROCM_BUILD` so Metal and CUDA are untouched.

## Q2_K/Q3_K routed experts (completed)

ROCm now runs antirez's `laguna-s-2.1-RoutedQ2_K-Last27Q3_K.gguf` (44.95 GiB,
routed layers 1-20 Q2_K and 21-47 Q3_K). This needed:

- `cuda_block_q3_K` plus `dev_dot_q3_K_q8_K_block`. A Q3_K block is 110 bytes,
  so it is only 2-byte aligned and cannot use the 32-bit loads the Q2_K/Q4_K
  helpers rely on; the scale bytes are assembled by hand.
- A `q3k_path` in `routed_moe_build_plan` and three kernels (gate/up, down,
  and the single-token down sum). Q3_K has no sorted or expert-tile variants
  yet, so it always takes the one-block-per-pair route.
- Per-layer routed expert sizes. A mixed model previously reported 30.18 GiB
  of "non-routed" weights, because every layer whose experts were off the slab
  size class was mapped resident rather than streamed. ROCm's expert cache
  already supports dedicated per-expert allocations, so those layers are now
  streamed, and cache budgeting sizes from the widest expert.
- The ROCm startup gate accepts Q2_K/Q3_K routed experts instead of only Q4_K.

Validated on the RX 7900 XTX: 10.15 tok/s prefill, 5.15 tok/s generation, and
a 64% expert-cache hit rate with no allocation failures. `--ram-offload` and
`--ssd-streaming` are bit-identical, and the greedy continuation matches the
Q4_K_M model for all 24 compared tokens. The Q3_K dequantization was also
cross-checked offline against the Q4_K quantization of the same weights
(correlation 0.989, 14.5% relative error, as expected for 3-bit vs 4-bit).

## Remaining Work

1. Generate the Metal reference artifacts on the M3 Max and run the ROCm
   accuracy comparison on the 7900 XTX. This is the one outstanding
   correctness gate.
2. Test longer prompts and larger contexts, watching the routed-expert cache
   hit rate and peak VRAM. Only a 54-token prompt has been exercised.
3. Tune cache size, prefetch distance, and prefill chunk size against measured
   7900 XTX behaviour. The default budget currently shows a ~44% expert-cache
   hit rate.
4. Legacy Laguna F16/Q6 support and deeper performance tuning remain follow-up
   work; the current implementation targets the revised Q8/Q4 recipe.

The backend is hardware-validated for prefill and decode on the revised Q8/Q4
recipe. It is not yet validated against the Metal reference, so do not claim
numerical parity with Metal until item 1 passes.
