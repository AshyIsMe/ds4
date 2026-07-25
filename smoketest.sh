#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec "${SCRIPT_DIR}/ds4" \
  --rocm \
  --ram-offload \
  --prefill-chunk 4096 \
  -m "${SCRIPT_DIR}/gguf/laguna-s-2.1-Q4_K_M.gguf" \
  -c 32768 \
  -n 8 \
  -p 'Reply with exactly: Laguna ROCm smoke test passed.'
