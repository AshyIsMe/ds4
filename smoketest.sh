#!/usr/bin/env bash
# Laguna ROCm smoke test.
#
# Usage:
#   ./smoketest.sh            # Q4_K_M (default)
#   ./smoketest.sh q4         # Q4_K_M
#   ./smoketest.sh q2         # antirez mixed Q2_K / Q3_K
#   ./smoketest.sh path.gguf  # any Laguna GGUF
#
# Extra arguments are passed through to ds4, so the weight source can be
# overridden, e.g. ./smoketest.sh q2 --ssd-streaming
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

Q4_MODEL="${SCRIPT_DIR}/gguf/laguna-s-2.1-Q4_K_M.gguf"
Q2_MODEL="${SCRIPT_DIR}/gguf/laguna-s-2.1-RoutedQ2_K-Last27Q3_K.gguf"

MODEL="$Q4_MODEL"
if [ $# -gt 0 ]; then
    case "$1" in
        q4|Q4) MODEL="$Q4_MODEL"; shift ;;
        q2|Q2|q2q3) MODEL="$Q2_MODEL"; shift ;;
        -*) ;;
        *) MODEL="$1"; shift ;;
    esac
fi

if [ ! -f "$MODEL" ]; then
    echo "smoketest: model not found: $MODEL" >&2
    exit 1
fi

echo "smoketest: $(basename "$MODEL")" >&2

exec "${SCRIPT_DIR}/ds4" \
  --rocm \
  --ram-offload \
  --prefill-chunk 4096 \
  -m "$MODEL" \
  -c 32768 \
  -n 8 \
  -p 'Reply with exactly: Laguna ROCm smoke test passed.' \
  "$@"
