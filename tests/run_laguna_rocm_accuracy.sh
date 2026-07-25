#!/bin/sh
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 REFERENCE_DIR [OUTPUT_DIR]" >&2
    exit 2
fi

reference_dir=$1
output_dir=${2:-out/laguna-rocm-results}

if [ ! -f "$reference_dir/manifest.json" ]; then
    echo "missing Laguna reference manifest: $reference_dir/manifest.json" >&2
    exit 2
fi

mkdir -p "$output_dir"
make -B ROCM_ARCH="${ROCM_ARCH:-gfx1100}" tests/test_laguna_accuracy
exec ./tests/test_laguna_accuracy \
    --compare "$reference_dir" "$output_dir"
