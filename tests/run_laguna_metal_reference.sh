#!/bin/sh
set -eu

out_dir=${1:-out/laguna-metal-reference}
mkdir -p "$out_dir"

make tests/test_laguna_accuracy
exec ./tests/test_laguna_accuracy --reference "$out_dir"
