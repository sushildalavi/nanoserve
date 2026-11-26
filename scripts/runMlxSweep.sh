#!/usr/bin/env bash
# serial fp16 and int4 runs on the MLX backend. appends to
# results/ablations.csv. the backend sends the raw prompt without a chat
# template, so these rows are not comparable with the pytorch rows (see
# docs/benchmarks.md).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

N=${N:-30}
MAX_NEW=${MAX_NEW:-64}
PY=${PY:-.venv/bin/python}

run() {
  echo "==> $*"
  $PY -m nanoserve.cli baseline mlx "$@"
}

run --quant-mode fp16 \
    --workload closed-loop --concurrency 1 \
    --num-requests "$N" --max-new-tokens "$MAX_NEW"

run --quant-mode int4 \
    --workload closed-loop --concurrency 1 \
    --num-requests "$N" --max-new-tokens "$MAX_NEW"

echo "done. see results/ablations.csv"
