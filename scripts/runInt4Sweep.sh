#!/usr/bin/env bash
# int4 weight-only sweep on the pytorch engine: one serial closed-loop run,
# then fcfs and synchronized admission under poisson arrivals. appends to
# results/ablations.csv.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

N=${N:-30}
MAX_NEW=${MAX_NEW:-64}
PY=${PY:-.venv/bin/python}

run() {
  echo "==> $*"
  $PY -m nanoserve.cli baseline nanoserve "$@"
}

# serial baseline.
run --batching-mode serial --max-batch-size 1 --quant-mode int4 \
    --workload closed-loop --rate 2.0 \
    --concurrency 1 --num-requests "$N" --max-new-tokens "$MAX_NEW"

# continuous c=4, fcfs vs synchronized.
run --batching-mode continuous --max-batch-size 4 --quant-mode int4 \
    --admission-policy fcfs \
    --workload poisson --rate 2.0 \
    --concurrency 4 --num-requests "$N" --max-new-tokens "$MAX_NEW"

run --batching-mode continuous --max-batch-size 4 --quant-mode int4 \
    --admission-policy synchronized \
    --workload poisson --rate 2.0 \
    --concurrency 4 --num-requests "$N" --max-new-tokens "$MAX_NEW"

echo "done. see results/ablations.csv"
