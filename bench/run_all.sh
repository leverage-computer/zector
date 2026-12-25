#!/usr/bin/env bash
# Run the full benchmark suite strictly sequentially (Linux & macOS).
# Guardrails: load-average gate before each run (also enforced inside each runner).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=bench/.venv/bin/python
DATASETS=(
  bench/datasets/nytimes-256-angular.hdf5
  bench/datasets/glove-100-angular.hdf5
  bench/datasets/sift-128-euclidean.hdf5
  bench/datasets/dbpedia-openai-1536-angular.hdf5
)
ENGINES=(zector hnswlib usearch faiss scann qsgngt)
EFS="${EFS:-32,64,96,128,192,256,384,512}"
BUILD_THREADS="${BUILD_THREADS:-8}"
QUERIES="${QUERIES:-0}"

wait_for_quiet() {
  while true; do
    load=$($PY -c "import os; print(f'{os.getloadavg()[0]:.2f}')")
    ok=$($PY -c "print(1 if float('$load') < 8.0 else 0)")
    [ "$ok" = "1" ] && break
    echo "Load average $load too high; waiting 15s..."
    sleep 15
  done
}

# Ensure the zector shared lib is current
zig build shared -Doptimize=ReleaseFast

for ds in "${DATASETS[@]}"; do
  [ -f "$ds" ] || continue
  for eng in "${ENGINES[@]}"; do
    wait_for_quiet
    echo ""
    echo "=== $eng on $(basename "$ds") ==="
    $PY "bench/bench_${eng}.py" --dataset "$ds" --queries "$QUERIES" --efs "$EFS" --build-threads "$BUILD_THREADS"
  done
  for mode in hnsw_sq8 ivfpqfs; do
    wait_for_quiet
    echo ""
    echo "=== faiss ($mode) on $(basename "$ds") ==="
    extra_args=()
    if [ "$mode" = "ivfpqfs" ]; then
      extra_args=(--k-factor 20)
    fi
    $PY bench/bench_faiss_quant.py --mode "$mode" "${extra_args[@]}" --dataset "$ds" --queries "$QUERIES" --efs "$EFS" --build-threads "$BUILD_THREADS"
  done
done

echo ""
echo "=== REPORT ==="
$PY bench/report.py
