#!/bin/sh
# Execute sequentially to bound peak unified memory. Reuses only verified M6 caches.
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONPATH=src PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p data/m6_cache/logs
for method in SpaMosaic MEFISTO scVI MISO; do
    env_name=$(printf %s "$method" | tr '[:upper:]' '[:lower:]')
    ".venv/m2/$env_name/bin/python" -u scripts/m6_official.py "$method" "$@" \
        >> "data/m6_cache/logs/$method.log" 2>&1 || {
            tail -40 "data/m6_cache/logs/$method.log"
            exit 1
        }
    echo "Verified $method"
done
