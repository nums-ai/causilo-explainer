#!/bin/bash
set -euo pipefail
case "$1" in
 J0) limit=600 ;;
 J1|A|B|MSS|EXT|CONF|MATCH|SINGLE|HYBRID) limit=1200 ;;
 *) exit 2 ;;
esac
if [[ ${2:-} == full ]]; then limit=7200; fi
if [[ "$1" == MSS ]]; then limit=10800; fi
if [[ ! ${CAUSAL_TIMEOUT:-} ]]; then
 export CAUSAL_TIMEOUT=1
 exec timeout -k 10 "$limit" bash "$0" "$@"
fi
export RESULT_DIR="${RESULT_DIR:-/results}"
mkdir -p "$RESULT_DIR"
runtime=/opt/tabular-eval/runtime
python="$("$runtime/controller/bin/python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["tabarena"]["python"])' "$runtime/registry.json")"
export PYTHONPATH="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_CACHE=/inputs/checkpoints/data/hub HF_HUB_OFFLINE=1
uv pip install --python "$python" --target "$PYTHONPATH" --no-deps . causilo==1.5.1 causal-learn==0.1.4.3
if [[ "$1" == MATCH || "$1" == SINGLE ]]; then
 export TABPFN_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_TELEMETRY=1
 uv pip install --python "$python" --target "$PYTHONPATH" --no-deps tabpfn==8.0.0 tabpfn-common-utils==0.2.13 einops==0.8.1 eval-type-backport==0.2.2 lightgbm==4.6.0
 uv pip install --python "$python" --target "$PYTHONPATH" "posthog==6.7.0" "pydantic-settings==2.10.1" "platformdirs>=4"
fi
if [[ "$1" == J0 || "$1" == MSS ]]; then
 uv pip install --python "$python" --target "$PYTHONPATH" 'pytest==8.4.2'
 "$python" -m pytest -q > "$RESULT_DIR/tests.log" || { tail -60 "$RESULT_DIR/tests.log"; exit 1; }
fi
exec "$python" benchmarks/run.py --output "$RESULT_DIR/$1.json" benchmarks/causal/benchmark.py "$@"
