set -euo pipefail
runtime=/opt/tabular-eval/runtime
python="$("$runtime/controller/bin/python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["tabarena"]["python"])' "$runtime/registry.json")"
tmp=$(mktemp -d)
export PYTHONPATH="$tmp/lib:$PWD/src:$PWD" UV_CACHE_DIR="$tmp/uv" HF_HOME="$tmp/hf" OPENML_CACHE_DIR="$tmp/openml" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export WEIGHTS=$(dirname "$(dirname "$(find -L /inputs/checkpoints/data -path '*/regressor/model.safetensors' -print -quit)")")
test -f "$WEIGHTS/classifier/model.safetensors"
uv pip install --python "$python" --target "$tmp/lib" --no-deps causilo==1.5.1 liac-arff==2.5.0
"$python" -c 'import torch,causilo,arff; print(torch.cuda.get_device_name())'
exec "$python" -u -m experiments.imputation."$1"
