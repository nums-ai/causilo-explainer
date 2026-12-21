set -euo pipefail
runtime=/opt/tabular-eval/runtime
python="$("$runtime/controller/bin/python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["tabarena"]["python"])' "$runtime/registry.json")"
tmp=$(mktemp -d)
export PYTHONPATH="$tmp/lib:$PWD/src:$PWD" UV_CACHE_DIR="$tmp/uv" HF_HOME="$tmp/hf" OPENML_CACHE_DIR="$tmp/openml" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export WEIGHTS=$(dirname "$(dirname "$(find -L /inputs/checkpoints/data -path '*/regressor/model.safetensors' -print -quit)")")
test -f "$WEIGHTS/classifier/model.safetensors"
uv pip install --python "$python" --target "$tmp/lib" --no-deps causilo==1.5.1 liac-arff==2.5.0
"$python" -c 'import torch,causilo,arff; print(torch.cuda.get_device_name())'
if [[ "$1" == holdout || "$1" == peer_external ]]; then
  "$python" -c "import pyarrow" || uv pip install --python "$python" --target "$tmp/lib" --no-deps pyarrow==21.0.0
fi
if [[ "$1" == peer_external ]]; then export PEER_EXTERNAL="${2:-default}"; set -- fast; fi
if [[ "$1" == ordered_peer ]]; then
  uv pip install --python "$python" --target "$tmp/lib" --no-deps catboost==1.2.8 graphviz==0.20.3 plotly==5.24.1 tenacity==9.1.2 six==1.17.0
  export ORDERED_PEER=1; exec "$python" -u -m experiments.imputation.tall_peer
fi
if [[ "$1" == tall_async ]]; then export ASYNC_LONG=1; set -- tall_warm; fi
if [[ "$1" == tall_warm ]]; then export TALL_FULL=1 FROZEN_PEER=tall_warm; set -- fast; fi
if [[ "$1" == frozen_matches ]]; then export FROZEN_MATCHES=1; set -- frozen_peer; fi
if [[ "$1" == frozen_block ]]; then export FROZEN_BLOCK=1; set -- frozen_peer; fi
if [[ "$1" == frozen_dropout ]]; then export FROZEN_DROPOUT=1; set -- frozen_peer; fi
if [[ "$1" == frozen_tall ]]; then export FROZEN_TALL=1 TALL_FULL=1; set -- frozen_peer; fi
if [[ "$1" == tall_full ]]; then export TALL_FULL=1; set -- tall_peer; fi
if [[ "$1" == tall_match ]]; then export TALL_MATCH=1; exec "$python" -u -m experiments.imputation.tall_peer; fi
if [[ "$1" == tall_repair ]]; then export TALL_REPAIR=1; set -- tall_peer; fi
if [[ "$1" == frozen_special ]]; then export FROZEN_SPECIAL=1; set -- frozen_consensus; fi
if [[ "$1" == frozen_consensus ]]; then export FROZEN_CONSENSUS=1; set -- frozen_peer; fi
if [[ "$1" == calendar_peer && "${2:-}" == --selection ]]; then export BATCH_SELECTION=1; fi
if [[ "$1" == calendar_peer && "${2:-}" == --warm ]]; then export DATE_WARM="$3"; fi
if [[ "$1" == calendar_peer || "$1" == frozen_peer || "$1" == tall_peer ]]; then export FROZEN_PEER="$1"; set -- fast; fi
if [[ "$1" == overlap && "${2:-}" == --matchtime ]]; then export IMPUTE_MATCHTIME=1; set -- overlap --isolated; fi
if [[ "$1" == overlap && "${2:-}" == --blocktime ]]; then export IMPUTE_BLOCKTIME=1; set -- overlap --isolated; fi
if [[ "$1" == overlap && "${2:-}" == --isolated ]]; then export IMPUTE_ISOLATED=1; set -- overlap --jointpool; fi
if [[ "$1" == overlap && "${2:-}" == --streams ]]; then export IMPUTE_STREAMS=1; set -- overlap --jointpool; fi
if [[ "$1" == overlap && ( "${2:-}" == --sparse || "${2:-}" == --jointpool ) ]]; then export SPARSE_WARM="$2"; set -- fast; fi
if [[ "$1" == latent_down && ( "${2:-}" == --companion || "${2:-}" == --dual || "${2:-}" == --sparse || "${2:-}" == --basis || "${2:-}" == --prior || "${2:-}" == --consensus || "${2:-}" == --em || "${2:-}" == --selection || "${2:-}" == --dropout || "${2:-}" == --arithmetic || "${2:-}" == --blockpeer || "${2:-}" == --second || "${2:-}" == --matches || "${2:-}" == --exclude || "${2:-}" == --complement || "${2:-}" == --leaf || "${2:-}" == --kernel || "${2:-}" == --readout || "${2:-}" == --marginal || "${2:-}" == --probit || "${2:-}" == --scale || "${2:-}" == --specialized ) ]]; then export COMPANION_DOWN="$2"; set -- fast; fi
if [[ "$1" == latent_open && ( "${2:-}" == --lean || "${2:-}" == --kernel || "${2:-}" == --normalized || "${2:-}" == --risk-cap || "${2:-}" == --cap64 || "${2:-}" == --envelope || "${2:-}" == --modules || "${2:-}" == --focused || "${2:-}" == --partition || "${2:-}" == --lift || "${2:-}" == --bands || "${2:-}" == --differences || "${2:-}" == --readout || "${2:-}" == --marginal || "${2:-}" == --probit ) ]]; then export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; fi
if [[ "$1" == latent_open ]]; then export LATENT_OPEN="${2:-none}"; set -- fast; fi
if [[ "$1" == stratify ]]; then export STRATIFY=1; set -- fast; fi
if [[ "$1" == confirm_rest || "$1" == confirm || "$1" == budget || "$1" == warm || "$1" == rq1 || "$1" == fast || "$1" == numeric || "$1" == tabimpute ]]; then
  export TABSIL_IMPUTE_DIR="$tmp/arff" XDG_CONFIG_HOME="$tmp/config"
  checkout() {
    git init -q "$tmp/$1"
    git -C "$tmp/$1" fetch -q --depth=1 "https://github.com/$2.git" "$3"
    git -C "$tmp/$1" checkout -q "$3"
  }
  if [[ "$1" == rq1 || "$1" == fast ]]; then checkout tabsil aiden-jeon/tabsil 0e9c3f2e032ebef3ef643ae9f52266cbb9183cf8; fi
  if [[ "$1" != fast ]]; then checkout tabular jacobf18/tabular d5039363df436b947ba8e4631bbd0488bb0d71d3; fi
  export PYTHONPATH="$PYTHONPATH:$tmp/tabsil/src:$tmp/tabsil/training/src:$tmp/tabular/mcpfn/src:$tmp/tabular/mcpfn/benchmark"
  uv pip install --python "$python" --target "$tmp/lib" --no-deps einops==0.8.2 xgboost-cpu==3.4.1 matplotlib==3.11.2 contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 kiwisolver==1.5.1 pillow==13.0.0 pyparsing==3.3.4
fi
if [[ "$1" == confirm_rest ]]; then
  "$python" -m experiments.imputation.numeric generate "$tmp/inputs" --full
  export IMPUTE_WARM_REPEATS=20
  exec "$python" -m experiments.imputation.numeric optimized "$tmp/inputs" --full --paired --skip-pilot
fi
if [[ "$1" == budget ]]; then
  "$python" -m experiments.imputation.numeric generate "$tmp/inputs" --full
  exec "$python" -m experiments.imputation.numeric budget "$tmp/inputs" --full
fi
if [[ "$1" == warm || "$1" == confirm ]]; then
  "$python" -m experiments.imputation.numeric generate "$tmp/inputs"
  export IMPUTE_WARM_REPEATS=20
  if [[ "$1" == confirm ]]; then exec "$python" -m experiments.imputation.numeric optimized "$tmp/inputs" --paired; fi
  exec "$python" -m experiments.imputation.numeric optimized "$tmp/inputs"
fi
if [[ "$1" == numeric || "$1" == tabimpute ]]; then
  "$python" -m experiments.imputation.numeric generate "$tmp/inputs" --full
  if [[ "$1" == numeric ]]; then "$python" -m experiments.imputation.numeric optimized "$tmp/inputs" --full; fi
  # Each external runtime has its own module search path and failure record.
  # Keep the historical encoder dependency and its Hub version private to this subprocess.
  export TABPFN_DISABLE_TELEMETRY=1
  echo torch >"$tmp/exclude"
  if uv pip install --python "$python" --target "$tmp/legacy" --excludes "$tmp/exclude" tabpfn==6.0.0 scikit-learn==1.7.2 pandas==2.3.3 huggingface-hub==1.33.0 tabpfn-common-utils==0.2.23 &&
     PYTHONPATH="$tmp/legacy:$PYTHONPATH" "$python" -m experiments.imputation.numeric tabimpute "$tmp/inputs" --full --source "$tmp/tabular"; then
    echo "TabImpute replay finished"
  else
    echo tabimpute >>"$RESULT_DIR/errors.txt"
    if [[ "$1" == tabimpute ]]; then exit 1; fi
  fi
  if [[ "$1" == tabimpute ]]; then exit 0; fi
  if checkout plus jacobf18/tabular 2cf54ac47dbcc1154b35e875b527ed0c42a9f416; then
    PYTHONPATH="$tmp/plus/mcpfn/src:$PYTHONPATH" "$python" -m experiments.imputation.numeric matrixformer_plus "$tmp/inputs" --full --source "$tmp/plus" || echo matrixformer_plus >>"$RESULT_DIR/errors.txt"
  else
    echo plus-source >>"$RESULT_DIR/errors.txt"
  fi
  exit 0
fi
if [[ "$1" == wide_peer || ( "$1" == bounded_eval && "${3:-}" == --boost ) || ( "$1" == latent_down && "${2:-}" == --bag ) ]]; then uv pip install --python "$python" --target "$tmp/lib" --no-deps xgboost-cpu==3.4.1; fi
if [[ "$1" == mixed_boost || "$1" == mixed_dense ]]; then uv pip install --python "$python" --target "$tmp/lib" --no-deps xgboost-cpu==3.4.1; export IMPUTE_JOINT="$1"; set -- joint; fi
if [[ "$1" == conditional || "$1" == neighborhood || "$1" == compact || "$1" == denoise || "$1" == association || "$1" == selective || "$1" == tuned || "$1" == reciprocal || "$1" == propagate || "$1" == interaction ]]; then export IMPUTE_JOINT="$1"; set -- joint; fi
if [[ -n "${STRATIFY:-}" ]]; then set -- stratify; fi
if [[ -n "${LATENT_OPEN:-}" ]]; then set -- latent_open "$LATENT_OPEN"; fi
if [[ -n "${COMPANION_DOWN:-}" ]]; then set -- latent_down "$COMPANION_DOWN"; fi
if [[ -n "${SPARSE_WARM:-}" ]]; then set -- overlap "$SPARSE_WARM"; fi
if [[ -n "${FROZEN_PEER:-}" ]]; then set -- "$FROZEN_PEER"; fi
if [[ -n "${PEER_EXTERNAL:-}" ]]; then set -- peer_external "$PEER_EXTERNAL"; fi
exec "$python" -u -m experiments.imputation."$1" "${@:2}"
