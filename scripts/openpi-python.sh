#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "$0")/.." && pwd)
source_root=${OPENPI_ROOT:-$project/upstream}
python=${OPENPI_PYTHON:-$source_root/.venv/bin/python}
overlay=$(mktemp -d)
trap 'rm -rf -- "$overlay"' EXIT
transformers=$("$python" -c 'from pathlib import Path; import transformers; assert transformers.__version__ == "4.53.2"; print(Path(transformers.__file__).parent)')
cp -R -- "$transformers" "$overlay/transformers"
cp -R -- "$source_root/src/openpi/models_pytorch/transformers_replace/." "$overlay/transformers/"
export PYTHONPATH="$overlay:$source_root/src:$source_root/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}
"$python" "$@"
