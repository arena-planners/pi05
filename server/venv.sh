#!/bin/bash
set -euo pipefail
server=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=$SETUP_OUT/bin/python

export UV_LINK_MODE=hardlink UV_PROJECT_ENVIRONMENT=$SETUP_OUT
uv venv --relocatable --python 3.11 "$SETUP_OUT"
uv sync --project "$server" --locked

transformers=$("$python" -c "import pathlib, transformers; print(pathlib.Path(transformers.__file__).parent)")
openpi=$("$python" -c "import pathlib, openpi; print(pathlib.Path(openpi.__file__).parent)")
cp -r --remove-destination "$openpi/models_pytorch/transformers_replace/." "$transformers/"
