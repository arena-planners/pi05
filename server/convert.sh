#!/bin/bash
set -euo pipefail
planner=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
rev=215abfb217dbac7d5f1273282331b9b1866c0479
jax_ckpt=$planner/model/pi05_base

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
curl -fsSL -o "$scratch/convert.py" \
    "https://raw.githubusercontent.com/Physical-Intelligence/openpi/$rev/examples/convert_jax_model_to_pytorch.py"
JAX_PLATFORMS=cpu "$planner/setup/server/bin/python" "$scratch/convert.py" \
    --checkpoint_dir "$jax_ckpt" --config_name pi05_aloha --output_path "$SETUP_OUT"
rm -rf "$SETUP_OUT/assets"
cp -rL "$jax_ckpt/assets" "$SETUP_OUT/assets"
