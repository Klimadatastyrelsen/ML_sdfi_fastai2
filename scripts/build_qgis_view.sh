#!/usr/bin/env bash
# Run ML_sdfi_fastai2.utils.build_qgis_view from a clone of this repo on any
# Linux/WSL machine, without activating an environment or installing the repo.
#
# Finds a Python that has the GDAL bindings and whose environment also has the
# GDAL command line tools: first the active environment, then $GDAL_ENV, then
# common conda environments. All arguments are passed on to the tool.
#
#   bash scripts/build_qgis_view.sh --config configs/example_configs/train_example_dataset.ini
#   GDAL_ENV=~/miniforge3/envs/ML_sdfi bash scripts/build_qgis_view.sh --list ... --source ...
#
# See docs/inspect_dataset_in_qgis.md.

set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

has_gdal () {
  local bin=$1
  [ -x "$bin/python" ] && [ -x "$bin/gdalbuildvrt" ] && [ -x "$bin/gdaladdo" ] \
    && [ -x "$bin/gdal_translate" ] && [ -x "$bin/gdaltindex" ] \
    && "$bin/python" -c "from osgeo import gdal" >/dev/null 2>&1
}

BIN=""
for candidate in \
    "$(dirname "$(command -v python 2>/dev/null || echo /nonexistent/python)")" \
    "${GDAL_ENV:+$GDAL_ENV/bin}" \
    "$HOME/miniforge3/envs/ML_sdfi/bin" \
    "$HOME/miniconda3/envs/ML_sdfi/bin" \
    "$HOME/anaconda3/envs/ML_sdfi/bin" \
    "$HOME"/miniforge3/envs/*/bin \
    "$HOME"/miniconda3/envs/*/bin
do
  if [ -n "$candidate" ] && has_gdal "$candidate"; then
    BIN=$candidate
    break
  fi
done
if [ -z "$BIN" ]; then
  echo "No environment with Python GDAL bindings and GDAL command line tools found." >&2
  echo "Create one from environment.yml, or set GDAL_ENV=/path/to/env." >&2
  exit 1
fi

# conda GDAL finds proj.db and its data files through these variables;
# conda activate sets them, a plain PATH prepend does not.
PREFIX=$(cd "$BIN/.." && pwd)
if [ -f "$PREFIX/share/proj/proj.db" ]; then
  export PROJ_DATA="$PREFIX/share/proj" PROJ_LIB="$PREFIX/share/proj"
fi
if [ -d "$PREFIX/share/gdal" ]; then
  export GDAL_DATA="$PREFIX/share/gdal"
fi

export PATH="$BIN:$PATH"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "Using $BIN ($("$BIN/gdalinfo" --version))"
exec "$BIN/python" -m ML_sdfi_fastai2.utils.build_qgis_view "$@"
