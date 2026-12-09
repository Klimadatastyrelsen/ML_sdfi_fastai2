# Inspecting a training dataset in QGIS

A training dataset is thousands of small tiles (1000 x 1000 px at 0.1 m) per
datasource. Loading them one by one in QGIS is not practical.
`ML_sdfi_fastai2.utils.build_qgis_view` turns them into a few layers that open
smoothly at any zoom level, from Linux and from Windows.

## What you get

For every datasource (rgb, cir, OrtoRGB, OrtoCIR, DSM, DTM, labels, ...) in the
output folder (default `<dataset root>/qgis_view/`):

| Output | Purpose |
|--------|---------|
| `<name>.vrt` | One mosaic of all tiles listed in `all.txt`. Source paths are relative to the VRT, so it opens via `/mnt/T/...` and `T:\...` alike. |
| `<name>.vrt.ovr` | Overviews of the whole mosaic at 1/32 resolution (3.2 m/px) and coarser. Serves zoomed-out views from one file. |
| `<tile>.tif.ovr` | One overview file next to every tile. Serves zoomed-in views. Training ignores these files. |
| `tileindex.shp` | One polygon per tile with its file name (attribute `name`). Use it to find tiles and to see where the dataset is. |

| Zoom level | Read from |
|------------|-----------|
| coarser than ~3 m/px | `<name>.vrt.ovr` (one file) |
| ~0.2 to 3 m/px | the per-tile `.ovr` of every visible tile |
| full resolution | the tiles |

## Quick start

From the repo root, with the conda environment active (it provides GDAL and its
Python bindings):

```sh
# Everything taken from a training config: datatypes, all.txt, image and label folders
python -m ML_sdfi_fastai2.utils.build_qgis_view \
    --config configs/example_configs/train_example_dataset.ini
```

Relative paths in the config are relative to the current directory, as for
`train.py`. The label folder (`path_to_labels`) is added as a categorical source
named `labels`; skip it with `--no-labels`.

Any other dataset, without a config:

```sh
python -m ML_sdfi_fastai2.utils.build_qgis_view \
    --list /data/mydataset/data/all.txt \
    --source rgb=/data/mydataset/data/splitted/rgb \
    --source DSM=/data/mydataset/data/splitted/DSM \
    --source labels=/data/mydataset/labels/splitted_labels:categorical \
    --out-dir /data/mydataset/qgis_view
```

`--source NAME=FOLDER[:KIND]`: `KIND` is `image` (default) or `categorical`.
Categorical sources (labels, masks) use nearest-neighbour resampling, so
overviews contain real class IDs only, and class 0 is nodata (transparent).

## Options

| Option | Meaning |
|--------|---------|
| `--steps index,vrt,tile-ovr,vrt-ovr,verify` | Steps to run (default: all). |
| `--datatypes rgb,DSM,labels` | Only these sources, e.g. to skip cir. |
| `--out-dir DIR` | Output folder (default: two levels above `all.txt`, plus `qgis_view`). |
| `--suffix _20261208` | Appended to output names: `rgb_20261208.vrt`. |
| `--epsg 25832` | CRS written to the VRTs and the tileindex. |
| `--jobs 8` | Parallel workers for the per-tile overviews. |
| `--force` | Redo the selected steps even if their outputs exist. |

Every step can be re-run safely. Finished outputs are skipped. A VRT that
contains every tile but has absolute source paths is rewritten in place. A VRT
that does not contain exactly the tiles in `all.txt` is rebuilt (and its
`.vrt.ovr` removed).

### Large datasets: usable VRTs first, overviews later

The overview steps read every tile and take hours on a NAS. Build and check the
VRTs first, look at them in QGIS zoomed in, then run the overviews:

```sh
python -m ML_sdfi_fastai2.utils.build_qgis_view --config my.ini --steps index,vrt,verify
python -m ML_sdfi_fastai2.utils.build_qgis_view --config my.ini --steps tile-ovr,vrt-ovr,verify
```

Do not have a VRT open in QGIS while it is being built (see pitfalls).

## Running on another machine

The tool only needs Python, the GDAL command line tools and the GDAL Python
bindings (`osgeo`), all from `environment.yml`. On a machine with a clone of
this repo but no activated environment:

```sh
bash scripts/build_qgis_view.sh --config configs/example_configs/train_example_dataset.ini
```

The wrapper finds an environment that has GDAL (the active one, `$GDAL_ENV`, or
a conda environment under `~/miniforge3` / `~/miniconda3`), sets `PROJ_DATA` and
`GDAL_DATA`, and runs the tool from the clone without installing it. On Windows
use WSL, or run `python -m ...` in an Anaconda prompt with the environment
active.

The output can be built on Linux and opened on Windows: paths inside the VRTs
are relative, so it only matters that the dataset folder is the same share.

## Verify

The `verify` step (part of the default run) prints one report per VRT and exits
with an error if something is wrong:

- number of sources = tiles in `all.txt` x bands, and the same tile names
- no absolute source paths, every referenced file exists
- per-tile `.ovr` and VRT `.ovr` present (required when those steps ran)
- the CRS names found in a sample of tiles
- one grid-aligned tile compared pixel by pixel with the same window in the VRT

Run only the checks, without writing anything:

```sh
python -m ML_sdfi_fastai2.utils.build_qgis_view --config my.ini --steps verify
```

The tool itself is tested on the example dataset of
`multi_channel_dataset_creation` with `python verify_qgis_view.py` from the repo
root.

## QGIS tips

- Open the VRTs only after the build has finished, then add the layers again
  after new overviews were built: QGIS looks for overviews when a layer is added.
- RGB/CIR symbology: set min/max to a fixed 0 to 255, or statistics extent
  "Whole raster" with accuracy "Estimate". The "Updated canvas" stretch
  recomputes statistics on every pan and is very slow on a mosaic like this.
- Empty areas between tiles are 0. Set 0 as an additional no-data value under
  Layer Properties > Transparency for the image layers (labels already use 0 as
  no-data).
- Labels: use "Paletted/Unique values" with one colour per class from the
  dataset's codes file (line n in `codes.txt` is class n).
- Settings > Options > System > Environment, then restart QGIS:
  - `GDAL_MAX_DATASET_POOL_SIZE=500`: a VRT keeps at most 100 tiles open by
    default and otherwise reopens files over the network all the time
  - `GDAL_CACHEMAX=2048`
- Use the tileindex to jump to an area, then zoom in. The intermediate zoom
  range (roughly 0.2 to 3 m/px over a large area) reads hundreds of tile
  overviews and stays the slowest on a network share.

## Pitfalls this tool handles

| Problem | Symptom | What the tool does |
|---------|---------|--------------------|
| Absolute source paths | VRT built on Linux shows a large square with lines or nothing on Windows, because `/mnt/T/...` does not exist there | Writes paths relative to the VRT; rewrites existing absolute paths |
| Tiles with differently named but equivalent CRS (e.g. `ETRS89 / UTM zone 32N` and `ETRS_1989_UTM_Zone_32N`, both `LOCAL_CS` without EPSG code) | `gdalbuildvrt` prints "does not support heterogeneous projection ... Skipping" and the VRT silently lacks tiles | `-allow_projection_difference`, `-a_srs EPSG:<epsg>`, and `verify` checks the tile count |
| `gdaladdo` on a large sparse VRT | Runs for hours at 100% CPU: it computes the first level from full resolution, i.e. every empty 0.1 m pixel | Builds the VRT overview as a 1/32 `gdal_translate` copy (reading each tile through its own `.ovr`) with internal overviews, and uses that file as `<name>.vrt.ovr` |
| Averaged labels | Overviews show class IDs that do not exist | Nearest-neighbour for categorical sources |
| QGIS writes into a writable VRT | Band statistics end up inside the `.vrt` when QGIS computes them | Harmless, but avoid opening a VRT while it is being built |

## Runtimes and disk use (BEF dataset, 23,338 tiles on a NAS)

| Step | Time |
|------|------|
| `vrt` (per datasource) | 20 to 30 min |
| `verify` (5 datasources) | about 1 min |
| `tile-ovr`, `vrt-ovr` | hours for the whole dataset; not timed precisely |

The example dataset (16 tiles, 7 datasources) runs all steps in a few seconds.

Per-tile `.ovr` files take about a quarter of the tile size. The VRT `.ovr`
files are small because empty areas compress to almost nothing.

## Troubleshooting

- `gdalbuildvrt does not support -allow_projection_difference`: GDAL is too old
  or not the conda one; use the environment from `environment.yml`.
- `proj.db ... DATABASE.LAYOUT.VERSION.MINOR` warnings: `PROJ_DATA` points to a
  different PROJ installation than the GDAL in use. Use the wrapper script, or
  activate the environment instead of only putting it on `PATH`.
- `N tiles from the list are missing in <folder>`: `all.txt` names tiles that
  are not in that datasource folder. Fix the dataset, or drop that datasource
  with `--datatypes`.
- A layer looks right zoomed in but is slow zoomed out: the VRT has no
  `.vrt.ovr` yet; run `--steps vrt-ovr` and add the layer again.
