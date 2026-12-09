#!/usr/bin/env python3
"""
Build a QGIS-friendly view of a tiled training dataset.

For every datasource (rgb, DSM, labels, ...) the tiles listed in all.txt are
combined into one VRT. Source paths in the VRT are relative to the VRT, so the
same files open from Linux (/mnt/T/...) and from Windows (T:\\...). Two kinds
of overviews make QGIS render smoothly:

  tile-ovr  one external .ovr per tile; serves the zoomed-in views
  vrt-ovr   one .ovr per VRT at 1/32 resolution and coarser; serves the
            zoomed-out views, so QGIS reads one file instead of every tile

A tileindex shapefile (one polygon per tile, attribute "name") shows where the
tiles are. Every step is idempotent: finished outputs are skipped, a complete
VRT with absolute paths is rewritten in place, an incomplete one is rebuilt.

See docs/inspect_dataset_in_qgis.md.

Examples:
  # Datatypes, all.txt, image and label folders taken from a training config
  python -m ML_sdfi_fastai2.utils.build_qgis_view \\
      --config configs/example_configs/train_example_dataset.ini

  # Explicit sources
  python -m ML_sdfi_fastai2.utils.build_qgis_view \\
      --list /data/all.txt \\
      --source rgb=/data/splitted/rgb \\
      --source labels=/data/labels/splitted_labels:categorical \\
      --out-dir /data/qgis_view

  # Usable VRTs first, the slow overview steps later
  ... --steps index,vrt,verify
  ... --steps tile-ovr,vrt-ovr,verify
"""

import argparse
import configparser
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

STEPS = ["index", "vrt", "tile-ovr", "vrt-ovr", "verify"]
KINDS = ("image", "categorical")
GDAL_TOOLS = ("gdalbuildvrt", "gdaladdo", "gdal_translate", "gdaltindex")
VRT_OVR_FACTOR = 32
SHAPEFILE_SUFFIXES = (".shp", ".shx", ".dbf", ".prj", ".cpg")
SOURCE_FILENAME = re.compile(r"<SourceFilename([^>]*)>([^<]*)</SourceFilename>")


@dataclass
class Source:
    name: str
    folder: Path
    kind: str = "image"

    @property
    def resampling(self):
        # Averaging class IDs would invent classes that are not in the labels.
        return "nearest" if self.kind == "categorical" else "average"


def parse_source(text):
    """NAME=FOLDER[:KIND], e.g. labels=/data/labels/splitted_labels:categorical."""
    name, sep, rest = text.partition("=")
    if not sep or not name or not rest:
        raise argparse.ArgumentTypeError(f"expected NAME=FOLDER[:KIND], got {text!r}")
    kind = "image"
    head, colon, tail = rest.rpartition(":")
    if colon and tail in KINDS:
        rest, kind = head, tail
    return Source(name, Path(rest), kind)


def sources_from_config(config_path, with_labels):
    """all.txt and sources from a training .ini. Relative paths are relative to
    the current directory, as in train.py."""
    parser = configparser.ConfigParser()
    if not parser.read(config_path):
        sys.exit(f"Cannot read config {config_path}")
    settings = {}
    for section in parser.sections():
        settings.update({key: value.strip() for key, value in parser[section].items()})
    for key in ("path_to_all_txt", "path_to_images"):
        if key not in settings:
            sys.exit(f"{config_path} has no {key}")
    images = Path(settings["path_to_images"])
    datatypes = json.loads(settings["datatypes"]) if "datatypes" in settings else [images.name]
    sources = [Source(datatype, images.parent / datatype) for datatype in datatypes]
    if with_labels and settings.get("path_to_labels", "false") != "false":
        sources.append(Source("labels", Path(settings["path_to_labels"]), "categorical"))
    return Path(settings["path_to_all_txt"]), sources


def read_names(all_txt):
    names = []
    seen = set()
    for line in Path(all_txt).read_text().splitlines():
        name = line.strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def run(cmd, cwd=None):
    result = subprocess.run([str(part) for part in cmd], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({result.returncode}):\n{result.stderr.strip()}")
    return result


def check_gdal():
    missing = [tool for tool in GDAL_TOOLS if shutil.which(tool) is None]
    if missing:
        sys.exit(f"GDAL command line tools not found on PATH: {', '.join(missing)}. "
                 "Activate the conda environment (or use scripts/build_qgis_view.sh).")
    help_text = subprocess.run(["gdalbuildvrt", "--help"], capture_output=True, text=True)
    if "-allow_projection_difference" not in help_text.stdout + help_text.stderr:
        sys.exit("This gdalbuildvrt does not support -allow_projection_difference; install a newer GDAL.")


def open_raster(path):
    from osgeo import gdal

    gdal.UseExceptions()
    return gdal.Open(str(path))


def posix_relpath(path, start):
    return os.path.relpath(path, start).replace(os.sep, "/")


def vrt_sources(vrt_path):
    """(attributes, path) for every SourceFilename element, in drawing order."""
    return SOURCE_FILENAME.findall(Path(vrt_path).read_text())


def vrt_state(vrt_path, names, bands):
    """'complete', 'absolute' (complete, but with absolute paths) or 'incomplete'."""
    if not vrt_path.exists():
        return "incomplete"
    sources = vrt_sources(vrt_path)
    tiles = {Path(path.replace("\\", "/")).name for _, path in sources}
    if len(sources) != len(names) * bands or tiles != set(names):
        return "incomplete"
    if any('relativeToVRT="1"' not in attributes for attributes, _ in sources):
        return "absolute"
    return "complete"


def make_paths_relative(vrt_path):
    vrt_dir = vrt_path.parent

    def relative(match):
        attributes, path = match.groups()
        if 'relativeToVRT="1"' in attributes:
            return match.group(0)
        attributes = attributes.replace('relativeToVRT="0"', 'relativeToVRT="1"')
        if "relativeToVRT" not in attributes:
            attributes += ' relativeToVRT="1"'
        return f"<SourceFilename{attributes}>{posix_relpath(path, vrt_dir)}</SourceFilename>"

    tmp = vrt_path.with_name(vrt_path.name + ".tmp")
    tmp.write_text(SOURCE_FILENAME.sub(relative, vrt_path.read_text()))
    os.replace(tmp, vrt_path)


def remove_derived(vrt_path):
    for suffix in (".ovr", ".aux.xml"):
        Path(str(vrt_path) + suffix).unlink(missing_ok=True)


def build_vrt(source, names, vrt_path, epsg):
    vrt_dir = vrt_path.parent
    folder = posix_relpath(source.folder, vrt_dir)
    tmp = vrt_path.with_name(vrt_path.stem + ".tmp.vrt")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as listing:
        listing.write("".join(f"{folder}/{name}\n" for name in names))
    # Paths in the list are relative to vrt_dir, so gdalbuildvrt writes them
    # relative to the VRT. -allow_projection_difference: tiles can carry
    # differently named but equivalent CRS definitions, and gdalbuildvrt would
    # otherwise silently skip the ones that differ from the first tile.
    cmd = ["gdalbuildvrt", "-q", "-allow_projection_difference", "-a_srs", f"EPSG:{epsg}"]
    if source.kind == "categorical":
        cmd += ["-srcnodata", "0", "-vrtnodata", "0"]
    cmd += ["-input_file_list", listing.name, tmp.name]
    try:
        run(cmd, cwd=vrt_dir)
    finally:
        os.unlink(listing.name)
    remove_derived(vrt_path)
    os.replace(tmp, vrt_path)


def step_vrt(source, names, vrt_path, epsg, force):
    bands = open_raster(source.folder / names[0]).RasterCount
    state = "incomplete" if force else vrt_state(vrt_path, names, bands)
    if state == "complete":
        print(f"   {vrt_path.name}: complete, relative paths")
    elif state == "absolute":
        make_paths_relative(vrt_path)
        print(f"   {vrt_path.name}: complete, rewrote absolute source paths to relative")
    else:
        build_vrt(source, names, vrt_path, epsg)
        print(f"   {vrt_path.name}: built from {len(names)} tiles x {bands} bands")


def feature_count(shapefile):
    from osgeo import ogr

    ogr.UseExceptions()
    try:
        dataset = ogr.Open(str(shapefile))
    except RuntimeError:
        return -1
    return dataset.GetLayer(0).GetFeatureCount() if dataset else -1


def step_index(source, names, index_path, epsg, force):
    if index_path.exists() and not force and feature_count(index_path) == len(names):
        print(f"   {index_path.name}: complete ({len(names)} tiles)")
        return
    for suffix in SHAPEFILE_SUFFIXES:
        index_path.with_suffix(suffix).unlink(missing_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as listing:
        listing.write("".join(f"{name}\n" for name in names))
    # Run inside the tile folder with bare names so the "name" attribute holds
    # the tile name only, matching all.txt.
    try:
        run(["gdaltindex", "-t_srs", f"EPSG:{epsg}", "-tileindex", "name",
             index_path.resolve(), "--optfile", listing.name], cwd=source.folder)
    finally:
        os.unlink(listing.name)
    print(f"   {index_path.name}: {feature_count(index_path)} tiles")


def tile_levels(width, height, min_size=4):
    levels = []
    factor = 2
    while max(width, height) // factor >= min_size:
        levels.append(factor)
        factor *= 2
    return levels


def step_tile_ovr(source, names, jobs, force):
    first = open_raster(source.folder / names[0])
    levels = [str(level) for level in tile_levels(first.RasterXSize, first.RasterYSize)]
    todo = []
    for name in names:
        tile = source.folder / name
        ovr = Path(str(tile) + ".ovr")
        if not force and ovr.exists() and ovr.stat().st_mtime >= tile.stat().st_mtime:
            continue
        todo.append(tile)
    print(f"   {source.name}: {len(names) - len(todo)} tiles already have overviews, "
          f"building {len(todo)} ({source.resampling}, levels {' '.join(levels)})")
    if not todo:
        return

    def build(tile):
        Path(str(tile) + ".ovr").unlink(missing_ok=True)
        run(["gdaladdo", "-q", "-ro", "-r", source.resampling,
             "--config", "COMPRESS_OVERVIEW", "DEFLATE", tile, *levels])

    done = 0
    report_every = max(50, len(todo) // 20)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for future in as_completed([pool.submit(build, tile) for tile in todo]):
            future.result()
            done += 1
            if done % report_every == 0 or done == len(todo):
                print(f"      {done}/{len(todo)}", flush=True)


def vrt_overview_ok(vrt_path):
    dataset = open_raster(vrt_path)
    band = dataset.GetRasterBand(1)
    if band.GetOverviewCount() == 0:
        return False
    expected = math.ceil(dataset.RasterXSize / VRT_OVR_FACTOR)
    return band.GetOverview(0).XSize == expected


def step_vrt_ovr(source, vrt_path, force):
    ovr = Path(str(vrt_path) + ".ovr")
    if ovr.exists() and not force and vrt_overview_ok(vrt_path):
        print(f"   {ovr.name}: complete")
        return
    ovr.unlink(missing_ok=True)
    dataset = open_raster(vrt_path)
    width = math.ceil(dataset.RasterXSize / VRT_OVR_FACTOR)
    height = math.ceil(dataset.RasterYSize / VRT_OVR_FACTOR)
    dataset = None
    # gdaladdo on a VRT computes the first level from full resolution, which
    # for a sparse dataset means walking trillions of empty pixels. A
    # gdal_translate copy at 1/32 reads every tile through its own .ovr instead;
    # with internal overviews added, GDAL uses all levels of that file as the
    # VRT's overviews (1/32, 1/64, ...).
    levels = []
    factor = 2
    while min(width, height) // factor >= 256:
        levels.append(str(factor))
        factor *= 2
    tmp = vrt_path.with_name(vrt_path.name + ".ovr.tmp.tif")
    tmp.unlink(missing_ok=True)
    try:
        run(["gdal_translate", "-q", "-of", "GTiff", "-outsize", width, height,
             "-r", source.resampling, "-co", "TILED=YES", "-co", "COMPRESS=DEFLATE",
             "-co", "BIGTIFF=YES", "-co", "SPARSE_OK=TRUE", vrt_path, tmp])
        if levels:
            run(["gdaladdo", "-q", "-r", source.resampling,
                 "--config", "COMPRESS_OVERVIEW", "DEFLATE", tmp, *levels])
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, ovr)
    print(f"   {ovr.name}: {width}x{height} plus {len(levels)} coarser levels")


def sample_check(vrt_path, nodata_is_transparent):
    """Compare one grid-aligned tile with the same window read from the VRT.
    The last aligned source is used because later sources are drawn on top."""
    import numpy as np

    vrt = open_raster(vrt_path)
    vrt_gt = vrt.GetGeoTransform()
    for attributes, path in reversed(vrt_sources(vrt_path)):
        tile_path = vrt_path.parent / path if 'relativeToVRT="1"' in attributes else Path(path)
        tile = open_raster(tile_path)
        gt = tile.GetGeoTransform()
        xoff = (gt[0] - vrt_gt[0]) / vrt_gt[1]
        yoff = (gt[3] - vrt_gt[3]) / vrt_gt[5]
        if abs(xoff - round(xoff)) > 1e-6 or abs(yoff - round(yoff)) > 1e-6:
            continue
        band = tile.GetRasterBand(1)
        expected = band.ReadAsArray()
        actual = vrt.GetRasterBand(1).ReadAsArray(int(round(xoff)), int(round(yoff)),
                                                  tile.RasterXSize, tile.RasterYSize)
        valid = np.ones(expected.shape, dtype=bool)
        nodata = band.GetNoDataValue()
        if nodata is not None:
            valid &= expected != nodata
        if nodata_is_transparent:
            valid &= expected != 0
        equal = np.mean(expected[valid] == actual[valid]) if valid.any() else 1.0
        return Path(path).name, float(equal)
    return None, None


def crs_names(source, names, samples=20):
    step = max(1, len(names) // samples)
    found = set()
    for name in names[::step]:
        wkt = open_raster(source.folder / name).GetProjection()
        match = re.match(r'\w+\["([^"]*)"', wkt)
        found.add(match.group(1) if match else (wkt[:40] or "none"))
    return sorted(found)


def step_verify(source, names, vrt_path, need_tile_ovr, need_vrt_ovr):
    """Print a report for one VRT; return a list of problems."""
    problems = []
    if not vrt_path.exists():
        return [f"{vrt_path.name} does not exist"]
    bands = open_raster(source.folder / names[0]).RasterCount
    sources = vrt_sources(vrt_path)
    absolute = sum('relativeToVRT="1"' not in attributes for attributes, _ in sources)
    tiles = {Path(path.replace("\\", "/")).name for _, path in sources}
    missing_tiles = set(names) - tiles
    extra_tiles = tiles - set(names)

    referenced = {}
    for attributes, path in sources:
        full = vrt_path.parent / path if 'relativeToVRT="1"' in attributes else Path(path)
        referenced.setdefault(full.parent.resolve(), set()).add(full.name)
    unreadable = 0
    for folder, files in referenced.items():
        present = set(os.listdir(folder)) if folder.is_dir() else set()
        unreadable += len(files - present)

    listing = set(os.listdir(source.folder))
    tile_ovr = sum(f"{name}.ovr" in listing for name in names)
    has_vrt_ovr = Path(str(vrt_path) + ".ovr").exists() and vrt_overview_ok(vrt_path)
    sample_name, equal = sample_check(vrt_path, source.kind == "categorical")

    print(f"   {vrt_path.name}")
    print(f"      sources        {len(sources)} (expected {len(names) * bands} = {len(names)} tiles x {bands} bands)")
    print(f"      absolute paths {absolute}")
    print(f"      missing files  {unreadable}")
    print(f"      tiles vs list  {len(missing_tiles)} missing, {len(extra_tiles)} not in list")
    print(f"      tile .ovr      {tile_ovr}/{len(names)}")
    print(f"      VRT .ovr       {'yes' if has_vrt_ovr else 'no'}")
    print(f"      CRS names      {', '.join(crs_names(source, names))}")
    if sample_name:
        print(f"      sample tile    {sample_name}: {equal:.1%} of pixels identical in the VRT")
    else:
        print("      sample tile    no grid-aligned tile found, skipped")

    if len(sources) != len(names) * bands or missing_tiles or extra_tiles:
        problems.append(f"{vrt_path.name}: does not contain exactly the tiles in the list")
    if absolute:
        problems.append(f"{vrt_path.name}: {absolute} absolute source paths (will not open from another OS)")
    if unreadable:
        problems.append(f"{vrt_path.name}: {unreadable} source files do not exist")
    if need_tile_ovr and tile_ovr != len(names):
        problems.append(f"{source.name}: {len(names) - tile_ovr} tiles have no .ovr")
    if need_vrt_ovr and not has_vrt_ovr:
        problems.append(f"{vrt_path.name}: no VRT-level .ovr")
    if equal is not None and equal < 0.999:
        problems.append(f"{vrt_path.name}: sample tile {sample_name} differs from the VRT ({equal:.1%} identical)")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="training .ini; provides datatypes, all.txt, image and label folders")
    parser.add_argument("--list", dest="all_txt", help="text file with one tile name per line (all.txt)")
    parser.add_argument("--source", action="append", type=parse_source, default=[],
                        help="NAME=FOLDER[:KIND], KIND is image (default) or categorical; repeatable")
    parser.add_argument("--datatypes", help="comma separated subset of source names to process, e.g. rgb,DSM,labels")
    parser.add_argument("--no-labels", action="store_true", help="with --config: skip the label folder")
    parser.add_argument("--out-dir", help="output folder (default: <dataset root>/qgis_view, "
                                          "where <dataset root> is two levels above all.txt)")
    parser.add_argument("--suffix", default="", help="appended to output names, e.g. _20261208 -> rgb_20261208.vrt")
    parser.add_argument("--index-name", default="tileindex", help="tileindex shapefile name (default: tileindex)")
    parser.add_argument("--epsg", type=int, default=25832, help="CRS written to the VRTs and tileindex (default: 25832)")
    parser.add_argument("--jobs", type=int, default=8, help="parallel workers for per-tile overviews (default: 8)")
    parser.add_argument("--steps", default=",".join(STEPS),
                        help=f"comma separated steps to run (default: all): {','.join(STEPS)}")
    parser.add_argument("--force", action="store_true", help="redo the selected steps even if their outputs exist")
    args = parser.parse_args(argv)

    if args.config:
        all_txt, sources = sources_from_config(args.config, not args.no_labels)
        all_txt = Path(args.all_txt) if args.all_txt else all_txt
        sources += args.source
    else:
        if not args.all_txt or not args.source:
            parser.error("give --config, or --list together with at least one --source")
        all_txt, sources = Path(args.all_txt), args.source
    if args.datatypes:
        wanted = [name.strip() for name in args.datatypes.split(",") if name.strip()]
        unknown = set(wanted) - {source.name for source in sources}
        if unknown:
            parser.error(f"--datatypes names not among the sources: {', '.join(sorted(unknown))}")
        sources = [source for source in sources if source.name in wanted]
    steps = [step.strip() for step in args.steps.split(",") if step.strip()]
    unknown = set(steps) - set(STEPS)
    if unknown:
        parser.error(f"unknown steps: {', '.join(sorted(unknown))}")

    all_txt = all_txt.resolve()
    sources = [Source(source.name, source.folder.resolve(), source.kind) for source in sources]
    out_dir = Path(args.out_dir).resolve() if args.out_dir else all_txt.parent.parent / "qgis_view"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = read_names(all_txt)
    if not names:
        sys.exit(f"{all_txt} lists no tiles")
    check_gdal()

    print(f"list     {all_txt} ({len(names)} tiles)")
    print(f"out dir  {out_dir}")
    print(f"steps    {', '.join(steps)}")
    for source in sources:
        print(f"source   {source.name:10} {source.kind:11} {source.folder}")
        if not source.folder.is_dir():
            sys.exit(f"{source.folder} is not a folder")
        present = set(os.listdir(source.folder))
        absent = [name for name in names if name not in present]
        if absent:
            sys.exit(f"{len(absent)} tiles from the list are missing in {source.folder}, e.g. {absent[:3]}")
    print()

    vrt_paths = {source.name: out_dir / f"{source.name}{args.suffix}.vrt" for source in sources}
    if "index" in steps:
        print("[index]")
        index_source = next((s for s in sources if s.kind == "image"), sources[0])
        step_index(index_source, names, out_dir / f"{args.index_name}{args.suffix}.shp", args.epsg, args.force)
    if "vrt" in steps:
        print("[vrt]")
        for source in sources:
            step_vrt(source, names, vrt_paths[source.name], args.epsg, args.force)
    if "tile-ovr" in steps:
        print("[tile-ovr]")
        for source in sources:
            step_tile_ovr(source, names, args.jobs, args.force)
    if "vrt-ovr" in steps:
        print("[vrt-ovr]")
        for source in sources:
            step_vrt_ovr(source, vrt_paths[source.name], args.force)
    if "verify" in steps:
        print("[verify]")
        problems = []
        for source in sources:
            problems += step_verify(source, names, vrt_paths[source.name],
                                    "tile-ovr" in steps, "vrt-ovr" in steps)
        print()
        if problems:
            print("Verification FAILED:")
            for problem in problems:
                print(f"   {problem}")
            return 1
        print("Verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
