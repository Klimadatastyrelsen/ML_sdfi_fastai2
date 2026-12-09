#!/usr/bin/env python3
"""
Verify ML_sdfi_fastai2.utils.build_qgis_view on the example dataset.

Needs the example dataset in the sibling multi_channel_dataset_creation repo
(data/splitted/<datatype>, labels/splitted_labels, data/all.txt) and GDAL on
PATH. VRTs are written to temporary folders; per-tile .ovr files are written
next to the example tiles (that dataset is generated and gitignored).

Checks:
  1. full run from configs/example_configs/train_example_dataset.ini passes verify
  2. a second run changes nothing
  3. explicit --list/--source flags with a subset of datatypes
  4. staged run: VRTs first, VRT overviews later
  5. a VRT with absolute source paths is rewritten to relative paths
  6. label overviews contain only class IDs that exist at full resolution
  7. tiles with differently named CRS definitions all end up in the VRT

Usage (from the repo root):
  python verify_qgis_view.py
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATASET = REPO.parent / "multi_channel_dataset_creation" / "example_dataset"
CONFIG = REPO / "configs" / "example_configs" / "train_example_dataset.ini"
OTHER_CRS_NAME = ('LOCAL_CS["ETRS_1989_UTM_Zone_32N",UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
                  'AXIS["Easting",EAST],AXIS["Northing",NORTH]]')


def tool(*args):
    env = dict(os.environ, PYTHONPATH=str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-m", "ML_sdfi_fastai2.utils.build_qgis_view", *map(str, args)],
                            cwd=REPO, env=env, capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


def check(condition, message, output=""):
    if not condition:
        print(f"FAIL  {message}")
        if output:
            print(output)
        sys.exit(1)
    print(f"ok    {message}")


def outputs(folder):
    return {path.name: path.stat().st_mtime_ns for path in Path(folder).iterdir()}


def main():
    from osgeo import gdal

    gdal.UseExceptions()
    if not (DATASET / "data" / "all.txt").is_file():
        print(f"SKIP  example dataset not found at {DATASET} (run create_dataset.py in multi_channel_dataset_creation)")
        return 0
    names = [line.strip() for line in (DATASET / "data" / "all.txt").read_text().splitlines() if line.strip()]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        out = tmp / "from_config"
        code, log = tool("--config", CONFIG, "--out-dir", out)
        check(code == 0 and "Verification passed." in log, "1. full run from the example config passes verify", log)
        expected = {f"{name}.vrt" for name in ["rgb", "cir", "OrtoRGB", "OrtoCIR", "DSM", "DTM", "labels"]}
        check(expected <= set(outputs(out)), "1. one VRT per datatype plus labels")
        check({f"{name}.ovr" for name in expected} <= set(outputs(out)), "1. one VRT-level .ovr per VRT")
        check((out / "tileindex.shp").exists(), "1. tileindex shapefile")

        before = outputs(out)
        code, log = tool("--config", CONFIG, "--out-dir", out)
        check(code == 0 and outputs(out) == before and "built" not in log,
              "2. second run leaves every output untouched", log)

        out = tmp / "from_flags"
        code, log = tool("--list", DATASET / "data" / "all.txt",
                         "--source", f"rgb={DATASET / 'data' / 'splitted' / 'rgb'}",
                         "--source", f"DSM={DATASET / 'data' / 'splitted' / 'DSM'}",
                         "--source", f"labels={DATASET / 'labels' / 'splitted_labels'}:categorical",
                         "--datatypes", "rgb,labels", "--suffix", "_test", "--out-dir", out)
        check(code == 0 and "Verification passed." in log
              and {"rgb_test.vrt", "labels_test.vrt"} <= set(outputs(out)) and "DSM_test.vrt" not in outputs(out),
              "3. explicit flags with a datatype subset", log)

        out = tmp / "staged"
        code, log = tool("--config", CONFIG, "--out-dir", out, "--steps", "vrt,verify")
        check(code == 0 and not list(out.glob("*.ovr")), "4. --steps vrt,verify builds usable VRTs without VRT overviews", log)
        code, log = tool("--config", CONFIG, "--out-dir", out, "--steps", "vrt-ovr,verify")
        check(code == 0 and len(list(out.glob("*.vrt.ovr"))) == 7, "4. --steps vrt-ovr,verify adds them later", log)

        vrt = out / "rgb.vrt"
        text = re.sub(r'relativeToVRT="1">([^<]*)',
                      lambda m: f'relativeToVRT="0">{(out / m.group(1)).resolve()}', vrt.read_text())
        vrt.write_text(text)
        code, log = tool("--config", CONFIG, "--out-dir", out, "--steps", "vrt,verify", "--datatypes", "rgb")
        check(code == 0 and "rewrote absolute source paths" in log and 'relativeToVRT="0"' not in vrt.read_text(),
              "5. absolute source paths are rewritten to relative", log)

        labels_vrt = gdal.Open(str(tmp / "from_config" / "labels.vrt"))
        labels = labels_vrt.GetRasterBand(1)
        full = set(int(v) for v in set(labels.ReadAsArray().ravel()))
        check(labels.GetOverviewCount() > 0, "6. labels VRT has overviews")
        for level in range(labels.GetOverviewCount()):
            values = set(int(v) for v in set(labels.GetOverview(level).ReadAsArray().ravel()))
            check(values <= full, f"6. label overview level {level} only has full-resolution classes {sorted(values)}")

        mixed = tmp / "mixed_crs"
        tiles = mixed / "rgb"
        tiles.mkdir(parents=True)
        for name in names[:3]:
            shutil.copy(DATASET / "data" / "splitted" / "rgb" / name, tiles / name)
        dataset = gdal.Open(str(tiles / names[1]), gdal.GA_Update)
        dataset.SetProjection(OTHER_CRS_NAME)
        dataset = None
        (mixed / "all.txt").write_text("".join(f"{name}\n" for name in names[:3]))
        plain = subprocess.run(["gdalbuildvrt", "-q", str(mixed / "plain.vrt"), *[str(tiles / n) for n in names[:3]]],
                               capture_output=True, text=True)
        plain_sources = (mixed / "plain.vrt").read_text().count("<SimpleSource>") if plain.returncode == 0 else 0
        code, log = tool("--list", mixed / "all.txt", "--source", f"rgb={tiles}", "--out-dir", mixed / "view",
                         "--steps", "vrt,verify")
        check(code == 0 and "Verification passed." in log,
              f"7. mixed CRS names: all 3 tiles in the VRT (plain gdalbuildvrt keeps {plain_sources // 3} of 3)", log)

    print("\nAll QGIS view checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
