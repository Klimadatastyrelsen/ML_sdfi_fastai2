#!/usr/bin/env python3
"""
Mean and std of the 10 BEF channels, in the metres/255 units Normalize sees.

Reads tiles listed in a text file (one filename per line) from the splitted
folders next to the rgb folder. Two blocks are printed:

  raw    nodata set to 0, then /255. This is height_mode "raw".
  ndsm   DSM replaced by clip(DSM-DTM), DTM centred per tile, then /255.
         This is height_mode "ndsm" (centre_dtm runs on the crop in training;
         centring the whole tile is the same measurement).

Example:
  python -m ML_sdfi_fastai2.utils.compute_channel_stats \
      --list /mnt/mlssd/fast_acsses_bef/data/train.txt \
      --root /mnt/mlssd/fast_acsses_bef/data/splitted \
      --every 15
"""

import argparse
from pathlib import Path

import numpy as np
import rasterio

from ML_sdfi_fastai2 import height_channels

DATATYPES = ["rgb", "cir", "OrtoRGB", "OrtoCIR", "DSM", "DTM"]
CHANNELS = [[0, 1, 2], [0], [0, 1, 2], [0], [0], [0]]
N_CHANNELS = 10


def load_stacked(root, name):
    """Float32 array (10, H, W) in the same channel order as training."""
    parts = []
    for datatype, channel_idx in zip(DATATYPES, CHANNELS):
        path = root / datatype / name
        with rasterio.open(path) as src:
            array = src.read().astype(np.float32)
        parts.append(array[channel_idx])
    return np.concatenate(parts, axis=0)


def accumulate(total, total_sq, count, array, stride):
    sample = array[:, ::stride, ::stride].reshape(array.shape[0], -1).astype(np.float64)
    total += sample.sum(axis=1)
    total_sq += np.square(sample).sum(axis=1)
    return count + sample.shape[1]


def format_line(name, values):
    return name + " = [" + ", ".join(f"{v:.5f}" for v in values) + "]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", required=True, type=Path, help="Text file of tile filenames")
    parser.add_argument("--root", required=True, type=Path, help="Folder that contains rgb, cir, DSM, ...")
    parser.add_argument("--every", type=int, default=15, help="Use every Nth tile (1 = all)")
    parser.add_argument("--stride", type=int, default=4, help="Pixel stride inside each tile")
    args = parser.parse_args()

    names = [line.strip() for line in args.list.read_text().splitlines() if line.strip()]
    names = names[::args.every]
    dsm_idx, dtm_idx = height_channels.find_height_channels(DATATYPES, CHANNELS)

    raw_sum = np.zeros(N_CHANNELS)
    raw_sq = np.zeros(N_CHANNELS)
    ndsm_sum = np.zeros(N_CHANNELS)
    ndsm_sq = np.zeros(N_CHANNELS)
    raw_count = ndsm_count = 0
    used = 0

    for i, name in enumerate(names):
        try:
            stacked = load_stacked(args.root, name)
        except Exception as exc:
            print(f"skip {name}: {exc}")
            continue
        raw = stacked.copy()
        height_channels.replace_nodata(raw)
        raw /= 255.0
        raw_count = accumulate(raw_sum, raw_sq, raw_count, raw, args.stride)

        ndsm = stacked.copy()
        height_channels.to_height_above_ground(ndsm, dsm_idx, dtm_idx)
        dtm = ndsm[dtm_idx]
        ndsm[dtm_idx] = dtm - dtm.mean()
        ndsm /= 255.0
        ndsm_count = accumulate(ndsm_sum, ndsm_sq, ndsm_count, ndsm, args.stride)
        used += 1
        if used % 200 == 0:
            print(f"{used} tiles")

    def report(title, total, total_sq, count):
        mean = total / count
        std = np.sqrt(np.maximum(total_sq / count - np.square(mean), 0))
        print(f"\n# {title}  ({used} tiles, pixel stride {args.stride}, {count} samples per channel)")
        print(format_line("means", mean))
        print(format_line("stds", std))

    print(f"tiles listed {len(names)}, tiles read {used}")
    report('height_mode "raw", values / 255', raw_sum, raw_sq, raw_count)
    report('height_mode "ndsm", DTM centred per tile, values / 255', ndsm_sum, ndsm_sq, ndsm_count)


if __name__ == "__main__":
    main()
