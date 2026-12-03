"""
Height-channel preprocessing shared by training (ML_sdfi_fastai2) and production (ML_geo_production).

Keep this module free of fastai imports: ML_geo_production imports it in its data-loader workers.

Two height modes, chosen per model with the config key ``height_mode``:

"raw" (default)
    DSM and DTM are fed as metres above sea level, exactly as stored. This is what every model
    trained before December 2026 expects.

"ndsm"
    * the DSM channel becomes height above ground: DSM - DTM, clipped to NDSM_CLIP metres
    * the DTM channel becomes terrain relative to the patch: DTM - mean(DTM of the patch)
    Absolute elevation says nothing about the surface type and dominated the spread of the raw
    channels. A model trained in one mode must be run in the same mode.

The work is split in two steps because the second one depends on the crop:
    to_height_above_ground()  per pixel, when the tile/patch is loaded (before augmentation)
    centre_dtm()              per patch, on the batch, after cropping (before /255 and Normalize)

All values stay in metres. The pipeline divides every channel by 255 afterwards, so ``means`` and
``stds`` in the configs are in metres / 255 (utils/compute_channel_stats.py prints them).
"""

import numpy as np
import torch

HEIGHT_MODES = ("raw", "ndsm")
# Everything below this is "no data" (DSM/DTM tiles use -9999).
NODATA_BELOW = -100.0
# Metres above ground kept in ndsm mode. Below-ground values are noise; above 30 m is rare and
# says nothing more about the surface than "very tall".
NDSM_CLIP = (-2.0, 30.0)


def validate_height_mode(height_mode):
    """Return the height mode as a lowercase string; None/False mean "raw"."""
    if not height_mode:
        return "raw"
    mode = str(height_mode).lower()
    if mode not in HEIGHT_MODES:
        raise ValueError(f"height_mode must be one of {HEIGHT_MODES}, got {height_mode!r}")
    return mode


def is_height_datatype(datatype):
    """True for datatypes that hold heights in metres (DSM, DTM, DSM_no_veg, ...)."""
    name = str(datatype).upper()
    return "DSM" in name or "DTM" in name


def stacked_channel_indices(datatypes, channels):
    """For each datatype, the indices its channels get in the stacked multi-channel image."""
    indices, start = [], 0
    for per_datatype in channels:
        indices.append(list(range(start, start + len(per_datatype))))
        start += len(per_datatype)
    if len(indices) != len(datatypes):
        raise ValueError(f"datatypes ({len(datatypes)}) and channels ({len(indices)}) differ in length")
    return indices


def find_height_channels(datatypes, channels):
    """
    Return (dsm_idx, dtm_idx): positions of the DSM and DTM channel in the stacked image.

    The datatypes must be named exactly "DSM" and "DTM" (case-insensitive) and contribute one
    channel each.
    """
    found = {}
    for datatype, idx in zip(datatypes, stacked_channel_indices(datatypes, channels)):
        name = str(datatype).upper()
        if name in ("DSM", "DTM"):
            if len(idx) != 1:
                raise ValueError(f"datatype {datatype} must contribute exactly one channel, got {len(idx)}")
            found[name] = idx[0]
    if "DSM" not in found or "DTM" not in found:
        raise ValueError(f"height_mode 'ndsm' needs both a DSM and a DTM datatype, got {list(datatypes)}")
    return found["DSM"], found["DTM"]


def non_height_channels(datatypes, channels):
    """Stacked indices of all channels that are not heights (the optical channels)."""
    out = []
    for datatype, idx in zip(datatypes, stacked_channel_indices(datatypes, channels)):
        if not is_height_datatype(datatype):
            out.extend(idx)
    return out


def replace_nodata(array):
    """Set no-data values (below NODATA_BELOW) to 0, in place. Used in "raw" mode."""
    array[array < NODATA_BELOW] = 0
    return array


def to_height_above_ground(array, dsm_idx, dtm_idx, clip=NDSM_CLIP):
    """
    Per-pixel part of "ndsm" mode, in place on a float32 numpy array of shape (channels, h, w).

    DSM channel -> clip(DSM - DTM). Pixels where DSM or DTM is no-data become 0 (ground level).
    DTM channel -> unchanged, except that no-data pixels get the mean of the valid DTM pixels,
                   so that they end up at ~0 after centre_dtm().
    Other channels: no-data values become 0, as in "raw" mode.
    """
    dsm = array[dsm_idx]
    dtm = array[dtm_idx]
    dsm_nodata = dsm < NODATA_BELOW
    dtm_nodata = dtm < NODATA_BELOW

    above_ground = np.clip(dsm - dtm, clip[0], clip[1])
    above_ground[dsm_nodata | dtm_nodata] = 0

    if dtm_nodata.any():
        fill = float(dtm[~dtm_nodata].mean()) if not dtm_nodata.all() else 0.0
        dtm[dtm_nodata] = fill

    array[dsm_idx] = above_ground
    replace_nodata(array)
    return array


def centre_dtm(batch, dtm_idx):
    """
    Per-patch part of "ndsm" mode: subtract each patch's own mean from its DTM channel.

    batch: torch tensor (batch, channels, h, w). Returns a new tensor of the same type.
    """
    out = batch.clone()
    dtm = out[:, dtm_idx]
    out[:, dtm_idx] = dtm - dtm.mean(dim=(-2, -1), keepdim=True)
    return out
