#!/usr/bin/env python3
"""
Check that a tile reaches the model as the same tensor in training, validation and inference.

A model can only be as good in production as the match between what it was trained on and what it
is fed afterwards. This script builds a small synthetic 10-channel dataset (optical channels plus
DSM/DTM with decimals, negative heights and no-data) and asserts that these four paths agree with
an independent reference computed here with plain numpy:

    1. training loader, with every augmentation probability set to 0
    2. fastai validation loader
    3. inference loader (dls.test_dl, what infer.py uses)
    4. ML_geo_production (patch_dataset.LargeImageDataset + process_images.normalize_batch)

in both height modes ("raw" and "ndsm"). It also checks the augmentations themselves: heights are
never rounded or brightened, masks keep their type, train-only transforms stay off validation.

Needs no GPU and no data on disk. Exit code 0 on success.

    python verify_pipeline_parity.py
"""
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

import ML_sdfi_fastai2.sdfi_dataset as sdfi_dataset
import ML_sdfi_fastai2.ImageBlockReplacement as ImageBlockReplacement
import ML_sdfi_fastai2.transforms.sdfi_transforms as sdfi_transforms
from fastai.vision.core import PILMask
from fastai.torch_core import TensorMask

SIZE = 96
CROP = 64
N_TILES = 6
N_VALID = 2
DATATYPES = ["rgb", "cir", "OrtoRGB", "OrtoCIR", "DSM", "DTM"]
CHANNELS = [[0, 1, 2], [0], [0, 1, 2], [0], [0], [0]]
DSM_IDX, DTM_IDX = 8, 9
MEANS = {
    "raw": [0.485, 0.456, 0.406, 0.40779021, 0.485, 0.456, 0.406, 0.40779021, 0.5, 0.5],
    "ndsm": [0.485, 0.456, 0.406, 0.40779021, 0.485, 0.456, 0.406, 0.40779021, 0.01, 0.0],
}
STDS = {
    "raw": [0.229, 0.224, 0.225, 0.15176421, 0.229, 0.224, 0.225, 0.15176421, 1.0, 1.0],
    "ndsm": [0.229, 0.224, 0.225, 0.15176421, 0.229, 0.224, 0.225, 0.15176421, 0.02, 0.01],
}
RANDOM_TRANSFORMS = ["Transpose", "ShiftScaleRotate", "RandomShadow", "GaussNoise", "RandomBrightness",
                     "HorizontalFlip", "VerticalFlip", "RandomRotate90", "channel_dropout"]

checks_run = 0


def check(condition, message):
    global checks_run
    checks_run += 1
    if not condition:
        raise AssertionError(message)


def close(a, b):
    return np.allclose(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32), rtol=1e-5, atol=1e-4)


# ---------------------------------------------------------------------
# Synthetic dataset
# ---------------------------------------------------------------------
def write_tif(path, array, dtype, nodata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[1], width=array.shape[2], count=array.shape[0],
                       dtype=dtype, crs="EPSG:25832", transform=from_origin(700000, 6200000, 0.1, 0.1), nodata=nodata) as dst:
        dst.write(array.astype(dtype))


def make_dataset(root):
    rng = np.random.default_rng(0)
    names = [f"tile_{i}.tif" for i in range(N_TILES)]
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    for i, name in enumerate(names):
        for datatype in ["rgb", "cir", "OrtoRGB", "OrtoCIR"]:
            write_tif(root / "data" / datatype / name, rng.integers(0, 256, (3, SIZE, SIZE)), "uint8")
        # Terrain between about -3 m and +40 m with decimals; buildings/trees on top of it.
        dtm = -3.0 + 7.0 * i + 0.031 * xx + 0.017 * yy + rng.normal(0, 0.05, (SIZE, SIZE)).astype(np.float32)
        dsm = dtm + np.where(rng.random((SIZE, SIZE)) > 0.7, rng.uniform(0, 45, (SIZE, SIZE)), 0).astype(np.float32)
        dsm = dsm - 0.3 * (rng.random((SIZE, SIZE)) > 0.95)  # some DSM slightly below the terrain
        if i == 1:
            dsm[5:20, 5:20] = -9999.0  # no-data in the DSM only
        if i == 2:
            dtm[30:50, 60:90] = -9999.0  # no-data in the DTM only
        write_tif(root / "data" / "DSM" / name, dsm[None], "float32", nodata=-9999.0)
        write_tif(root / "data" / "DTM" / name, dtm[None], "float32", nodata=-9999.0)
        write_tif(root / "labels" / name, rng.integers(0, 4, (1, SIZE, SIZE)), "uint8")
    (root / "data" / "all.txt").write_text("\n".join(names) + "\n")
    (root / "data" / "valid.txt").write_text("\n".join(names[-N_VALID:]) + "\n")
    (root / "codes.txt").write_text("unknown\nasfalt\ngrus\nubefestet\n")
    return names


def make_config(root, height_mode, transforms, probability=0.0, crop=False):
    cfg = {
        "path_to_dataset": root, "path_to_images": root / "data" / "rgb", "path_to_labels": root / "labels",
        "path_to_all_txt": root / "data" / "all.txt", "path_to_valid_txt": root / "data" / "valid.txt",
        "path_to_codes": root / "codes.txt", "im_type": ".tif", "label_image_type": ".tif", "dev_mode": False,
        "datatypes": DATATYPES, "channels": CHANNELS, "means": MEANS[height_mode], "stds": STDS[height_mode],
        "height_mode": height_mode, "batch_size": 2, "num_workers": 0, "prefetch_factor": 2, "pin_memory": False,
        "transforms": list(transforms), "droppable_channels": list(range(10)),
        "augmentation_probability": probability, "channel_dropout_probability": probability,
    }
    if crop:
        cfg["transforms"].append("crop")
        cfg["crop_size"] = [CROP, CROP]
    return cfg


# ---------------------------------------------------------------------
# Independent reference: what the model should see, written out with plain numpy
# ---------------------------------------------------------------------
def reference_raw_values(root, name, height_mode):
    """The tile as (10, h, w) float32 before /255 and normalisation."""
    stack = []
    for datatype, channels in zip(DATATYPES, CHANNELS):
        with rasterio.open(root / "data" / datatype / name) as src:
            stack.append(src.read().astype(np.float32)[channels])
    tile = np.concatenate(stack, axis=0)
    if height_mode == "raw":
        tile[tile < -100] = 0
        return tile
    dsm, dtm = tile[DSM_IDX].copy(), tile[DTM_IDX].copy()
    dsm_missing, dtm_missing = dsm < -100, dtm < -100
    above_ground = np.clip(dsm - dtm, -2.0, 30.0)
    above_ground[dsm_missing | dtm_missing] = 0
    dtm[dtm_missing] = dtm[~dtm_missing].mean()
    tile[DSM_IDX], tile[DTM_IDX] = above_ground, dtm
    return tile


def reference_model_input(root, name, height_mode, crop=False):
    tile = reference_raw_values(root, name, height_mode)
    if crop:
        start = (SIZE - CROP) // 2
        tile = tile[:, start:start + CROP, start:start + CROP]
    if height_mode == "ndsm":
        tile[DTM_IDX] = tile[DTM_IDX] - tile[DTM_IDX].mean()
    means = np.array(MEANS[height_mode], dtype=np.float32)[:, None, None]
    stds = np.array(STDS[height_mode], dtype=np.float32)[:, None, None]
    return (tile / 255.0 - means) / stds


def batches_by_name(dl):
    """Iterate a fastai dataloader in item order; return {tile name: (image, mask or None)}."""
    dl = dl.new(shuffle=False, drop_last=False)
    out, names = {}, [Path(p).name for p in dl.items]
    position = 0
    for batch in dl:
        images = batch[0].cpu()
        masks = batch[1].cpu() if len(batch) > 1 else [None] * len(images)
        for image, mask in zip(images, masks):
            out[names[position]] = (image, mask)
            position += 1
    check(position == len(names), f"dataloader returned {position} items, expected {len(names)}")
    return out


# ---------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------
def check_loader_parity(root, names, height_mode):
    train_names, valid_names = names[:-N_VALID], names[-N_VALID:]
    cfg = make_config(root, height_mode, RANDOM_TRANSFORMS, probability=0.0)
    dls = sdfi_dataset.get_dataset(cfg)

    for label, dl, expected_names in [("training (p=0)", dls.train, train_names), ("validation", dls.valid, valid_names)]:
        got = batches_by_name(dl)
        check(sorted(got) == sorted(expected_names), f"{label}: wrong tiles {sorted(got)}")
        for name, (image, mask) in got.items():
            check(image.dtype == torch.float32, f"{label}: image dtype {image.dtype}")
            check(close(image, reference_model_input(root, name, height_mode)),
                  f"[{height_mode}] {label} loader differs from the reference for {name}")
            with rasterio.open(root / "labels" / name) as src:
                check(np.array_equal(mask.numpy(), src.read(1)), f"[{height_mode}] {label}: mask changed for {name}")
        check(isinstance(dl.one_batch()[1], TensorMask), f"[{height_mode}] {label}: mask is not a TensorMask")

    test_dl = dls.test_dl([root / "data" / "rgb" / n for n in names])
    for name, (image, _) in batches_by_name(test_dl).items():
        check(close(image, reference_model_input(root, name, height_mode)),
              f"[{height_mode}] inference loader (test_dl) differs from the reference for {name}")

    # centre crop: validation and inference see the centre crop, and the DTM is centred on the crop
    crop_cfg = make_config(root, height_mode, RANDOM_TRANSFORMS, probability=1.0, crop=True)
    crop_dls = sdfi_dataset.get_dataset(crop_cfg)
    for name, (image, _) in batches_by_name(crop_dls.valid).items():
        check(close(image, reference_model_input(root, name, height_mode, crop=True)),
              f"[{height_mode}] validation with p=1 and centre crop differs from the reference for {name}: "
              f"a train-only augmentation ran on the validation set, or the crop is wrong")
    for name, (image, _) in batches_by_name(crop_dls.test_dl([root / "data" / "rgb" / n for n in names])).items():
        check(close(image, reference_model_input(root, name, height_mode, crop=True)),
              f"[{height_mode}] inference loader with centre crop differs from the reference for {name}")
    train_batch = crop_dls.train.one_batch()
    check(tuple(train_batch[0].shape[-2:]) == (CROP, CROP), "training random crop has the wrong size")
    check(isinstance(train_batch[1], TensorMask), "training mask is not a TensorMask after augmentation")
    check(bool(torch.isfinite(train_batch[0]).all()), "augmented training batch contains nan/inf")
    print(f"  [{height_mode}] training / validation / inference loaders agree with the reference")


def check_production_parity(root, names, height_mode):
    try:
        from ML_geo_production.patch_dataset import LargeImageDataset
        from ML_geo_production.process_images import normalize_batch
    except ImportError as exc:
        print(f"  [{height_mode}] SKIPPED production parity: ML_geo_production not importable ({exc})")
        return False
    dataset = LargeImageDataset([str(root / "data" / "rgb" / n) for n in names], DATATYPES, CHANNELS,
                                patch_size=SIZE, overlap=0, height_mode=height_mode)
    # The tiler emits the full-tile patch more than once when patch_size equals the tile size; all are checked.
    check({dataset[i]["filename"] for i in range(len(dataset))} == set(names), "production dataset misses tiles")
    for index in range(len(dataset)):
        item = dataset[index]
        check((item["x"], item["y"]) == (0, 0), f"production patch at {(item['x'], item['y'])}, expected the full tile")
        normalized = normalize_batch(item["image"][None], MEANS[height_mode], STDS[height_mode],
                                     dtm_idx=DTM_IDX if height_mode == "ndsm" else None)[0]
        check(close(normalized, reference_model_input(root, item["filename"], height_mode)),
              f"[{height_mode}] ML_geo_production differs from the reference for {item['filename']}")
    print(f"  [{height_mode}] ML_geo_production agrees with the reference")
    return True


def check_augmentations(root, names):
    """Each transform at p=1 on one tile: heights untouched by photometric ones, never quantised by any."""
    cfg = make_config(root, "raw", [], probability=1.0)
    image = ImageBlockReplacement.MultiChannelImage.create(root / "data" / "rgb" / names[0], experiment_settings_dict=cfg)
    with rasterio.open(root / "labels" / names[0]) as src:
        label = src.read(1).astype(np.int32)
    heights = image[[DSM_IDX, DTM_IDX]].numpy().copy()
    check((heights < 0).any() and (heights != np.round(heights)).any(), "test tile needs negative and fractional heights")
    optical = list(range(8))

    def run(name, mask):
        cfg_one = make_config(root, "raw", [name], probability=1.0)
        tfm = sdfi_transforms.get_transforms(cfg_one)[0]
        check(tfm.split_idx == 0, f"{name}: split_idx is {tfm.split_idx}, must be 0 (training only)")
        random.seed(1); np.random.seed(1)
        out = tfm.encodes([image.clone()] + ([mask] if mask is not None else []))
        check(isinstance(out[0], ImageBlockReplacement.MultiChannelImage) and out[0].dtype == torch.float32,
              f"{name}: image came back as {type(out[0]).__name__} {out[0].dtype}")
        check(len(out) == (2 if mask is not None else 1), f"{name}: returned {len(out)} items")
        if mask is not None:
            check(type(out[1]) is type(mask), f"{name}: mask type changed from {type(mask).__name__} to {type(out[1]).__name__}")
        return out

    for name in ["GaussNoise", "RandomBrightness", "RandomShadow"]:
        for mask in (PILMask.create(label), TensorMask(torch.from_numpy(label)), None):
            out = run(name, mask)
            check(np.array_equal(out[0][[DSM_IDX, DTM_IDX]].numpy(), heights), f"{name}: changed the height channels")
            if mask is not None:
                check(np.array_equal(np.array(out[1]), label), f"{name}: changed the mask")
        check(not np.array_equal(out[0][optical].numpy(), image[optical].numpy()), f"{name}: did not change the optical channels")

    for name in ["Transpose", "HorizontalFlip", "VerticalFlip", "RandomRotate90"]:
        for mask in (PILMask.create(label), TensorMask(torch.from_numpy(label)), None):
            out = run(name, mask)
            check(np.array_equal(np.sort(out[0][[DSM_IDX, DTM_IDX]].numpy(), axis=None), np.sort(heights, axis=None)),
                  f"{name}: height values were altered (rounded or wrapped)")
            if mask is not None:
                check(np.array_equal(np.sort(np.array(out[1]), axis=None), np.sort(label, axis=None)), f"{name}: mask values altered")

    # Image and mask must move together: put a copy of the label into channel 0 and compare after the transform.
    aligned = image.clone()
    aligned[0] = torch.from_numpy(label).float()
    crop_cfg = make_config(root, "raw", [], crop=True)
    geometric = [(n, sdfi_transforms.get_transforms(make_config(root, "raw", [n], probability=1.0))[0])
                 for n in ["Transpose", "HorizontalFlip", "VerticalFlip", "RandomRotate90"]]
    geometric += [("RandomCrop", sdfi_transforms.get_transforms(crop_cfg)[0]), ("CentreCrop", sdfi_transforms.get_transforms(crop_cfg)[1])]
    for name, tfm in geometric:
        for seed in range(4):  # RandomRotate90 and RandomCrop draw different rotations/offsets
            random.seed(seed)
            for mask in (PILMask.create(label), TensorMask(torch.from_numpy(label))):
                out_image, out_mask = tfm.encodes([aligned.clone(), mask])
                check(np.array_equal(out_image[0].numpy(), np.array(out_mask).astype(np.float32)),
                      f"{name}: image and mask are no longer aligned")
                check(tuple(out_image.shape[-2:]) == tuple(np.array(out_mask).shape), f"{name}: image and mask differ in size")
    asymmetric = torch.arange(SIZE * SIZE, dtype=torch.float32).reshape(1, SIZE, SIZE).repeat(10, 1, 1)
    for name, tfm in geometric[:3]:
        moved = tfm.encodes([ImageBlockReplacement.MultiChannelImage(asymmetric.clone())])[0]
        check(not torch.equal(moved, asymmetric), f"{name}: did nothing at p=1")

    for mask in (PILMask.create(label), None):
        out = run("ShiftScaleRotate", mask)
        dsm = out[0][DSM_IDX].numpy()
        check(dsm.min() < -1 and len(np.unique(dsm)) > 1000, "ShiftScaleRotate: heights were quantised or lost their sign")

    mask = TensorMask(torch.from_numpy(label))
    out = run("channel_dropout", mask)
    zeroed = [c for c in range(10) if not out[0][c].any()]
    check(len(zeroed) == 1, f"channel_dropout: {len(zeroed)} channels zeroed, expected 1")
    kept = [c for c in range(10) if c != zeroed[0]]
    check(np.array_equal(out[0][kept].numpy(), image[kept].numpy()), "channel_dropout: changed a channel it did not drop")

    try:
        sdfi_transforms.get_transforms(make_config(root, "raw", ["NoSuchTransform"]))
        check(False, "unknown transform name was accepted")
    except ValueError:
        check(True, "")
    print("  augmentations keep heights float, signed and unshaded; masks keep their type")


def main():
    with tempfile.TemporaryDirectory(prefix="pipeline_parity_") as tmp:
        root = Path(tmp)
        names = make_dataset(root)
        print("=== augmentation checks ===")
        check_augmentations(root, names)
        production_checked = True
        for height_mode in ("raw", "ndsm"):
            print(f"=== loader parity, height_mode={height_mode} ===")
            check_loader_parity(root, names, height_mode)
            production_checked = check_production_parity(root, names, height_mode) and production_checked
    suffix = "" if production_checked else " (ML_geo_production NOT checked)"
    print(f"PIPELINE PARITY OK: {checks_run} checks passed{suffix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
