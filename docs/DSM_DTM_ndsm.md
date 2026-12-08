# DSM, DTM and height_mode ndsm

How the height channels (DSM and DTM) are handled in training and inference,
and why the `height_mode` config key matters.

## The problem with raw heights

A DSM (Digital Surface Model) records metres above a reference geoid.
A DTM (Digital Terrain Model) records the bare terrain.
Both are absolute: a flat residential area at sea level has DSM and DTM values
near 0, while the same kind of area in the hills has values near 100.

If the model sees raw metres it must learn that "DSM = 5" and "DSM = 95" can
mean the same thing (a building). The absolute elevation carries no information
about what is on the surface; it just adds noise.

## Two height modes

The config key `height_mode` selects how the height channels are preprocessed.
It is set per model in the training `.ini` file and per model in the inference
JSON (`height_modes` list).

### `"raw"` (default, all models before December 2026)

DSM and DTM stay in metres above sea level. Nodata pixels (below −100) are set
to 0. Then `/255` and dataset-wide `Normalize(mean, std)`.

The placeholder stats used by the production models (mean 0.5, std 1.0 in /255
units, i.e. mean 127.5 m, std 255 m) make the channel nearly zero-centred for
typical Danish elevations, but the spread is so wide that the model barely
distinguishes ground from rooftop by height alone.

### `"ndsm"` (new models, December 2026)

Two transformations replace the absolute values with relative ones:

**Step 1 — per pixel, on tile load** (`height_channels.to_height_above_ground`):

| Channel | Before | After |
|---------|--------|-------|
| DSM | metres above sea level | `clip(DSM − DTM, −2, 30)`: height above ground in metres |
| DTM | metres above sea level | unchanged (nodata filled with tile mean) |

The DSM channel is now the normalised DSM (nDSM). A 5 m building reads 5
regardless of whether the terrain is at 0 or at 100.

**Step 2 — per crop, on the batch** (`height_channels.centre_dtm`, batch
transform at order 9, before `/255` and `Normalize`):

| Channel | Before | After |
|---------|--------|-------|
| DTM | absolute metres | `DTM − mean(DTM of this 992×992 crop)` |

The DTM channel now encodes terrain shape within the patch: slopes, ridges,
ditches. The absolute level of the area is removed.

**Step 3 — dataset-wide normalization** (`Normalize.from_stats`, order 99):

Both channels are then shifted and scaled by the means and standard deviations
measured across the whole training set (by `utils/compute_channel_stats.py`).
Because the nDSM is mostly 0 (ground) and the centred DTM is 0 by
construction, their measured means are near 0.

The optical channels (RGB, CIR, OrtoRGB, OrtoCIR) go through the same
`Normalize` step with their own measured means and stds. They are not affected
by `height_mode`.

## Pipeline summary

```
Tile load (item level)
  ├─ height_mode "raw":  nodata → 0
  └─ height_mode "ndsm": DSM → clip(DSM−DTM), DTM nodata → tile mean, other nodata → 0

Augmentation (item level, training only)
  ├─ geometric: all channels + mask
  └─ photometric: optical channels only (heights untouched)

Crop (item level)
  ├─ training: random 992×992
  └─ validation: centre 992×992

Batch level
  ├─ height_mode "ndsm": DTM ← DTM − mean(DTM of this crop)   [order 9]
  ├─ IntToFloatTensor: all channels / 255                       [order 10]
  └─ Normalize(mean, std): all channels                         [order 99]
```

## Measuring means and stds

```sh
python -m ML_sdfi_fastai2.utils.compute_channel_stats \
    --list /path/to/train.txt \
    --root /path/to/splitted \
    --every 15 --stride 4
```

This prints both the raw and the nDSM stats. Use the nDSM line when
`height_mode = "ndsm"`.

## Production inference

In the ensemble evaluation JSON, set `"height_modes"` to a list with one entry
per model. Models trained with `height_mode = "ndsm"` must have `"ndsm"` there;
models trained with `height_mode = "raw"` (or before the feature existed) must
have `"raw"` or be omitted (the default is raw).

Each model also needs the means and stds it was trained with. Mixing ndsm-trained
and raw-trained models in one ensemble is supported: `process_images.py` applies
the right height mode per model.

## See also

- [docs/note_on_input_size.md](note_on_input_size.md) — crop, patch and overlap settings
- `src/ML_sdfi_fastai2/height_channels.py` — the shared module
- `src/ML_sdfi_fastai2/utils/compute_channel_stats.py` — measuring means and stds
