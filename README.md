# SDFI_ml

Machine learning framework developed and maintained by **KDS** for performing **semantic segmentation** on **multichannel images**.

---

## Installation


### Conda version

Use **conda** or **mamba** (Miniforge includes conda; mamba is optional). Run the steps below **from this repository root**.

**Repository layout:** clone at least **`ML_sdfi_fastai2`** and **[`multi_channel_dataset_creation`](https://github.com/Klimadatastyrelsen/multi_channel_dataset_creation)** as siblings (same parent folder). `ML_Production` and `ML_geo_production` are optional (production pipelines). `install_local_repos.sh` skips any sibling that is not present.

```sh
conda env create --file environment.yml   # once
conda activate ML_sdfi

bash install_pytorch.sh
pip install --pre --no-build-isolation -r requirements_pip.txt
bash install_local_repos.sh
pip install -r requirements_extra.txt
```

`install_pytorch.sh` installs one pinned stable PyTorch build (torch 2.11.0+cu128) that supports NVIDIA GPUs from Turing (compute capability 7.5, e.g. Quadro RTX 8000) through Blackwell (12.0, e.g. RTX PRO 6000), so old and new machines get the same environment. It checks every GPU and the driver first, and fails with a clear message for GPUs below 7.5 or drivers older than 525.60 (it warns below 570). CUDA is required. Override the index with e.g. `PYTORCH_CUDA=cu126 bash install_pytorch.sh`, or the pins with `TORCH_VERSION`, `TORCHVISION_VERSION`, `TORCHAUDIO_VERSION` (see [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally)).

**Verify CUDA support:**

```sh
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

You should see `CUDA available: True` and your GPU name.

**Transformers / Hugging Face models (SegFormer, Swin UPerNet, ConvNeXt UPerNet):**

- `requirements_extra.txt` pins `transformers>=4.44,<5` for compatibility with torch 2.6 from `install_pytorch.sh`. Do not upgrade to transformers 5.x unless you also upgrade PyTorch.
- After install, check versions:

```sh
python -c "import torch, transformers; print('torch', torch.__version__); print('transformers', transformers.__version__)"
```

- Pretrained Swin weights are downloaded from Hugging Face Hub on first use (`openmmlab/upernet-swin-small`) and cached under `~/.cache/huggingface/hub/`. The first run needs internet unless you copy that cache from another machine.
- If you already have transformers 5.x installed, reinstall extras: `pip install -r requirements_extra.txt`

### Windows (conda / mamba)

**Prerequisites**

- [Miniforge](https://github.com/conda-forge/miniforge) or Anaconda with `conda` on PATH
- NVIDIA GPU and driver (CUDA required for training and automated verification)
- [Git for Windows](https://git-scm.com/download/win) (for `bash install_*.sh`, or use the PowerShell PyTorch script below)
- Sibling clone: [`multi_channel_dataset_creation`](https://github.com/Klimadatastyrelsen/multi_channel_dataset_creation) next to this repo

**Install (PowerShell, from `ML_sdfi_fastai2` root)**

```powershell
conda env remove -n ML_sdfi -y   # optional: only when recreating the env
conda env create -f environment.yml
conda activate ML_sdfi

# PyTorch (pick one)
.\install_pytorch.ps1
# or: bash install_pytorch.sh

pip install --pre --no-build-isolation -r requirements_pip.txt
bash install_local_repos.sh
pip install -r requirements_extra.txt
pip install --force-reinstall pillow rasterio
pip install "numpy>=1.26,<2"   # if pip upgraded numpy to 2.x
```

`install_pytorch.ps1` matches `install_pytorch.sh` (cu124 by default; cu128-nightly on Blackwell). If the CUDA check fails with **“NVIDIA driver on your system is too old”** for cu124, the script retries **cu118** automatically. You can also install manually:

```powershell
pip install --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install "numpy>=1.26,<2"
```

**Prepare example data (once, before verification)**

```powershell
cd ..\multi_channel_dataset_creation
python src/multi_channel_dataset_creation/create_dataset.py --dataset_config configs/create_dataset_example_dataset.ini
cd ..\ML_sdfi_fastai2
```

**Verify on Windows**

```powershell
$env:GTIFF_SRS_SOURCE = "EPSG"
$env:PYTHONIOENCODING = "utf-8"
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
python verify_functionality.py
python check_logs.py
```

Verification uses `verify_functionality.py`, `check_logs.py`, and `verify_subprocess_streaming.py` in this repo root (no other repos required except `multi_channel_dataset_creation` for example data).

**Windows troubleshooting**

- Run commands from a **drive-letter** path (e.g. `F:\...\ML_sdfi_fastai2`), not a UNC path (`\\server\share\...`), when training or verifying on a network share.
- Prefer the environment’s `python.exe` directly instead of `conda run` if FastAI progress-bar characters cause Unicode errors in conda.
- **GPU memory:** on ~11 GB cards, large transformer tests may need smaller models, `batch_size = 1`, or `max_size` + `downsize` in test configs (see `configs/example_configs/test_swin_upernet.ini` and `test_convnext1_upernet.ini`).

### Docker version

Build and run the repo's Docker image:

```sh
docker build -t ml_sdfi_fastai2-dev-env:latest .

docker run --gpus all --shm-size=80g -it \
  -v "$(realpath ..):/projects" \
  -v /mnt/T/mnt:/mnt/T/mnt \
  -w /projects/ML_sdfi_fastai2 \
  ml_sdfi_fastai2-dev-env:latest /bin/bash
```

Or pull the shared prebuilt image and run with this repo as working directory:

```bash
docker pull rasmuspjohansson/kds_cuda_pytorch:latest

docker run --gpus all --shm-size=80g -it \
  -v "$(realpath ..):/projects" \
  -v /mnt/T/mnt:/mnt/T/mnt \
  -w /projects/ML_sdfi_fastai2 \
  rasmuspjohansson/kds_cuda_pytorch:latest /bin/bash
```

(Adjust volume paths as needed. To have all four shared-env repos inside the container, run once from ML_Production: `sh install_local_repos.sh && pip install -r requirements_extra.txt`.)

---

## Verify that everything works

Manual check — CUDA smoke test:

```sh
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

You should see `CUDA available: True` and your GPU name.

Automated verification (CUDA check — fails if CUDA unavailable; trains each `configs/example_configs/test*.ini` config; writes `verification.log`):

```sh
python verify_functionality.py
python check_logs.py
```

Scripts live in this repo root: `verify_functionality.py`, `check_logs.py`, and `verify_subprocess_streaming.py`. Requires the example dataset in sibling `multi_channel_dataset_creation` (run `create_dataset.py` once; see Windows section above).

This branch has six `test*.ini` configs (ResNet34, SegFormer, ConvNeXt V1 + UPerNet, Swin UPerNet, Swin UPerNet 4-channel RGB+CIR, etc.). Set `VERIFY_TRAIN_TIMEOUT=1800` for longer training runs if needed.

Check the QGIS view builder on the same example dataset (no GPU needed):

```sh
python verify_qgis_view.py
```

Optional smoke test for Swin pretrained load (needs internet or a local Hugging Face cache):

```sh
python -c "from transformers import AutoModelForSemanticSegmentation; AutoModelForSemanticSegmentation.from_pretrained('openmmlab/upernet-swin-small'); print('Swin pretrained load OK')"
```

---

## Usage

### Training

Configuration file:  
`configs/example_configs/train_example_dataset.ini`

Run:
```sh
python src/ML_sdfi_fastai2/train.py --config configs/example_configs/train_example_dataset.ini
```

---

### Inference

Configuration file:  
`configs/example_configs/infer_example_dataset.ini`

Run:
```sh
python src/ML_sdfi_fastai2/infer.py --config configs/example_configs/infer_example_dataset.ini
```

---

### Evaluation

Configuration file (same as inference):  
`configs/example_configs/infer_example_dataset.ini`

Run:
```sh
python src/ML_sdfi_fastai2/eval.py --config configs/example_configs/infer_example_dataset.ini
```

Computes **pixel classification accuracy** on all labeled images listed in the benchmark set (non-ignored pixels only). Uses the same config as inference; does not write prediction GeoTIFFs or PDF reports.

---

### Reporting

Configuration file:  
`configs/example_configs/report_example_dataset.ini`

Run:
```sh
In order to analyse how well the model does on a dataset we can create a .pdf report with loss plots , confusion matrixes and example iamges and predictions

cd ../multi_channel_dataset_creation
python src/multi_channel_dataset_creation/geopackage_to_label_v2.py --geopackage example_dataset/labels/example_dataset_buildings.gpkg --input_folder example_dataset/data/splitted/rgb/ --output_folder example_dataset/buildings/splitted_buildings/ --background_value 0 --value_used_for_all_polygons 1
cd ../ML_sdfi_fastai2
python src/ML_sdfi_fastai2/report.py --config configs/example_configs/report_example_dataset.ini

If you get confusing errors when creating report it is often casued by a faulty .csv file 
check ../logs_and_models/example_dataset_iter_1/iter_1/logs/iter_1.csv 
This file should look like this

epoch,train_loss,valid_loss,valid_accuracy,time,lr_0,lr_1,lr_2
0,2.671426296234131,2.261967182159424,0.15685869753360748,00:07,8e-05,8e-05,8e-05
1,2.4981231689453125,1.2677741050720215,0.6439558863639832,00:06
...
...
9,3.6438961029052734,1.2790676355361938,0.6442530751228333,00:06,8.64737438191444e-05,8.64737438191444e-05,8.64737438191444e-05

```

---

### Inspecting a dataset in QGIS

Build one VRT per datasource (with overviews) plus a tileindex shapefile, so all tiles in `all.txt` can be browsed smoothly in QGIS, from Linux or Windows:

```sh
python -m ML_sdfi_fastai2.utils.build_qgis_view --config configs/example_configs/train_example_dataset.ini
```

Output goes to `<dataset root>/qgis_view/`. On a machine without an activated environment use `bash scripts/build_qgis_view.sh` with the same arguments. Datasets without a config, staged runs for large datasets, QGIS settings and known pitfalls: [docs/inspect_dataset_in_qgis.md](docs/inspect_dataset_in_qgis.md).

---

### Downloading and uploading models (Hugging Face)

Trained `.pth` models can be downloaded from or uploaded to [Hugging Face Hub](https://huggingface.co/). The default repo used by the scripts is [Danish-Agency-for-Cimate-Data/KDS_buildings](https://huggingface.co/Danish-Agency-for-Cimate-Data/KDS_buildings). The KDS models and datasets on Hugging Face are private. They are available for non-commercial use; email rajoh@kds.dk for access. The dependency `huggingface_hub` is included in the environment; ensure it is installed (`pip install huggingface_hub` if needed).

#### Download models from Hugging Face

Download one or all `.pth` model files from the repo into a local directory:

```sh
# Download all .pth files from the repo into a folder
python src/ML_sdfi_fastai2/download_models_from_huggingface.py \
  --output_dir /mnt/T/mnt/logs_and_models/bygningsudpegning

# Download a single model file
python src/ML_sdfi_fastai2/download_models_from_huggingface.py \
  --output_dir ./models \
  --model_file andringsudpegning_1km2benchmark_iter_73.pth
```

Options:
- `--repo_id`: Hugging Face repo (default: `Danish-Agency-for-Cimate-Data/KDS_buildings`)
- `--output_dir`: Local directory where files are saved (required)
- `--model_file`: If set, only this filename is downloaded; otherwise all `.pth` files in the repo are downloaded
- `--token_file`: Path to a file containing your Hugging Face token (for private repos). Default: `../laz-superpoint_transformer/hftoken_write.txt` relative to the project root

To use a downloaded model for inference, point your inference config’s `model_to_load` to the downloaded file, e.g. `.../bygningsudpegning/andringsudpegning_1km2benchmark_iter_73.pth`.

#### Upload models to Hugging Face

Upload models that were trained using `train.py` and whose configs live in a directory of `train_*.ini` files. The script reads each config’s `experiment_root` and `job_name`, finds the corresponding `{experiment_root}/{job_name}/models/{job_name}.pth`, and uploads it to the Hub:

```sh
# Upload all models from configs in the default config directory
python src/ML_sdfi_fastai2/upload_models_to_huggingface.py \
  --config_dir /mnt/T/mnt/config_files/bygnings_udpegning/2026_production/

# Dry run: only print what would be uploaded
python src/ML_sdfi_fastai2/upload_models_to_huggingface.py \
  --config_dir /mnt/T/mnt/config_files/bygnings_udpegning/2026_production/ \
  --dry_run
```

Options:
- `--config_dir`: Directory containing `train_*.ini` config files (default: `/mnt/T/mnt/config_files/bygnings_udpegning/2026_production`)
- `--token_file`: Path to a file containing your Hugging Face **write** token. Default: `../laz-superpoint_transformer/hftoken_write.txt` relative to the project root
- `--repo_id`: Target Hugging Face repo (default: `Danish-Agency-for-Cimate-Data/KDS_buildings`)
- `--dry_run`: List configs and model paths that would be uploaded without uploading

Only configs for which the corresponding `.pth` file exists are uploaded; others are skipped with a message.

---

## Documentation

- [docs/DSM_DTM_ndsm.md](docs/DSM_DTM_ndsm.md) — How DSM and DTM height channels are preprocessed (`height_mode` raw vs ndsm), including per-patch DTM centring and dataset-wide normalization.
- [docs/note_on_input_size.md](docs/note_on_input_size.md) — Crop, patch and overlap settings: why sizes must be multiples of 32, training vs inference size, and BatchNorm batch-size requirements.
- [docs/inspect_dataset_in_qgis.md](docs/inspect_dataset_in_qgis.md) — Building VRTs, overviews and a tileindex to browse a training dataset in QGIS (any tiled dataset, from a training config or explicit folders), QGIS settings, and the pitfalls the tool handles.

---

## Example Dataset

All example configuration files are compatible with the example dataset available at:  
👉 [https://github.com/Klimadatastyrelsen/multi_channel_dataset_creation](https://github.com/Klimadatastyrelsen/multi_channel_dataset_creation)

Class names are stored in use-case-specific `*_codes.txt` files in the sibling repo (not a single `codes.txt`):

| File | Use with |
|---|---|
| `example_dataset/labels/ground_surface_codes.txt` | `example_dataset_ground_surface.gpkg` and `create_dataset_example_dataset.ini` |
| `example_dataset/labels/building_codes.txt` | `example_dataset_buildings.gpkg` and building-mask workflows |

All example configs in this repo point `path_to_codes` at `ground_surface_codes.txt` because the example dataset is built from the ground-surface GeoPackage. For building-only segmentation, set `path_to_codes` to `building_codes.txt` instead.


