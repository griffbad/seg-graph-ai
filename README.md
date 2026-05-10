# seg-graph-ai

A pipeline for agglomeration of 3D electron microscopy supervoxel graphs.
A 3D CNN classifies each supervoxel contact edge as **merge** or **split**, using
EM image crops, binary supervoxel masks, and optional SAM4EM/affinity probability
channels.  The affinity features can come from the companion SAM4EM+LoRA affinity
head included in this repo.

## Repository layout

```
affinity/          SAM2+LoRA affinity package — model wrapper, dataset, trainer
graph/             Graph agglomeration CNN — config, model, dataset, training, inference
  template_config.py   safe public config template (copy to config.py and fill in paths)
  config.py            your local config (gitignored — never commit it)
  train.py             training entry point
  infer.py             full-volume inference entry point
  dataset.py           supervoxel edge crop dataset
  model.py             MergeSplitNet v1 (lightweight baseline)
  model_v2.py          MergeSplitNetV2 (stronger, with EDT and iso-Z blocks)
  augment.py           3D augmentation pipeline
  label.py             ground-truth edge labeling (MongoDB + ChunkedGraph)
  verify.py            dataset sanity checks
  compute_skeleton_features.py  optional skeleton tangent features
  rechunk_frags.py     utility: rechunk segmentation zarr for efficient I/O
  rechunk_predictions.py  utility: rechunk SAM4EM output zarr for efficient I/O
scripts/           Entry-point scripts: affinity training and full-volume prediction
notebooks/         Jupyter notebooks for prediction and alignment visualization
third_party/       Git submodule: SAM4EM upstream repo
```

## Dependencies

```bash
pip install -r requirements.txt
git submodule update --init --recursive
```

The submodule clones `https://github.com/Uzshah/SAM4EM.git` into
`third_party/sam4em_upstream/`.  Download the pretrained SAM2 checkpoint
(`sam2_hiera_base_plus.pt`) from Meta and place it at
`third_party/sam4em_upstream/pretrained_weights/sam2_hiera_base_plus.pt`.

## Graph agglomeration (main pipeline)

### Step 1 — Configure

```bash
cp graph/template_config.py graph/config.py
# Edit graph/config.py: fill in zarr paths, MongoDB URI, CAVEclient credentials,
# complete_root_ids, g2sv_npz_path, and world_offset_nm for each dataset.
```

`graph/config.py` is gitignored — never commit it.

### Step 2 — Build ground truth

```bash
python graph/label.py          # all datastacks in config.py
python graph/label.py --datastack my_dataset   # one dataset only
```

### Step 3 — Verify

```bash
python graph/verify.py
```

### Step 4 — Train

```bash
python graph/train.py [OPTIONS]
```

Checkpoints and TensorBoard logs are written to `cache/<dataset>/runs/`.

#### All training flags

**Training loop**

| Flag | Default | Description |
|---|---|---|
| `--n-iters N` | 10000 | Total training iterations |
| `--val-every N` | 500 | Run validation every N iterations |
| `--val-batches N` | 64 | Batches per validation pass |
| `--log-every N` | 10 | Log training loss every N iterations |
| `--batch-size N` | 16 | Batch size |
| `--grad-accum N` | 1 | Gradient accumulation steps |
| `--lr F` | 3e-4 | Peak learning rate (CosineAnnealingLR, decays to lr/20) |
| `--val-frac F` | 0.15 | Fraction of data held out for validation |
| `--num-workers N` | 8 | DataLoader workers |
| `--seed N` | 42 | Random seed |
| `--device DEVICE` | auto | e.g. `cuda:0`, `cuda:1`, `cpu` |
| `--merge-ratio F` | 1.0 | Merges per split in each chunk group (1.0 = 50/50; lower = closer to real prior) |
| `--pos-weight F` | None | BCE/focal positive class weight (use ~`n_split/n_merge` to correct for real class imbalance) |

**Checkpoint**

| Flag | Default | Description |
|---|---|---|
| `--checkpoint PATH` | None | Load weights from a `.pt` checkpoint |
| `--resume` | off | Resume training state (optimizer, scheduler, iteration) from checkpoint |

**Model architecture**

| Flag | Default | Description |
|---|---|---|
| `--model {v1,v2}` | v1 | `v1` = MergeSplitNet (lightweight), `v2` = MergeSplitNetV2 (stronger, recommended) |
| `--no-compile` | off | Disable `torch.compile` (faster startup, slower steady-state) |
| `--no-sym-swap` | off | Disable u↔v symmetry augmentation (v2 only) |
| `--iso-blocks N` | 1 | Number of isotropic Z-integration blocks in v2 encoder (0 = none) |
| `--contact-pool` | off | Contact-zone-weighted pooling instead of global average pooling (v2 only) |

**Input channels**

| Flag | Default | Description |
|---|---|---|
| `--no-sam4em` | off | Disable SAM4EM probability channel (removes it even if zarr configured) |
| `--no-affinity` | off | Disable affinity channels aff_x/y/z |
| `--aff-contact` | off | Append `aff_contact_x/y/z = aff * contact_zone` channels (requires affinity on) |
| `--sam-contact` | off | Append `sam_contact = sam4em * contact_zone` channel (requires SAM4EM on) |
| `--use-graph-features` | off | Enable scalar graph-feature MLP branch (merge score, degree, SV size) |
| `--use-skeleton-features` | off | Enable skeleton tangent features (requires pre-computed `edges_skeleton_feats.parquet`) |

**Geometry**

| Flag | Default | Description |
|---|---|---|
| `--contact-dilation-nm N` | 50 | Contact zone dilation radius in nm |
| `--crop-nm Z Y X` | 300 1280 1280 | Crop size in nm |

**Config file**

| Flag | Description |
|---|---|
| `--config PATH` | JSON file with default flag values; CLI flags override it |

#### Example commands

```bash
# Minimal 4-channel baseline (no SAM4EM, no affinities)
python graph/train.py \
  --model v2 --n-iters 50000 --device cuda:0 \
  --batch-size 64 --lr 3e-4 \
  --merge-ratio 1.0 --pos-weight 4.3 \
  --contact-pool --no-sam4em --no-affinity

# Full-channel run (with SAM4EM + affinities)
python graph/train.py \
  --model v2 --n-iters 50000 --device cuda:1 \
  --batch-size 64 --lr 3e-4 \
  --merge-ratio 1.0 --pos-weight 4.3 \
  --contact-pool

# With contact-masked affinity channels
python graph/train.py \
  --model v2 --n-iters 50000 --device cuda:0 \
  --batch-size 64 --lr 3e-4 \
  --contact-pool --aff-contact --sam-contact

# Resume from checkpoint
python graph/train.py \
  --checkpoint cache/my_dataset/runs/20250101_120000/last.pt \
  --resume --n-iters 100000 --device cuda:0
```

### Step 5 — Infer

```bash
python graph/infer.py --checkpoint cache/my_dataset/runs/.../best.pt \
    --all-edges-parquet cache/my_dataset/edges_labeled.parquet \
    --out cache/my_dataset/predictions.parquet \
    --device cuda:0

python graph/infer.py --help
```

#### infer.py flags

**Input mode (mutually exclusive, one required)**

| Flag | Description |
|---|---|
| `--parquet PATH` | Single chunk parquet for a quick test (no MongoDB needed) |
| `--all-edges-parquet PATH` | Full edges parquet (e.g. `edges_labeled.parquet`) |
| `--bbox z0,z1,y0,y1,x0,x1` | Voxel bounding box — queries MongoDB |

**Other flags**

| Flag | Default | Description |
|---|---|---|
| `--checkpoint PATH` | required | Path to `best.pt` from `train.py` |
| `--out PATH` | auto | Output parquet path (default: `<checkpoint_dir>/v6_predictions.parquet`) |
| `--batch-size N` | 128 | Inference batch size |
| `--device DEVICE` | `cuda` | PyTorch device string |

**Output columns** added to the edge table: `p_merge`, `p_merge_adj` (fragment-size adjusted), `n_vox_u`, `n_vox_v`, `brightness_u`, `brightness_v`, `low_confidence`.

## Channel layout

The model sees these channels after crop extraction and GPU-side contact zone
computation:

| Index | Name | Description |
|---|---|---|
| 0 | `raw` | Raw EM intensity, normalized [0,1] |
| 1 | `mask_u` | Binary mask of supervoxel u |
| 2 | `mask_v` | Binary mask of supervoxel v |
| 3 | `contact_zone` | Dilated intersection of mask_u and mask_v |
| 4 | `raw_sv` | raw × (mask_u ∪ mask_v) |
| 5 | `raw_contact` | raw × contact_zone |
| 6 | `sam4em` | SAM4EM membrane probability (if `USE_SAM4EM`) |
| 7-9 | `aff_x/y/z` | Affinity maps (if `USE_AFFINITY`) |
| 10-12 | `aff_contact_x/y/z` | aff × contact_zone (if `--aff-contact`) |
| 13 | `sam_contact` | sam4em × contact_zone (if `--sam-contact`) |

## Affinity training (SAM4EM)

```bash
PYTHONPATH=third_party/sam4em_upstream python scripts/train_affinity.py \
  --sam2_base_ckpt third_party/sam4em_upstream/pretrained_weights/sam2_hiera_base_plus.pt \
  --zarr_pairs_csv configs/zarr_pairs_example.csv \
  --img_size 384 --num_epochs 500 --encode_batch 6 \
  --base_lr 1e-4 --seg_weight 1.0 --aff_weight 1.0 \
  --log_dir runs --model_name my_run
```

Full-volume affinity prediction:

```bash
PYTHONPATH=third_party/sam4em_upstream python scripts/predict_fullvol.py \
  --checkpoint runs/my_run/models/best_weights/last.pth \
  --sam2_base_ckpt third_party/sam4em_upstream/pretrained_weights/sam2_hiera_base_plus.pt \
  --zarr_path /path/to/input.zarr --raw_key RAW \
  --out_zarr /path/to/output.zarr \
  --tile_size 200 --overlap 100 --encode_batch 8 \
  --device cuda:0 --n_workers 3

python scripts/predict_fullvol.py --help
```

#### predict_fullvol.py flags

**I/O**

| Flag | Default | Description |
|---|---|---|
| `--checkpoint PATH` | required | Trained SAM4EM-Affinity checkpoint (`.pth`) |
| `--sam2_base_ckpt PATH` | required | Pretrained SAM2 base checkpoint (`.pt`) |
| `--zarr_path PATH` | required | Input zarr store |
| `--raw_key KEY` | `raw` | Array key in the input zarr |
| `--out_zarr PATH` | required | Output zarr store |
| `--out_key KEY` | `pred` | Key for output arrays (`pred` and `pred_aff`) |

**Tiling**

| Flag | Default | Description |
|---|---|---|
| `--tile_size N` | 200 | XY tile size in pixels |
| `--overlap N` | 32 | Pixel overlap between tiles for seamless blending |
| `--block_size N` | 512 | XY accumulation block size (larger = more RAM, fewer zarr writes) |
| `--canvas_embed` | off | Embed small tiles in a zero-padded canvas instead of resizing |

**Inference**

| Flag | Default | Description |
|---|---|---|
| `--encode_batch N` | 8 | Z slices per encoder forward pass |
| `--z_axis N` | auto | Z axis index (default: smallest dimension) |
| `--device DEVICE` | `cuda:0` | PyTorch device string |
| `--n_workers N` | 1 | Parallel model instances on the GPU |
| `--no_amp` | off | Disable AMP mixed precision |
| `--no_compile` | off | Disable `torch.compile` |
| `--bias_sigma N` | 400 | Local bias correction filter radius in pixels (0 = disable) |
| `--overwrite` | off | Ignore existing progress and restart |

**Model (usually loaded from `settings.json` in the checkpoint dir)**

| Flag | Default | Description |
|---|---|---|
| `--lora N` | 100 | LoRA rank for the image encoder |
| `--double_mask` | off | Enable the second mask decoder head |
| `--mem_avg_parm F` | 0.1 | EMA coefficient for memory bank update |

## Data format

Input arrays are Zarr v2 stores:

- **Segmentation / fragments** — `uint64` array `(Z, Y, X)`, supervoxel IDs
- **Raw EM** — `uint8` or `uint16` array `(Z, Y, X)`
- **SAM4EM predictions** — `uint8` array `(Z, Y, X)`, probability × 255
- **Affinity** — `uint8` array `(3, Z, Y, X)`, affinity × 255 per axis

**zarr_pairs CSV** (for affinity training):

```
raw_zarr,label_zarr[,raw_key,label_key,raw_z_axis,label_z_axis]
```

Minimal (keys default to `RAW` / `frags`, z-axis defaults to `0`):

```
/path/to/raw.zarr,/path/to/labels.zarr
```

Full example:

```
/data/raw.zarr,/data/labels.zarr,RAW,frags,0,0
```
