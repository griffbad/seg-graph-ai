"""
# Copy this file to config.py and fill in your values.
# graph/config.py is gitignored — this template is the safe public version.
config.py — v6 configuration.

Two sections:
  1. DATASTACKS — one DatastackConfig per EM dataset (zarrs, MongoDB, CG, roots).
     Add new datasets here; everything else is hands-off.

  2. Training params — crop geometry, augmentation, label weights, etc.
     Shared across all datastacks so the model sees a consistent input space.

Adding a new datastack
──────────────────────
Append a new DatastackConfig(...) to DATASTACKS.  Required fields:

    name              short identifier, used as the cache subdirectory name
    seg_zarr_path     zarr with uint64 fragment IDs
    raw_zarr_path     zarr with raw EM image
    mongo_db          MongoDB database name
    cg_datastack      CAVEclient datastack name
    cg_server         CAVEclient server URL
    complete_root_ids list of fully-proofread root IDs (ground truth source)
    g2sv_npz_path     ids_to_graphene_ranges.npz for graphene→sv ID mapping
    world_offset_nm   (z, y, x) physical origin of this dataset in nm

Everything else has sensible defaults (see DatastackConfig below).

Channel flags
─────────────
USE_SAM4EM and USE_AFFINITY are global — they control the model's input channels
and must be the same for all datastacks.  If a specific dataset doesn't have
sam4em or affinity zarrs (sam4em_zarr_path=None), that channel is zero-filled
for its crops.  This keeps N_CHANNELS constant across the full training set.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DatastackConfig
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class DatastackConfig:
    # ── identity ──────────────────────────────────────────────────────────────
    name: str               # short label; used as cache subdirectory

    # ── segmentation (frag) zarr ──────────────────────────────────────────────
    seg_zarr_path:  Path
    seg_zarr_array: str = "frags"

    # ── raw EM zarr ───────────────────────────────────────────────────────────
    raw_zarr_path:  Path = Path("")
    raw_zarr_array: str = "RAW"
    raw_offset_vx:  tuple = (0, 0, 0)   # raw_index = seg_index + raw_offset_vx

    # ── SAM4EM probability zarr (optional) ────────────────────────────────────
    sam4em_zarr_path:  Optional[Path] = None
    sam4em_zarr_array: str   = "probs"
    sam4em_offset_vx:  tuple = (0, 0, 0)

    # ── affinity zarr (optional) ──────────────────────────────────────────────
    aff_zarr_path:  Optional[Path] = None
    aff_zarr_array: str   = "affinity"
    aff_offset_vx:  tuple = (0, 0, 0)

    # ── MongoDB ───────────────────────────────────────────────────────────────
    mongo_uri:      str = "mongodb://localhost:27017"
    mongo_db:       str = ""
    mongo_sv_col:   str = "nodes"
    mongo_edge_col: str = "edges_hist_quant_25"

    # ── MongoDB field names (in case schema differs between datasets) ─────────
    sv_field_id:   str = "id"
    sv_field_cx:   str = "center_x"
    sv_field_cy:   str = "center_y"
    sv_field_cz:   str = "center_z"
    sv_field_size: str = ""           # voxel count field; "" = not in MongoDB
    edge_field_u:            str = "u"
    edge_field_v:            str = "v"
    edge_field_score:        str = "merge_score"
    edge_field_agglomerated: str = "agglomerated"

    # ── ChunkedGraph ──────────────────────────────────────────────────────────
    cg_datastack:  str  = ""
    cg_server:     str  = ""
    cg_credentials: Path = Path("")

    # ── ground truth ──────────────────────────────────────────────────────────
    complete_root_ids: list = field(default_factory=list)
    g2sv_npz_path:     Path = Path("")

    # ── coordinate system ─────────────────────────────────────────────────────
    # world_offset_nm: physical (z, y, x) origin of this dataset.
    # nm → voxel: vx = (nm - world_offset_nm) / voxel_res_nm
    # voxel_res_nm is inherited from the global VOXEL_RES_NM below.
    world_offset_nm: tuple = (0, 0, 0)

    # ── labeling filters (applied during label.py edge extraction) ───────────
    min_voxels:       Optional[int]   = None   # drop SVs with fewer voxels
    min_edge_count:   Optional[int]   = None   # drop SVs appearing in fewer edges
    min_contact_dist: Optional[float] = None   # drop SVs with centroid closer than D vx to contact

    # ── output ────────────────────────────────────────────────────────────────
    @property
    def output_dir(self) -> Path:
        return BASE_OUTPUT_DIR / self.name


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATASTACKS — add new datasets here
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DATASTACKS: list[DatastackConfig] = [

    DatastackConfig(
        name            = "my_dataset",

        seg_zarr_path   = Path("/path/to/your/data/frags.zarr"),
        seg_zarr_array  = "frags",

        raw_zarr_path   = Path("/path/to/your/data/raw.zarr"),
        raw_zarr_array  = "RAW",
        raw_offset_vx   = (0, 0, 0),

        sam4em_zarr_path  = Path("/path/to/your/data/pred.zarr"),
        sam4em_zarr_array = "pred",
        sam4em_offset_vx  = (0, 0, 0),

        aff_zarr_path   = Path("/path/to/your/data/pred.zarr"),
        aff_zarr_array  = "pred_aff",
        aff_offset_vx   = (0, 0, 0),

        mongo_uri       = "mongodb://localhost:27017",
        mongo_db        = "my_dataset_db",
        mongo_sv_col    = "nodes",
        mongo_edge_col  = "edges_hist_quant_25",

        cg_datastack    = "my_datastack",
        cg_server       = "https://your-server.example.com",
        cg_credentials  = Path("/path/to/your/data/credentials.json"),

        complete_root_ids = [],

        g2sv_npz_path   = Path("/path/to/your/data/ids_to_graphene_ranges.npz"),
        world_offset_nm = (0, 0, 0),
    ),

    # ── add more datasets below ───────────────────────────────────────────────
    # DatastackConfig(
    #     name            = "my_other_dataset",
    #     seg_zarr_path   = Path("/mnt/.../frags.zarr"),
    #     raw_zarr_path   = Path("/mnt/.../raw.zarr"),
    #     mongo_db        = "my_other_db",
    #     cg_datastack    = "my_other_datastack",
    #     cg_server       = "https://...",
    #     cg_credentials  = Path("/mnt/.../credentials.json"),
    #     complete_root_ids = [...],
    #     g2sv_npz_path   = Path("/mnt/.../ids_to_graphene_ranges.npz"),
    #     world_offset_nm = (0, 0, 0),
    # ),

]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Global output directory
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

BASE_OUTPUT_DIR = Path("./cache")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Global training parameters — shared across all datastacks
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Voxel resolution — assumed the same for all datasets.
# If a dataset has a different resolution, it should be resampled beforehand.
VOXEL_RES_NM = (50, 10, 10)

# Crop size in physical space → voxels via VOXEL_RES_NM.
# Z=6 vx (300 nm), XY=128 vx (1280 nm).
PHYSICAL_CROP_NM = (300, 1280, 1280)

# Contact zone dilation — isotropic in physical (nm) space.
CONTACT_DILATION_NM = 50

# Channel flags — must be consistent across all datastacks.
# If a dataset lacks the zarr, that channel is zero-filled for its crops.
USE_SAM4EM    = any(ds.sam4em_zarr_path is not None for ds in DATASTACKS)
USE_AFFINITY  = any(ds.aff_zarr_path   is not None for ds in DATASTACKS)
# Affinity channels masked to the contact zone (aff_x/y/z * contact_zone).
# Only meaningful when USE_AFFINITY=True. Default off; enable with --aff-contact.
USE_AFF_CONTACT = False
# SAM4EM channel masked to the contact zone (sam4em * contact_zone).
# Only meaningful when USE_SAM4EM=True. Default off; enable with --sam-contact.
USE_SAM_CONTACT = False

# Scalar graph-feature MLP (degree, size asymmetry, merge score).
# Toggle here to enable/disable the side-branch; model head adjusts automatically.
USE_GRAPH_FEATURES = False
GRAPH_FEATURE_DIM  = 7   # merge_score, log_deg_u, log_deg_v, deg_asym,
                          # log_size_u, log_size_v, size_asym
                          # (last 3 are 0 when sv_field_size is not configured)

# Skeleton tangent features (computed by compute_skeleton_features.py pre-training).
# Adds 6 more scalars: tangent_dot, tangent_dot_abs, dist_contact_u, dist_contact_v,
# tangent_valid_u, tangent_valid_v.
# Set to True only after running compute_skeleton_features.py.
USE_SKELETON_FEATURES = False
SKELETON_FEATURE_DIM  = 6
SKELETON_FEATS_PATH   = BASE_OUTPUT_DIR / "my_dataset" / "edges_skeleton_feats.parquet"

# Total feature vector length seen by the model's graph-feature MLP branch.
TOTAL_GRAPH_FEATURE_DIM = GRAPH_FEATURE_DIM + (SKELETON_FEATURE_DIM if USE_SKELETON_FEATURES else 0)

# Pipeline parallelism
PIPELINE_WORKERS = 16

# Dev caps (set to None for full runs)
MAX_NODES = None
MAX_EDGES = None

# Cap on complete_internal edges per root to prevent a single large neuron
# from dominating the training set.
MAX_COMPLETE_INTERNAL_PER_ROOT = 11_000

# BCE sample weights per label source
WEIGHT_CG_EXPLICIT       = 1.0
WEIGHT_COMPLETE_INTERNAL = 1.0
WEIGHT_COMPLETE_BOUNDARY = 1.0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Derived — do not edit
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CROP_SHAPE_VX = tuple(
    int(np.round(p / r))
    for p, r in zip(PHYSICAL_CROP_NM, VOXEL_RES_NM)
)

# Anisotropic ellipsoid structuring element for contact_zone dilation.
_dz  = max(1, int(np.round(CONTACT_DILATION_NM / VOXEL_RES_NM[0])))
_dxy = max(1, int(np.round(CONTACT_DILATION_NM / VOXEL_RES_NM[1])))
_sz, _sxy = 2 * _dz + 1, 2 * _dxy + 1
CONTACT_STRUCT = np.zeros((_sz, _sxy, _sxy), dtype=bool)
for _iz in range(_sz):
    for _iy in range(_sxy):
        for _ix in range(_sxy):
            if ((_iz-_dz)/_dz)**2 + ((_iy-_dxy)/_dxy)**2 + ((_ix-_dxy)/_dxy)**2 <= 1.0:
                CONTACT_STRUCT[_iz, _iy, _ix] = True

# Convenience: single-datastack backwards-compat aliases (used by infer_v6.py
# when called with --datastack flag, default = first in list)
_PRIMARY = DATASTACKS[0]

# Legacy flat names still imported by some files — all resolve to the primary
# datastack.  New code should use DatastackConfig attributes directly.
SEG_ZARR_PATH    = _PRIMARY.seg_zarr_path
SEG_ZARR_ARRAY   = _PRIMARY.seg_zarr_array
RAW_ZARR_PATH    = _PRIMARY.raw_zarr_path
RAW_ZARR_ARRAY   = _PRIMARY.raw_zarr_array
RAW_OFFSET_VX    = _PRIMARY.raw_offset_vx
SAM4EM_ZARR_PATH  = _PRIMARY.sam4em_zarr_path
SAM4EM_ZARR_ARRAY = _PRIMARY.sam4em_zarr_array
SAM4EM_OFFSET_VX  = _PRIMARY.sam4em_offset_vx
AFF_ZARR_PATH    = _PRIMARY.aff_zarr_path
AFF_ZARR_ARRAY   = _PRIMARY.aff_zarr_array
AFF_OFFSET_VX    = _PRIMARY.aff_offset_vx
MONGO_URI        = _PRIMARY.mongo_uri
MONGO_DB         = _PRIMARY.mongo_db
MONGO_SV_COL     = _PRIMARY.mongo_sv_col
MONGO_EDGE_COL   = _PRIMARY.mongo_edge_col
SV_FIELD_ID      = _PRIMARY.sv_field_id
SV_FIELD_CX      = _PRIMARY.sv_field_cx
SV_FIELD_CY      = _PRIMARY.sv_field_cy
SV_FIELD_CZ      = _PRIMARY.sv_field_cz
SV_FIELD_SIZE    = _PRIMARY.sv_field_size
EDGE_FIELD_U             = _PRIMARY.edge_field_u
EDGE_FIELD_V             = _PRIMARY.edge_field_v
EDGE_FIELD_SCORE         = _PRIMARY.edge_field_score
EDGE_FIELD_AGGLOMERATED  = _PRIMARY.edge_field_agglomerated
CG_DATASTACK     = _PRIMARY.cg_datastack
CG_SERVER        = _PRIMARY.cg_server
CG_CREDENTIALS   = _PRIMARY.cg_credentials
COMPLETE_ROOT_IDS = _PRIMARY.complete_root_ids
G2SV_NPZ_PATH    = _PRIMARY.g2sv_npz_path
WORLD_OFFSET_NM  = _PRIMARY.world_offset_nm
OUTPUT_DIR       = _PRIMARY.output_dir
