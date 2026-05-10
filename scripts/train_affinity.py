# -*- coding: utf-8 -*-
"""
SAM4EM + AffinityHead training entry point.

Usage:
    python main.py \
        --sam2_base_ckpt /path/to/sam2_hiera_base_plus.pt \
        --zarr_pairs_csv /path/to/zarr_pairs.csv \
        --img_size 384 --num_epochs 150 \
        --seg_weight 1.0 --aff_weight 0.3 \
        --log_dir tmp --model_name sam4em_affinity
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from sam4em_affinity.trainer import AffinityTrainer


def get_args_parser():
    p = argparse.ArgumentParser("SAM4EM-Affinity training", add_help=True)

    # ── model ──────────────────────────────────────────────────────────────
    p.add_argument("--sam2_base_ckpt", required=True, type=str,
                   help="Path to pretrained SAM2 base checkpoint (.pt)")
    p.add_argument("--load_weights_dir", default=None, type=str,
                   help="Resume from a SAM4EM checkpoint. AffinityHead always trains from scratch.")
    p.add_argument("--img_size",      default=384,  type=int,
                   help="SAM image resolution. Must match the base checkpoint (default: 384).")
    p.add_argument("--lora",          default=100,  type=int,
                   help="LoRA rank for the image encoder (default: 100).")
    p.add_argument("--double_mask",   default=True, type=lambda x: x.lower() != "false",
                   help="Use a second mask decoder head (hint mask). true/false (default: true).")
    p.add_argument("--mem_slot",      default=8,    type=int,
                   help="Number of memory slots in the recurrent memory bank (default: 8).")
    p.add_argument("--mem_avg_parm",  default=0.3,  type=float,
                   help="EMA coefficient for memory bank update (default: 0.3).")
    p.add_argument("--torch_compile", action="store_true", default=False,
                   help="Enable torch.compile on the image encoder (may hang on first trace).")
    p.add_argument("--aff_mid_channels", default=128, type=int,
                   help="Hidden channels in the AffinityHead residual blocks (default: 128).")

    # ── training ───────────────────────────────────────────────────────────
    p.add_argument("--model_name",    default="sam4em_affinity", type=str,
                   help="Run name. Checkpoints and TensorBoard logs go to <log_dir>/<model_name>/.")
    p.add_argument("--num_epochs",    default=150,  type=int,
                   help="Total training epochs.")
    p.add_argument("--start_epoch",   default=0,    type=int,
                   help="Epoch to start from (use with --load_weights_dir to resume).")
    p.add_argument("--encode_batch",  default=6,    type=int,
                   help="Slices per optimizer step. The image encoder + affinity head run "
                        "on all slices in one batched forward pass; the mask decoder then "
                        "loops sequentially, updating prev_mask after each slice. This "
                        "matches inference exactly and gives the throughput of batch training "
                        "with correct recurrent memory continuity. Default: 6.")
    p.add_argument("--batch_size",    default=None, type=int,
                   help="Deprecated alias for --encode_batch. Use --encode_batch instead.")
    p.add_argument("--base_lr",       default=1e-4, type=float,
                   help="Peak learning rate after warmup (default: 1e-4).")
    p.add_argument("--dice_parm",     default=0.5,  type=float,
                   help="Weight of Dice vs BCE in seg loss (0=pure BCE, 1=pure Dice)")
    p.add_argument("--mask1_parm",    default=0.5,  type=float,
                   help="Weight of primary vs hint mask loss (double_mask only)")
    p.add_argument("--use_two_mask",  action="store_true", default=False,
                   help="Blend pred_mask+pred_hint for next-step memory seed (double_mask only)")
    p.add_argument("--seg_weight",    default=1.0,  type=float,
                   help="Multiplier on segmentation loss")
    p.add_argument("--aff_weight",    default=0.3,  type=float,
                   help="Multiplier on affinity loss (ramped from 0 over aff_warmup_epochs)")
    p.add_argument("--aff_warmup_epochs", default=50, type=int,
                   help="Epochs to linearly ramp aff_weight from 0 to target. 0=no ramp.")
    p.add_argument("--threshold",     default=0.5,  type=float,
                   help="Sigmoid threshold for binary prediction and memory seed")

    # ── AMP ────────────────────────────────────────────────────────────────
    p.add_argument("--amp",    action="store_true",  default=False,
                   help="Enable AMP mixed precision (risk of NaN in ViT attention)")
    p.add_argument("--no_amp", action="store_false", dest="amp")

    # ── loss options ───────────────────────────────────────────────────────
    p.add_argument("--focal_gamma",          default=0.0,  type=float,
                   help="Focal loss gamma. 0=disabled (plain BCE). Try 2.0 for class imbalance.")
    p.add_argument("--focal_alpha",          default=0.25, type=float,
                   help="Focal loss alpha (foreground weight). Used only if focal_gamma > 0.")
    p.add_argument("--boundary_loss_weight", default=0.0,  type=float,
                   help="Extra weight on boundary pixels in BCE. 0=disabled.")
    p.add_argument("--aff_boundary_weight",  default=2.0,  type=float,
                   help="Upweight factor for boundary pixels (aff_gt=0) in affinity BCE. "
                        "Counters majority-class bias toward predicting all-same-object.")

    # ── LR schedule ────────────────────────────────────────────────────────
    p.add_argument("--warmup",        action="store_true",  default=True,
                   help="Use cosine LR with linear warmup")
    p.add_argument("--no_warmup",     action="store_false", dest="warmup")
    p.add_argument("--warmup_period", default=150, type=int,
                   help="Warmup duration in steps (converted to epochs internally)")

    # ── memory reset ───────────────────────────────────────────────────────
    p.add_argument("--p_mem_reset",   default=0.0,  type=float,
                   help="Probability of random mid-sequence memory reset per batch. "
                        "Improves cold-start robustness at volume boundaries. Try 0.05–0.1.")

    # ── device / workers ───────────────────────────────────────────────────
    p.add_argument("--device",              default="cuda", type=str,
                   help="PyTorch device string, e.g. cuda:0 or cpu.")
    p.add_argument("--num_workers",         default=4,    type=int,
                   help="DataLoader worker processes (default: 4).")
    p.add_argument("--pin_mem",             action="store_true",  default=True,
                   help="Pin DataLoader memory for faster H2D transfers (default: on).")
    p.add_argument("--no_pin_mem",          action="store_false", dest="pin_mem")
    p.add_argument("--persistent_workers",  action="store_true",  default=False,
                   help="Keep DataLoader workers alive across epochs (reduces startup overhead).")
    p.add_argument("--prefetch_factor",     default=2,    type=int,
                   help="Batches prefetched per worker (default: 2).")
    p.add_argument("--seed",                default=2024, type=int,
                   help="Global random seed for reproducibility.")

    # ── checkpointing ──────────────────────────────────────────────────────
    p.add_argument("--checkpoint_every", default=50, type=int,
                   help="Save epoch_NNNN.pth every N epochs. 0=disable.")

    # ── logging ────────────────────────────────────────────────────────────
    p.add_argument("--log_dir",           default="tmp", type=str,
                   help="Root directory for checkpoints and TensorBoard logs.")
    p.add_argument("--log_frequency",     default=100,   type=int,
                   help="Print train loss every N optimizer steps.")
    p.add_argument("--tb_image_every",    default=5,     type=int,
                   help="Log val prediction images to TensorBoard every N epochs. 0=disable.")
    p.add_argument("--enable_tensorboard", action="store_true",  default=True,
                   help="Write TensorBoard summaries (default: on).")
    p.add_argument("--no_tensorboard",    action="store_false",  dest="enable_tensorboard")

    # ── zarr data ──────────────────────────────────────────────────────────
    p.add_argument("--zarr_path",         default=None, type=str,
                   help="Single zarr store path (alternative to --zarr_pairs_csv for one dataset).")
    p.add_argument("--zarr_pairs_csv",    default=None, type=str,
                   help="CSV with columns: raw_zarr, label_zarr [, raw_key, label_key, raw_z_axis, label_z_axis]")
    p.add_argument("--zarr_raw_key",      default="RAW",   type=str,
                   help="Zarr array key for raw EM data (default: RAW).")
    p.add_argument("--zarr_label_key",    default="LABEL", type=str,
                   help="Zarr array key for instance-ID labels (default: LABEL).")
    p.add_argument("--zarr_train_split",  default=0.9,  type=float,
                   help="Fraction of Z slices used for training; remainder is validation (default: 0.9).")
    p.add_argument("--zarr_raw_z_axis",   default=-1,   type=int,
                   help="Z axis index in the raw array. -1=auto-detect as the smallest dimension.")
    p.add_argument("--zarr_label_z_axis", default=-1,   type=int,
                   help="Z axis index in the label array. -1=auto-detect.")
    p.add_argument("--canvas_crop_size",  default=256,  type=int,
                   help="For slices larger than img_size, randomly crop this many pixels before canvas placement.")

    # ── augmentation ───────────────────────────────────────────────────────
    p.add_argument("--aug_p_rot_flip",          default=0.75, type=float,
                   help="Probability of random 90° rotation + axis flip (default: 0.75).")
    p.add_argument("--aug_p_rotate",            default=0.50, type=float,
                   help="Probability of random ±20° continuous rotation (default: 0.50).")
    p.add_argument("--aug_p_affine",            default=0.45, type=float,
                   help="Probability of random affine warp (default: 0.45).")
    p.add_argument("--aug_p_elastic",           default=0.32, type=float,
                   help="Probability of elastic deformation (default: 0.32).")
    p.add_argument("--aug_p_enhance",           default=0.45, type=float,
                   help="Probability of brightness/contrast enhancement (default: 0.45).")
    p.add_argument("--aug_p_motion_blur",       default=0.30, type=float,
                   help="Probability of motion blur (default: 0.30).")
    p.add_argument("--aug_p_salt_pepper",       default=0.35, type=float,
                   help="Probability of salt-and-pepper noise (default: 0.35).")
    p.add_argument("--aug_p_cutout",            default=0.35, type=float,
                   help="Probability of random rectangular cutout (default: 0.35).")
    p.add_argument("--aug_p_defect",            default=0.45, type=float,
                   help="Probability of EM-specific defect simulation (default: 0.45).")
    p.add_argument("--aug_p_hist_match",        default=0.40, type=float,
                   help="Probability of histogram matching between slices (default: 0.40).")
    p.add_argument("--aug_p_aniso_blur",        default=0.30, type=float,
                   help="Probability of anisotropic (Z-like) blur (default: 0.30).")
    p.add_argument("--aug_aniso_blur_sigma_max",default=2.0,  type=float,
                   help="Max sigma for anisotropic blur (default: 2.0).")
    p.add_argument("--aug_sp_amount_min",       default=0.01, type=float,
                   help="Min salt-and-pepper noise fraction (default: 0.01).")
    p.add_argument("--aug_sp_amount_max",       default=0.06, type=float,
                   help="Max salt-and-pepper noise fraction (default: 0.06).")
    p.add_argument("--aug_cutout_min_holes",    default=1,    type=int,
                   help="Min number of cutout rectangles (default: 1).")
    p.add_argument("--aug_cutout_max_holes",    default=6,    type=int,
                   help="Max number of cutout rectangles (default: 6).")
    p.add_argument("--aug_cutout_min_ratio",    default=0.05, type=float,
                   help="Min cutout size as fraction of image side (default: 0.05).")
    p.add_argument("--aug_cutout_max_ratio",    default=0.25, type=float,
                   help="Max cutout size as fraction of image side (default: 0.25).")
    p.add_argument("--aug_defect_strength",     default=0.5,  type=float,
                   help="Intensity of EM defect simulation (default: 0.5).")
    p.add_argument("--overlap_crop",            action="store_true",  default=True,
                   help="Use overlap-aware crop to ensure membrane edges appear near canvas boundary (default: on).")
    p.add_argument("--no_overlap_crop",         action="store_false", dest="overlap_crop")
    p.add_argument("--overlap_crop_scale_min",  default=0.6,  type=float,
                   help="Min scale for overlap-aware crop (default: 0.6).")
    p.add_argument("--overlap_crop_scale_max",  default=1.0,  type=float,
                   help="Max scale for overlap-aware crop (default: 1.0).")
    p.add_argument("--overlap_edge_prob",       default=0.15, type=float,
                   help="Probability of placing a membrane edge at the canvas boundary (default: 0.15).")

    return p


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_device(args.device)

    trainer = AffinityTrainer(args)
    trainer.train()


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    if args.batch_size is not None:
        print(f"[warn] --batch_size is deprecated; use --encode_batch instead. "
              f"Mapping encode_batch={args.batch_size}.")
        args.encode_batch = args.batch_size
    main(args)
