# -*- coding: utf-8 -*-
"""
AffinityTrainer: trains SamAffinityWrapper with a joint segmentation + affinity loss.

Loss:
    total = seg_weight  * (bce + dice)
          + aff_weight  * bce_affinity   (ramped from 0 over aff_warmup_epochs)
          [+ (1-mask1_parm) * hint_loss  if double_mask]

Upstream features ported from trainer_sam4em:
  - AMP disabled by default (ViT attention NaN overflow under fp16); enable with --amp
  - NaN/Inf loss detection + skip + optimizer state scrub + AMP scale halving
  - AMP hard scale cap at _max_scale
  - Memory bank zero at epoch start + sub-dataset boundaries
  - Random mid-sequence memory reset (p_mem_reset) for cold-start robustness
  - memory.clamp_(-10, 10) before every forward
  - Cosine LR scheduler with optional warmup
  - Boundary-weighted loss (boundary_loss_weight arg)
  - Focal loss support (focal_gamma / focal_alpha)
  - double_mask / use_two_mask support
  - Balanced ImageNet normalization
  - Full TensorBoard scalars: train + val metrics
  - settings.json saved at startup
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Optional

import matplotlib.cm as _cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ── upstream imports ──────────────────────────────────────────────────────────
# third_party/sam4em_upstream/ is populated by: git submodule update --init --recursive
SAM4EM_DIR = Path(__file__).parent.parent / "third_party" / "sam4em_upstream"
if str(SAM4EM_DIR) not in sys.path:
    sys.path.insert(0, str(SAM4EM_DIR))

from sam2.build_sam import build_sam                        # noqa: E402
from LoRa_image_encoder2 import LoRA_Sam as LoRA_Sam2      # noqa: E402
from dataset_loader import RandomGenerator                   # noqa: E402
from metric import Evaluator                                 # noqa: E402

from .affinity_head import AffinityHead                     # noqa: E402
from .sam_affinity_wrapper import SamAffinityWrapper        # noqa: E402
from .affinity_dataset import build_affinity_datasets       # noqa: E402

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


# ── losses ────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        preds = torch.sigmoid(logits.float())
        targets = targets.float().view(-1)
        preds = preds.view(-1)
        inter = (preds * targets).sum()
        return 1 - (2 * inter + self.smooth) / (preds.sum() + targets.sum() + self.smooth)


class FocalLoss(nn.Module):
    """Sigmoid focal loss for binary segmentation.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    gamma=0 reduces to weighted BCE.
    alpha weights the foreground class; (1-alpha) weights background.
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        targets = targets.float()
        if logits.dim() == 4:
            logits = logits.squeeze(1)
        if targets.dim() == 4:
            targets = targets.squeeze(1)
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        focal_weight = alpha_t * (1 - p_t.clamp(max=1 - 1e-6)) ** self.gamma
        return (focal_weight * bce).mean()


# ── trainer ───────────────────────────────────────────────────────────────────

class AffinityTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        self._build_model()
        self._build_datasets()
        self._build_optimizer()
        self._build_losses()
        self._setup_logging()

        self.epoch = args.start_epoch
        self.best_iou = 0.0
        self.args_aff_weight = args.aff_weight  # target weight after warmup

    # ── model ─────────────────────────────────────────────────────────────────

    def _build_model(self):
        args = self.args
        sam_base = build_sam(
            checkpoint_sam2=args.sam2_base_ckpt,
            is_double_masking=args.double_mask,
            img_size=args.img_size,
            num_classes=1,
            mem_slot=args.mem_slot,
            mem_avg_parm=args.mem_avg_parm,
        )
        lora_sam = LoRA_Sam2(sam_base, args.lora)
        aff_mid = getattr(args, "aff_mid_channels", 128)
        aff_head = AffinityHead(in_channels=256, mid_channels=aff_mid, n_dirs=3)
        self.model = SamAffinityWrapper(lora_sam, aff_head).to(self.device)

        # Explicitly move all registered buffers (memory bank etc.) to device
        for name, buf in self.model.named_buffers():
            if buf.device != self.device:
                buf.data = buf.data.to(self.device)

        use_compile = getattr(args, "torch_compile", False)
        if use_compile:
            try:
                self.model = torch.compile(self.model, dynamic=True)
                print("torch.compile enabled.")
            except Exception as e:
                print(f"torch.compile skipped: {e}")

        if args.load_weights_dir:
            ckpt = torch.load(args.load_weights_dir, map_location="cpu", weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            print(f"Loaded weights from {args.load_weights_dir}")
            print(f"  Missing keys  : {len(missing)}   Unexpected: {len(unexpected)}")

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {n_params:,}")

    # ── datasets ──────────────────────────────────────────────────────────────

    def _build_datasets(self):
        args = self.args

        transform_train = RandomGenerator(
            output_size=[args.img_size, args.img_size],
            low_res=[args.img_size // 4, args.img_size // 4],
            mod=True,
            norm_type="balanced",
            p_rot_flip=getattr(args, "aug_p_rot_flip", 0.75),
            p_rotate=getattr(args, "aug_p_rotate", 0.50),
            p_affine=getattr(args, "aug_p_affine", 0.45),
            p_elastic=getattr(args, "aug_p_elastic", 0.32),
            p_enhance=getattr(args, "aug_p_enhance", 0.45),
            p_motion_blur=getattr(args, "aug_p_motion_blur", 0.30),
            p_salt_pepper=getattr(args, "aug_p_salt_pepper", 0.35),
            p_cutout=getattr(args, "aug_p_cutout", 0.35),
            p_defect=getattr(args, "aug_p_defect", 0.45),
            p_hist_match=getattr(args, "aug_p_hist_match", 0.0),
            p_aniso_blur=getattr(args, "aug_p_aniso_blur", 0.0),
            aniso_blur_sigma_max=getattr(args, "aug_aniso_blur_sigma_max", 2.0),
            salt_pepper_amount_min=getattr(args, "aug_sp_amount_min", 0.01),
            salt_pepper_amount_max=getattr(args, "aug_sp_amount_max", 0.06),
            cutout_min_holes=getattr(args, "aug_cutout_min_holes", 1),
            cutout_max_holes=getattr(args, "aug_cutout_max_holes", 6),
            cutout_min_ratio=getattr(args, "aug_cutout_min_ratio", 0.05),
            cutout_max_ratio=getattr(args, "aug_cutout_max_ratio", 0.25),
            defect_strength=getattr(args, "aug_defect_strength", 0.5),
            overlap_crop=bool(getattr(args, "overlap_crop", True)),
            overlap_crop_scale_min=float(getattr(args, "overlap_crop_scale_min", 0.6)),
            overlap_crop_scale_max=float(getattr(args, "overlap_crop_scale_max", 1.0)),
            overlap_edge_prob=float(getattr(args, "overlap_edge_prob", 0.15)),
        )
        transform_val = RandomGenerator(
            output_size=[args.img_size, args.img_size],
            low_res=[args.img_size // 4, args.img_size // 4],
            mod=False,
            norm_type="balanced",
        )

        train_ds, val_ds = build_affinity_datasets(args, transform_train, transform_val)

        # DataLoader always yields one slice at a time (batch_size=1).
        # encode_batch slices are accumulated in the train loop and passed together
        # through the image encoder, then decoded sequentially with correct prev_mask
        # propagation — matching inference exactly.
        loader_kwargs = dict(
            batch_size=1,
            shuffle=False,      # Z-order must be preserved for Z-affinity
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )
        if args.num_workers > 0:
            loader_kwargs["persistent_workers"] = bool(getattr(args, "persistent_workers", False))
            loader_kwargs["prefetch_factor"]     = int(getattr(args, "prefetch_factor", 2))

        self.train_loader = DataLoader(train_ds, **loader_kwargs)
        self.val_loader   = DataLoader(
            val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=args.pin_mem,
        )
        print(f"Train slices: {len(train_ds)}  Val slices: {len(val_ds)}")

    # ── optimizer + scheduler ─────────────────────────────────────────────────

    def _build_optimizer(self):
        args = self.args
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=args.base_lr,
            weight_decay=1e-4,
        )

        # AMP: disabled by default — ViT attention produces persistent NaN overflow
        # in fp16 that no scale strategy fully prevents. Enable with --amp.
        self.use_amp = getattr(args, "amp", False)
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=self.use_amp,
            init_scale=2**14,
            growth_factor=1.5,
            growth_interval=200,
        )
        self._max_scale = 65536.0

        warmup = getattr(args, "warmup", True)
        warmup_period = getattr(args, "warmup_period", 150)  # steps
        if warmup and len(self.train_loader) > 0:
            warmup_epochs = max(1, int(warmup_period / len(self.train_loader)))
            self.scheduler = _CosineWithWarmup(
                self.optimizer,
                warmup_epochs=warmup_epochs,
                total_epochs=args.num_epochs,
                min_lr=1e-6,
                warmup_start_lr=args.base_lr * 0.01,
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=args.num_epochs, eta_min=1e-6,
            )

    # ── losses ────────────────────────────────────────────────────────────────

    def _build_losses(self):
        args = self.args
        focal_gamma = getattr(args, "focal_gamma", 0.0)
        focal_alpha = getattr(args, "focal_alpha", 0.25)
        if focal_gamma > 0.0:
            self.bce_loss = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
            print(f"Focal loss enabled (gamma={focal_gamma}, alpha={focal_alpha}).")
        else:
            self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()
        self.aff_loss  = nn.BCEWithLogitsLoss()
        self.boundary_loss_weight = getattr(args, "boundary_loss_weight", 0.0)
        if self.boundary_loss_weight > 0:
            print(f"Boundary-weighted loss enabled (weight={self.boundary_loss_weight}).")
        self.aff_boundary_weight = getattr(args, "aff_boundary_weight", 2.0)
        print(f"Affinity boundary weight: {self.aff_boundary_weight}")

    # ── logging ───────────────────────────────────────────────────────────────

    def _setup_logging(self):
        args = self.args
        self.log_dir = Path(args.log_dir) / args.model_name / "models"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        settings = vars(args).copy()
        settings["norm_mean"] = 0.485
        settings["norm_std"]  = 0.229
        with open(self.log_dir / "settings.json", "w") as f:
            json.dump(settings, f, indent=2, default=str)

        self.writer = None
        if args.enable_tensorboard and SummaryWriter is not None:
            tb_dir = Path(args.log_dir) / args.model_name / "tensorboard"
            tb_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(str(tb_dir))
            self._log_model_graph()

    def _log_model_graph(self):
        """Log model architecture summary to TensorBoard TEXT tab."""
        if self.writer is None:
            return
        try:
            lines = []
            total, trainable = 0, 0
            for name, param in self.model.named_parameters():
                n = param.numel()
                total += n
                if param.requires_grad:
                    trainable += n
            lines.append(f"**Total parameters:** {total:,}  \n**Trainable:** {trainable:,}\n")
            lines.append("---\n")
            lines.append("**AffinityHead**\n```")
            for name, module in self.model.affinity_head.named_modules():
                if name:
                    n_p = sum(p.numel() for p in module.parameters(recurse=False))
                    lines.append(f"  {name:<40s}  {type(module).__name__:<20s}  params={n_p:,}")
            lines.append("```\n")
            lines.append("**SAM encoder + LoRA layers (trainable only)**\n```")
            seen = set()
            for name, param in self.model.sam.named_parameters():
                if not param.requires_grad:
                    continue
                parts = name.split(".")
                group = ".".join(parts[:3])
                if group not in seen:
                    seen.add(group)
                    group_params = sum(
                        p.numel() for n, p in self.model.sam.named_parameters()
                        if n.startswith(".".join(parts[:3])) and p.requires_grad
                    )
                    lines.append(f"  {group:<60s}  params={group_params:,}")
            lines.append("```")
            self.writer.add_text("model/architecture", "\n".join(lines), global_step=0)
            print("Model architecture logged to TensorBoard TEXT tab.")
        except Exception as e:
            print(f"[warn] Could not log model architecture: {e}")

    # ── checkpoint ────────────────────────────────────────────────────────────

    def _save(self, tag: str):
        path = self.log_dir / "best_weights" / f"{tag}.pth"
        path.parent.mkdir(exist_ok=True)
        torch.save({
            "epoch": self.epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_iou": self.best_iou,
        }, path)

    # ── NaN recovery ──────────────────────────────────────────────────────────

    def _scrub_optimizer_state(self):
        """Zero NaN/Inf values in AdamW momentum buffers."""
        for state in self.optimizer.state.values():
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    buf = state[key]
                    bad = ~torch.isfinite(buf)
                    if bad.any():
                        buf[bad] = 0.0

    # ── sub-dataset boundary detection ────────────────────────────────────────

    def _boundary_batches(self, loader) -> set:
        """Step indices where a new sub-dataset begins (for memory reset).
        DataLoader batch_size is always 1, so step index == slice index."""
        ds = loader.dataset
        if not hasattr(ds, "datasets"):
            return set()
        boundaries, cumulative = set(), 0
        for sub in ds.datasets[:-1]:
            cumulative += len(sub)
            boundaries.add(cumulative)
        return boundaries

    # ── process a sequence of slices (encode_batch style) ────────────────────
    #
    # images:   list of (1, 3, H, W) tensors, length = seq_len
    # labels:   list of (1, H, W) tensors
    # aff_gts:  list of (1, 3, lr, lr) tensors
    # has_zs:   list of bool tensors (1,)
    # prev_mask: (1, H, W) from previous sequence's last slice (or zeros)
    #
    # The image encoder + affinity head run on all seq_len slices in one batched
    # forward pass.  The mask decoder then runs sequentially, updating prev_mask
    # after each slice.  This exactly mirrors infer_tile in predict_fullvol.py.

    def _process_sequence(
        self,
        images: list,
        labels: list,
        aff_gts: list,
        aff_valid_masks: list,
        has_zs: list,
        prev_mask: Optional[torch.Tensor],
    ):
        args = self.args
        H = args.img_size
        seq_len = len(images)
        sam = self.model.sam.sam
        aff_head = self.model.affinity_head

        if prev_mask is None:
            prev_mask = torch.zeros(1, H, H, device=self.device)

        # Stack all slices for batched encoder pass
        img_batch = torch.cat(images, dim=0).to(self.device)   # (seq_len, 3, H, W)

        total_loss = torch.tensor(0.0, device=self.device)
        total_seg  = torch.tensor(0.0, device=self.device)
        total_aff  = torch.tensor(0.0, device=self.device)
        pred_sigs  = []

        with torch.cuda.amp.autocast(enabled=self.use_amp):
            # Batched encoder + FPN + affinity head
            backbone_out = sam.image_encoder(img_batch)
            f1, f2, f3 = backbone_out["backbone_fpn"]
            p1, p2, p3 = backbone_out["vision_pos_enc"]
            fpn_out = sam.fpn(f1 + p1, f2 + p2, f3 + p3)  # (seq_len, 256, H/4, W/4)
            aff_all = aff_head(fpn_out)                     # (seq_len, 3, H/4, W/4)

            # Sequential decoder loop — prev_mask updated slice by slice
            for i in range(seq_len):
                label  = labels[i].to(self.device)   # (1, H, W)
                aff_gt    = aff_gts[i].to(self.device)         # (1, 3, lr, lr)
                aff_valid = aff_valid_masks[i].to(self.device)  # (1, 1, lr, lr)
                has_z     = has_zs[i].to(self.device).float()   # (1,)

                fpn_feat = fpn_out[i : i + 1]

                sam.mem.memory.clamp_(-10.0, 10.0)
                masks_in = prev_mask.unsqueeze(0).float()  # (1, 1, H, W)
                curr_emb = sam.mem(fpn_feat, masks_in)
                sparse_emb, dense_emb = sam.prompt_encoder(points=None, boxes=None, masks=masks_in)
                low_res_masks, _, _, up_embedd = sam.mask_decoder(
                    image_embeddings=curr_emb,
                    image_pe=sam.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_emb,
                    dense_prompt_embeddings=dense_emb,
                    multimask_output=False,
                    repeat_image=True,
                )

                pred_hint_i = None
                if args.double_mask and sam.mask_decoder2 is not None:
                    mask2 = (torch.sigmoid(low_res_masks) > 0.5).float()
                    sparse2, dense2 = sam.prompt_encoder2(points=None, boxes=None, masks=mask2)
                    low_res_masks2, _, _, _ = sam.mask_decoder2(
                        image_embeddings=curr_emb,
                        image_pe=sam.prompt_encoder2.get_dense_pe(),
                        sparse_prompt_embeddings=sparse2,
                        dense_prompt_embeddings=dense2,
                        multimask_output=False,
                        repeat_image=True,
                        up_embedd=up_embedd,
                    )
                    pred_hint_i = low_res_masks2.squeeze(1)  # (1, lr, lr)

                pred_mask_i = low_res_masks.squeeze(1)  # (1, lr, lr)
                pred_aff_i  = aff_all[i : i + 1]       # (1, 3, lr, lr)

                target_hw = label.shape[-2:]
                pred_mask_up = F.interpolate(
                    pred_mask_i.unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False
                ).squeeze(1) if pred_mask_i.shape[-2:] != target_hw else pred_mask_i

                # Seg loss
                if self.boundary_loss_weight > 0:
                    lbl_f = label.unsqueeze(1).float()
                    dilated = F.max_pool2d(lbl_f, kernel_size=7, stride=1, padding=3)
                    eroded  = -F.max_pool2d(-lbl_f, kernel_size=7, stride=1, padding=3)
                    weight_map = 1.0 + self.boundary_loss_weight * (dilated - eroded)
                    bce_term = (F.binary_cross_entropy_with_logits(
                        pred_mask_up.unsqueeze(1), lbl_f, reduction="none"
                    ) * weight_map).mean()
                else:
                    lbl_f = None
                    bce_term = self.bce_loss(pred_mask_up, label.float())

                seg_loss = (1 - args.dice_parm) * bce_term + args.dice_parm * self.dice_loss(pred_mask_up, label.float())

                if pred_hint_i is not None:
                    hint_up = F.interpolate(
                        pred_hint_i.unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False
                    ).squeeze(1) if pred_hint_i.shape[-2:] != target_hw else pred_hint_i
                    if self.boundary_loss_weight > 0:
                        bce_hint = (F.binary_cross_entropy_with_logits(
                            hint_up.unsqueeze(1), lbl_f, reduction="none"
                        ) * weight_map).mean()
                    else:
                        bce_hint = self.bce_loss(hint_up, label.float())
                    hint_loss = (1 - args.dice_parm) * bce_hint + args.dice_parm * self.dice_loss(hint_up, label.float())
                    seg_loss = args.mask1_parm * seg_loss + (1 - args.mask1_parm) * hint_loss

                # Affinity loss — restricted to valid tissue region to avoid
                # overwhelming the gradient with "boundary in empty canvas" signal.
                aff_channel_mask = torch.ones(1, 3, 1, 1, device=self.device)
                aff_channel_mask[0, 2, 0, 0] = has_z
                spatial_mask = aff_valid  # (1, 1, lr, lr) — 1 inside tissue, 0 outside
                aff_pixel_weight = 1.0 + self.aff_boundary_weight * (1.0 - aff_gt)
                aff_elementwise = (
                    F.binary_cross_entropy_with_logits(pred_aff_i, aff_gt, reduction="none")
                    * aff_pixel_weight
                    * aff_channel_mask
                    * spatial_mask
                )
                n_active = (aff_channel_mask * spatial_mask).expand_as(aff_elementwise).sum().clamp(min=1)
                aff_loss = aff_elementwise.sum() / n_active

                slice_loss = args.seg_weight * seg_loss + args.aff_weight * aff_loss
                total_loss = total_loss + slice_loss
                total_seg  = total_seg  + seg_loss.detach()
                total_aff  = total_aff  + aff_loss.detach()

                # Update prev_mask for next slice (no grad — memory seed is detached)
                with torch.no_grad():
                    if args.double_mask and pred_hint_i is not None and getattr(args, "use_two_mask", False):
                        seed_logit = 0.5 * pred_mask_up + 0.5 * hint_up
                    else:
                        seed_logit = pred_mask_up
                    nm = torch.sigmoid(seed_logit.detach())
                    if nm.shape[-2:] != (H, H):
                        nm = F.interpolate(nm.unsqueeze(1), size=(H, H),
                                           mode="bilinear", align_corners=False).squeeze(1)
                    prev_mask = (nm > getattr(args, "threshold", 0.5)).float()
                    pred_sigs.append(torch.sigmoid(pred_mask_up.detach()))

        total_loss = total_loss / seq_len
        return (
            total_loss,
            (total_seg / seq_len).detach(),
            (total_aff / seq_len).detach(),
            prev_mask,          # (1, H, W) — seed for next sequence
            pred_sigs,          # list of (1, H, W) for metrics
        )

    # ── train one epoch ───────────────────────────────────────────────────────

    def _train_epoch(self):
        args = self.args
        encode_batch = getattr(args, "encode_batch", 1)
        self.model.train()
        self.model.sam.sam.mem.memory.zero_()
        # boundary_batches tracks loader steps (each step = 1 slice)
        boundary_steps = self._boundary_batches(self.train_loader)
        p_mem_reset = getattr(args, "p_mem_reset", 0.0)
        evaluator = Evaluator()

        prev_mask = None
        total, seg_total, aff_total, n = 0.0, 0.0, 0.0, 0

        # Accumulate encode_batch slices before each optimizer step
        seq_images, seq_labels, seq_aff_gts, seq_aff_masks, seq_has_zs = [], [], [], [], []
        seq_label_refs = []  # kept on CPU for metric computation

        for step, batch in enumerate(self.train_loader):
            # Volume / sub-dataset boundary: flush any partial sequence and reset memory
            if step in boundary_steps:
                seq_images.clear(); seq_labels.clear()
                seq_aff_gts.clear(); seq_aff_masks.clear()
                seq_has_zs.clear(); seq_label_refs.clear()
                self.model.sam.sam.mem.memory.zero_()
                prev_mask = None
            elif p_mem_reset > 0.0 and random.random() < p_mem_reset and not seq_images:
                # Random cold-start only at sequence boundaries to avoid mid-seq reset
                self.model.sam.sam.mem.memory.zero_()
                prev_mask = None

            seq_images.append(batch["image"])
            seq_labels.append(batch["label"])
            seq_aff_gts.append(batch["affinity"])
            seq_aff_masks.append(batch["aff_valid_mask"])
            seq_has_zs.append(batch["has_z_affinity"])
            seq_label_refs.append(batch["label"])

            # Only run optimizer step when we have a full sequence or at epoch end
            is_last = (step == len(self.train_loader) - 1)
            if len(seq_images) < encode_batch and not is_last:
                continue

            loss, seg_l, aff_l, prev_mask, pred_sigs = self._process_sequence(
                seq_images, seq_labels, seq_aff_gts, seq_aff_masks, seq_has_zs, prev_mask
            )
            loss_val = loss.item()

            if math.isnan(loss_val):
                print(f"  [train] NaN loss at step {step}, skipping sequence.")
                self.optimizer.zero_grad()
                del loss
                prev_mask = None
                self.model.sam.sam.mem.memory.zero_()
                self._scrub_optimizer_state()
                if self.use_amp:
                    new_scale = max(self.scaler.get_scale() / 2.0, 1.0)
                    self.scaler._scale.fill_(new_scale)
                    self.scaler._growth_tracker.fill_(0)
                seq_images.clear(); seq_labels.clear()
                seq_aff_gts.clear(); seq_aff_masks.clear()
                seq_has_zs.clear(); seq_label_refs.clear()
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            if self.use_amp and self.scaler.get_scale() > self._max_scale:
                self.scaler._scale.fill_(self._max_scale)
                self.scaler._growth_tracker.fill_(0)

            if not math.isfinite(loss_val):
                print(f"  [train] Inf loss at step {step}, skipping.")
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                del loss
                prev_mask = None
                self.model.sam.sam.mem.memory.zero_()
                self._scrub_optimizer_state()
                seq_images.clear(); seq_labels.clear()
                seq_aff_gts.clear(); seq_aff_masks.clear()
                seq_has_zs.clear(); seq_label_refs.clear()
                continue

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()

            # Gradient norms per module group
            if self.writer and n % args.log_frequency == 0:
                with torch.no_grad():
                    def _gnorm(params):
                        norms = [p.grad.norm().item() for p in params if p.grad is not None]
                        return (sum(n2**2 for n2 in norms) ** 0.5) if norms else 0.0
                    lora_ps  = [p for nm, p in self.model.sam.named_parameters()
                                if "lora" in nm.lower() and p.requires_grad]
                    enc_ps   = [p for nm, p in self.model.sam.sam.image_encoder.named_parameters()
                                if "lora" not in nm.lower() and p.requires_grad]
                    aff_ps   = list(self.model.affinity_head.parameters())
                    global_step = self.epoch * (len(self.train_loader) // max(getattr(args, "encode_batch", 1), 1)) + n
                    self.writer.add_scalar("grad/lora_encoder",   _gnorm(lora_ps),  global_step)
                    self.writer.add_scalar("grad/other_encoder",  _gnorm(enc_ps),   global_step)
                    self.writer.add_scalar("grad/affinity_head",  _gnorm(aff_ps),   global_step)

            total     += loss_val
            seg_total += seg_l.item()
            aff_total += aff_l.item()
            n         += 1

            with torch.no_grad():
                for pred_sig, lbl_ref in zip(pred_sigs, seq_label_refs):
                    if torch.isfinite(pred_sig).all():
                        pred_bin = (pred_sig > getattr(args, "threshold", 0.5)).long().cpu()
                        label_cpu = lbl_ref.long().cpu()
                        if pred_bin.shape == label_cpu.shape:
                            evaluator.compute_eval_metrics(label_cpu, pred_bin)

            seq_images.clear(); seq_labels.clear()
            seq_aff_gts.clear(); seq_aff_masks.clear()
            seq_has_zs.clear(); seq_label_refs.clear()

            if n % args.log_frequency == 0 and n > 0:
                print(
                    f"  epoch {self.epoch+1}  seq {n}/{len(self.train_loader)//encode_batch}"
                    f"  loss={total/n:.4f}  seg={seg_total/n:.4f}  aff={aff_total/n:.4f}"
                    f"  lr={self.optimizer.param_groups[0]['lr']:.2e}"
                )

        train_metrics = evaluator.return_metrics()  # (mIoU, Acc, Dice, mAP, ...)
        return (
            total / max(n, 1),
            seg_total / max(n, 1),
            aff_total / max(n, 1),
            float(train_metrics[0]),  # mIoU
            float(train_metrics[1]),  # Acc
            float(train_metrics[2]),  # Dice
            float(train_metrics[3]),  # mAP
        )

    # ── validate ──────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _validate(self):
        args = self.args
        encode_batch = getattr(args, "encode_batch", 1)
        self.model.eval()
        self.model.sam.sam.mem.memory.zero_()
        sam = self.model.sam.sam
        aff_head = self.model.affinity_head
        boundary_steps = self._boundary_batches(self.val_loader)
        ev = Evaluator()

        prev_mask = None
        H = args.img_size
        val_aff_loss, val_seg_loss, n_val = 0.0, 0.0, 0
        # per-channel affinity accuracy accumulators
        aff_correct = [0, 0, 0]
        aff_total_px = [0, 0, 0]
        # for PR curve
        all_seg_probs, all_seg_labels = [], []

        seq_images, seq_labels, seq_aff_gts, seq_aff_masks = [], [], [], []

        for step, batch in enumerate(self.val_loader):
            if step in boundary_steps:
                seq_images.clear(); seq_labels.clear()
                seq_aff_gts.clear(); seq_aff_masks.clear()
                self.model.sam.sam.mem.memory.zero_()
                prev_mask = None

            seq_images.append(batch["image"])
            seq_labels.append(batch["label"])
            seq_aff_gts.append(batch["affinity"])
            seq_aff_masks.append(batch["aff_valid_mask"])

            is_last = (step == len(self.val_loader) - 1)
            if len(seq_images) < encode_batch and not is_last:
                continue

            img_batch = torch.cat(seq_images, dim=0).to(self.device)

            with torch.cuda.amp.autocast(enabled=self.use_amp):
                backbone_out = sam.image_encoder(img_batch)
                f1, f2, f3 = backbone_out["backbone_fpn"]
                p1, p2, p3 = backbone_out["vision_pos_enc"]
                fpn_out = sam.fpn(f1 + p1, f2 + p2, f3 + p3)
                aff_all = aff_head(fpn_out)

                if prev_mask is None:
                    prev_mask = torch.zeros(1, H, H, device=self.device)

                for i in range(len(seq_images)):
                    label     = seq_labels[i].to(self.device)
                    aff_gt    = seq_aff_gts[i].to(self.device)
                    aff_valid = seq_aff_masks[i].to(self.device)
                    fpn_feat   = fpn_out[i : i + 1]
                    pred_aff_i = aff_all[i : i + 1]

                    sam.mem.memory.clamp_(-10.0, 10.0)
                    masks_in = prev_mask.unsqueeze(0).float()
                    curr_emb = sam.mem(fpn_feat, masks_in)
                    sparse_emb, dense_emb = sam.prompt_encoder(points=None, boxes=None, masks=masks_in)
                    low_res_masks, _, _, _ = sam.mask_decoder(
                        image_embeddings=curr_emb,
                        image_pe=sam.prompt_encoder.get_dense_pe(),
                        sparse_prompt_embeddings=sparse_emb,
                        dense_prompt_embeddings=dense_emb,
                        multimask_output=False,
                        repeat_image=True,
                    )
                    pred_mask_i = low_res_masks.squeeze(1)
                    target_hw = label.shape[-2:]
                    pred_up = F.interpolate(
                        pred_mask_i.unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False
                    ).squeeze(1) if pred_mask_i.shape[-2:] != target_hw else pred_mask_i

                    loss_val = (self.bce_loss(pred_up, label.float()) + self.dice_loss(pred_up, label.float())).item()
                    if not math.isfinite(loss_val):
                        prev_mask = None
                        sam.mem.memory.zero_()
                        continue

                    pred_sig = torch.sigmoid(pred_up)
                    ev.compute_eval_metrics(label.long().cpu(), (pred_sig > getattr(args, "threshold", 0.5)).long().cpu())
                    aff_elem = F.binary_cross_entropy_with_logits(pred_aff_i, aff_gt, reduction="none") * aff_valid
                    val_aff_loss += (aff_elem.sum() / aff_valid.expand_as(aff_elem).sum().clamp(min=1)).item()
                    val_seg_loss += loss_val
                    n_val += 1

                    # Per-channel affinity accuracy (within valid mask)
                    aff_pred_bin = (torch.sigmoid(pred_aff_i) > 0.5).float()  # (1,3,lr,lr)
                    mask_exp = aff_valid.expand_as(aff_pred_bin)               # (1,3,lr,lr)
                    for c in range(3):
                        valid_c = mask_exp[0, c].bool()
                        n_px = valid_c.sum().item()
                        if n_px > 0:
                            aff_correct[c]  += (aff_pred_bin[0, c][valid_c] == aff_gt[0, c][valid_c]).sum().item()
                            aff_total_px[c] += n_px

                    # Collect for PR curve (flatten to 1-D)
                    all_seg_probs.append(pred_sig.cpu().float().view(-1))
                    all_seg_labels.append(label.cpu().float().view(-1))

                    nm = pred_sig.detach()
                    if nm.shape[-2:] != (H, H):
                        nm = F.interpolate(nm.unsqueeze(1), size=(H, H),
                                           mode="bilinear", align_corners=False).squeeze(1)
                    prev_mask = (nm > getattr(args, "threshold", 0.5)).float()

            seq_images.clear(); seq_labels.clear()
            seq_aff_gts.clear(); seq_aff_masks.clear()

        metrics = ev.return_metrics()
        v = max(n_val, 1)
        aff_accs = [aff_correct[c] / max(aff_total_px[c], 1) for c in range(3)]
        seg_probs_cat  = torch.cat(all_seg_probs)  if all_seg_probs  else torch.zeros(1)
        seg_labels_cat = torch.cat(all_seg_labels) if all_seg_labels else torch.zeros(1)
        return (
            float(metrics[0]),
            float(metrics[1]),
            float(metrics[2]),
            float(metrics[3]),
            val_seg_loss / v,
            val_aff_loss / v,
            aff_accs,           # [acc_x, acc_y, acc_z]
            seg_probs_cat,      # (N,) for PR curve
            seg_labels_cat,     # (N,)
        )

    # ── tensorboard image preview ─────────────────────────────────────────────

    @torch.no_grad()
    def _log_images(self, epoch: int):
        if self.writer is None:
            return
        self.model.eval()
        H = self.args.img_size

        # Rotate the logged batch each call so we see different patches across epochs.
        # Start from 1 to skip the first-slice-of-volume (which always has z_aff=0).
        n = len(self.val_loader)
        self._log_batch_idx = 1 + (epoch % max(1, n - 1)) if n > 1 else 0

        # Warm up memory sequentially so the prediction sees proper context.
        # Reset memory at volume boundaries (same logic as _validate).
        log_boundary_batches = self._boundary_batches(self.val_loader)
        self.model.sam.sam.mem.memory.zero_()
        prev_mask = torch.zeros(1, H, H, device=self.device)
        batch = None
        for i, b in enumerate(self.val_loader):
            if i in log_boundary_batches:
                self.model.sam.sam.mem.memory.zero_()
                prev_mask = torch.zeros(1, H, H, device=self.device)
            img_i = b["image"].to(self.device)[:1]
            if i < self._log_batch_idx:
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    pm_logit, _, _ = self.model(img_i, previous_mask=prev_mask)
                if pm_logit.dim() == 4:
                    pm_logit = pm_logit.squeeze(1)
                nm = torch.sigmoid(pm_logit.detach())
                if nm.shape[-2:] != (H, H):
                    nm = F.interpolate(nm.unsqueeze(1), size=(H, H),
                                       mode="bilinear", align_corners=False).squeeze(1)
                prev_mask = (nm > 0.5).float()
            else:
                batch = b
                break

        image  = batch["image"].to(self.device)[:1]
        label  = batch["label"].to(self.device)[:1]
        aff_gt = batch["affinity"].to(self.device)[:1]

        with torch.cuda.amp.autocast(enabled=self.use_amp):
            pred_mask, _, pred_aff = self.model(image, previous_mask=prev_mask)

        if pred_mask.dim() == 4:
            pred_mask = pred_mask.squeeze(1)
        pred_up = F.interpolate(
            pred_mask[:1].unsqueeze(1), size=label.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze(1)
        pred_prob = torch.sigmoid(pred_up)[0].cpu().float()

        img_disp = image[0].cpu().float()
        img_min, img_max = img_disp.min(), img_disp.max()
        if img_max > img_min:
            img_disp = (img_disp - img_min) / (img_max - img_min)

        seg_gt_disp = label[0].cpu().float().unsqueeze(0)
        self.writer.add_image("val/image",        img_disp,                     epoch)
        self.writer.add_image("val/seg_gt",       seg_gt_disp,                  epoch)
        self.writer.add_image("val/seg_gt_inv",   1.0 - seg_gt_disp,            epoch)
        self.writer.add_image("val/seg_pred",     pred_prob.unsqueeze(0),       epoch)
        self.writer.add_image("val/seg_pred_inv", 1.0 - pred_prob.unsqueeze(0), epoch)

        _cmap = _cm.get_cmap("RdYlGn")

        def _colourise(t1hw: torch.Tensor, target_hw) -> torch.Tensor:
            up = F.interpolate(t1hw.unsqueeze(0), size=target_hw, mode="nearest")[0, 0]
            rgba = _cmap(up.numpy())
            return torch.from_numpy(rgba[..., :3]).permute(2, 0, 1).float()

        pred_aff_logits = pred_aff[0].cpu().float()   # (3, lr, lr) raw logits
        pred_aff_sig    = torch.sigmoid(pred_aff_logits)
        aff_gt_cpu      = aff_gt[0].cpu().float()
        target_hw       = label.shape[-2:]

        for i, name in enumerate(("aff_x", "aff_y", "aff_z")):
            p_col = _colourise(pred_aff_sig[i:i+1], target_hw)
            g_col = _colourise(aff_gt_cpu[i:i+1],   target_hw)
            self.writer.add_image(f"val/{name}_pred_vs_gt",
                                  torch.cat([p_col, g_col], dim=2), epoch)
            # Raw logit distribution — collapsed head will show a spike near 0
            self.writer.add_histogram(f"val/{name}_logits", pred_aff_logits[i], epoch)

    # ── main train loop ───────────────────────────────────────────────────────

    def train(self):
        args = self.args
        print(f"Training for {args.num_epochs} epochs on device {self.device}  use_amp={self.use_amp}")

        aff_warmup   = getattr(args, "aff_warmup_epochs", 50)
        tb_img_every = getattr(args, "tb_image_every", 5)

        for epoch in range(args.start_epoch, args.num_epochs):
            self.epoch = epoch

            # Step scheduler BEFORE training so epoch 0 trains at base_lr
            self.scheduler.step(epoch)

            # Linearly ramp aff_weight 0 → target over aff_warmup epochs
            if aff_warmup > 0:
                args.aff_weight = self.args_aff_weight * min(1.0, epoch / max(aff_warmup, 1))

            loss, seg_l, aff_l, tr_miou, tr_acc, tr_dice, tr_map = self._train_epoch()

            miou, acc, dice, mAP, val_seg, val_aff, aff_accs, seg_probs, seg_labels = self._validate()
            lr = self.optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch+1}/{args.num_epochs}  "
                f"loss={loss:.4f}  seg={seg_l:.4f}  aff={aff_l:.4f}  "
                f"aff_w={args.aff_weight:.3f}  lr={lr:.2e}  "
                f"val_mIoU={miou:.4f}  val_dice={dice:.4f}  val_acc={acc:.4f}  "
                f"aff_acc=({aff_accs[0]:.3f},{aff_accs[1]:.3f},{aff_accs[2]:.3f})"
            )

            if self.writer:
                self.writer.add_scalar("train/loss",       loss,    epoch)
                self.writer.add_scalar("train/seg_loss",   seg_l,   epoch)
                self.writer.add_scalar("train/aff_loss",   aff_l,   epoch)
                self.writer.add_scalar("train/aff_weight", args.aff_weight, epoch)
                self.writer.add_scalar("train/lr",         lr,      epoch)
                self.writer.add_scalar("train/miou",       tr_miou, epoch)
                self.writer.add_scalar("train/acc",        tr_acc,  epoch)
                self.writer.add_scalar("train/dice",       tr_dice, epoch)
                self.writer.add_scalar("train/map",        tr_map,  epoch)
                self.writer.add_scalar("val/mIoU",         miou,    epoch)
                self.writer.add_scalar("val/acc",          acc,     epoch)
                self.writer.add_scalar("val/dice",         dice,    epoch)
                self.writer.add_scalar("val/map",          mAP,     epoch)
                self.writer.add_scalar("val/seg_loss",     val_seg, epoch)
                self.writer.add_scalar("val/aff_loss",     val_aff, epoch)

                # Per-channel affinity accuracy
                self.writer.add_scalar("val/aff_acc_x", aff_accs[0], epoch)
                self.writer.add_scalar("val/aff_acc_y", aff_accs[1], epoch)
                self.writer.add_scalar("val/aff_acc_z", aff_accs[2], epoch)

                # Segmentation PR curve (sampled to avoid OOM in large runs)
                if seg_probs.numel() > 0:
                    max_pr_pts = 500_000
                    if seg_probs.numel() > max_pr_pts:
                        idx = torch.randperm(seg_probs.numel())[:max_pr_pts]
                        seg_probs  = seg_probs[idx]
                        seg_labels = seg_labels[idx]
                    self.writer.add_pr_curve("val/seg_pr_curve", seg_labels, seg_probs, epoch)

                # Affinity head weight + output histograms (every 5 epochs to keep file small)
                if (epoch + 1) % 5 == 0:
                    for name, param in self.model.affinity_head.named_parameters():
                        tag = name.replace(".", "/")
                        self.writer.add_histogram(f"aff_head/weights/{tag}", param.detach().cpu(), epoch)
                        if param.grad is not None:
                            self.writer.add_histogram(f"aff_head/grads/{tag}", param.grad.detach().cpu(), epoch)

            if tb_img_every > 0 and (epoch == 0 or (epoch + 1) % tb_img_every == 0):
                self._log_images(epoch)

            self._save("last")
            if miou > self.best_iou:
                self.best_iou = miou
                self._save("best_model")
                print(f"  -> new best mIoU: {miou:.4f}")

            checkpoint_every = getattr(args, "checkpoint_every", 50)
            if checkpoint_every > 0 and (epoch + 1) % checkpoint_every == 0:
                self._save(f"epoch_{epoch:04d}")

        print(f"Training complete. Best mIoU: {self.best_iou:.4f}")
        if self.writer:
            hparam_dict = {
                "lr":               args.base_lr,
                "encode_batch":     getattr(args, "encode_batch", 1),
                "seg_weight":       args.seg_weight,
                "aff_weight":       self.args_aff_weight,
                "aff_boundary_w":   self.aff_boundary_weight,
                "boundary_loss_w":  self.boundary_loss_weight,
                "lora":             args.lora,
                "aff_mid_channels": getattr(args, "aff_mid_channels", 128),
                "dice_parm":        args.dice_parm,
                "img_size":         args.img_size,
                "canvas_crop_size": getattr(args, "canvas_crop_size", 256),
                "num_epochs":       args.num_epochs,
            }
            metric_dict = {
                "hparam/best_val_mIoU": self.best_iou,
                "hparam/final_aff_loss": aff_l,
                "hparam/final_seg_loss": seg_l,
            }
            self.writer.add_hparams(hparam_dict, metric_dict)
            self.writer.close()


# ── LR scheduler ──────────────────────────────────────────────────────────────

class _CosineWithWarmup:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6, warmup_start_lr=1e-6):
        self.optimizer       = optimizer
        self.warmup_epochs   = warmup_epochs
        self.total_epochs    = total_epochs
        self.min_lr          = min_lr
        self.warmup_start_lr = warmup_start_lr
        self.base_lr         = optimizer.param_groups[0]["lr"]

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            # epoch=0 → warmup_start_lr, epoch=warmup_epochs → base_lr
            t = (epoch + 1) / max(self.warmup_epochs, 1)
            lr = self.warmup_start_lr + t * (self.base_lr - self.warmup_start_lr)
        else:
            progress = (epoch - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        for pg in self.optimizer.param_groups:
            pg["lr"] = max(lr, self.min_lr)

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]
