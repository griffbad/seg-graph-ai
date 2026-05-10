# -*- coding: utf-8 -*-
"""
SamAffinityWrapper: wraps LoRA_Sam and adds an AffinityHead.

Forward returns:
    pred_mask  : (B, H/4, W/4) logits  — same as base model
    pred_hint  : (B, H/4, W/4) logits or None
    pred_aff   : (B, 3, H/4, W/4) affinity logits  (+X, +Y, +Z)

The wrapper intercepts the fused FPN features that Sam computes internally
by monkey-patching FPNFusionResidual.forward to stash its output as a side-channel.
This avoids duplicating the backbone forward pass and requires zero changes to
the third-party sam2 source.
"""

import torch
import torch.nn as nn
from .affinity_head import AffinityHead


class SamAffinityWrapper(nn.Module):
    def __init__(self, lora_sam: nn.Module, affinity_head: AffinityHead):
        """
        Args:
            lora_sam: a fully constructed LoRA_Sam instance (already has weights loaded)
            affinity_head: AffinityHead instance (freshly initialised — trains from scratch)
        """
        super().__init__()
        self.sam = lora_sam          # LoRA_Sam; includes lora_sam.sam (the Sam model)
        self.affinity_head = affinity_head
        self._fpn_features = None
        self._install_hook()

    # ── FPN feature interception ───────────────────────────────────────────────

    def _install_hook(self):
        """Register a PyTorch forward hook on the FPN module to stash its output."""
        wrapper = self

        def _hook(module, input, output):
            wrapper._fpn_features = output

        self._hook_handle = self.sam.sam.fpn.register_forward_hook(_hook)

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        image: torch.Tensor,
        previous_mask: torch.Tensor,
    ):
        """
        Args:
            image:         (B, 3, H, W)
            previous_mask: (B, H/4, W/4) from previous slice (or zeros for first)
        Returns:
            pred_mask : (B, H/4, W/4) logits
            pred_hint : (B, H/4, W/4) logits or None
            pred_aff  : (B, 3, H/4, W/4) affinity logits
        """
        self._fpn_features = None
        pred_mask, pred_hint = self.sam(image, previous_mask=previous_mask)
        # _fpn_features is now populated by the hook
        assert self._fpn_features is not None, "FPN hook did not fire"
        pred_aff = self.affinity_head(self._fpn_features)
        return pred_mask, pred_hint, pred_aff
