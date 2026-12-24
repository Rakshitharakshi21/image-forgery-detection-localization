"""Loss functions for image forgery detection and localization."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss computed over the whole batch.

    The batch-level reduction is deliberate, so a single large region cannot
    dominate a batch of small ones.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward(
        self,
        pred_probs: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 1 - Dice over (B, C, H, W) probabilities in [0, 1] and binary targets."""
        target = target.to(dtype=pred_probs.dtype)
        # Sum across batch and spatial dimensions deliberately (not per image).
        intersection = (pred_probs * target).sum()
        denom = pred_probs.sum() + target.sum()
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Weighted sum of BCEWithLogitsLoss and batch-level DiceLoss.

    Expects raw segmentation logits and returns a dict with keys:
    'total', 'bce', and 'dice'.
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        pos_weight: torch.Tensor | float | None = None,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        if pos_weight is not None and not isinstance(pos_weight, torch.Tensor):
            pos_weight = torch.tensor([float(pos_weight)], dtype=torch.float32)
        self.register_buffer("pos_weight", pos_weight)
        self.dice_loss = DiceLoss(smooth=smooth)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute BCE (on raw logits) + Dice (on sigmoid probabilities)."""
        target = target.to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=self.pos_weight,
        )
        probs = torch.sigmoid(logits)
        dice = self.dice_loss(probs, target)
        total = self.bce_weight * bce + self.dice_weight * dice
        return {"total": total, "bce": bce, "dice": dice}


class CombinedLoss(nn.Module):
    """Combined image-level classification and pixel-level segmentation loss.

    Returns a dict with keys: 'total', 'cls', and 'seg'.
    """

    def __init__(
        self,
        cls_weight: float = 1.0,
        seg_weight: float = 1.0,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        pos_weight: torch.Tensor | float | None = None,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.cls_weight = float(cls_weight)
        self.seg_weight = float(seg_weight)
        self.cls_loss = nn.BCEWithLogitsLoss()
        self.seg_loss = BCEDiceLoss(
            bce_weight=bce_weight,
            dice_weight=dice_weight,
            pos_weight=pos_weight,
            smooth=smooth,
        )

    def forward(
        self,
        cls_logits: torch.Tensor,
        seg_logits: torch.Tensor,
        cls_target: torch.Tensor,
        seg_target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute weighted classification BCE + segmentation BCEDice loss."""
        cls_tgt = cls_target.to(dtype=cls_logits.dtype).view(-1, 1)
        cls_term = self.cls_loss(cls_logits, cls_tgt)
        seg_term = self.seg_loss(seg_logits, seg_target)["total"]
        total = self.cls_weight * cls_term + self.seg_weight * seg_term
        return {"total": total, "cls": cls_term, "seg": seg_term}
