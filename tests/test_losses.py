"""Unit tests for DiceLoss, BCEDiceLoss, and CombinedLoss using synthetic tensors."""

import torch

from src.losses import BCEDiceLoss, CombinedLoss, DiceLoss


def test_dice_perfect() -> None:
    loss_fn = DiceLoss(smooth=1.0)
    target = torch.zeros(2, 1, 16, 16, dtype=torch.float32)
    target[:, :, 4:10, 4:10] = 1.0
    pred = target.clone()

    loss = loss_fn(pred, target)
    assert loss.item() < 1e-4


def test_dice_disjoint() -> None:
    loss_fn = DiceLoss(smooth=1.0)
    target = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
    pred = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
    target[:, :, 0:10, 0:10] = 1.0
    pred[:, :, 20:30, 20:30] = 1.0

    loss = loss_fn(pred, target)
    assert loss.item() > 0.95


def test_dice_empty_both() -> None:
    loss_fn = DiceLoss(smooth=1.0)
    target = torch.zeros(2, 1, 16, 16, dtype=torch.float32)
    pred = torch.zeros(2, 1, 16, 16, dtype=torch.float32)

    loss = loss_fn(pred, target)
    assert loss.item() < 1e-4


def test_dice_empty_target_wrong_pred() -> None:
    loss_fn = DiceLoss(smooth=1.0)
    target = torch.zeros(1, 1, 16, 16, dtype=torch.float32)
    pred = torch.ones(1, 1, 16, 16, dtype=torch.float32)

    loss = loss_fn(pred, target)
    assert loss.item() > 0.95


def test_bce_dice_range() -> None:
    loss_fn = BCEDiceLoss(bce_weight=1.0, dice_weight=1.0)
    logits = torch.randn(2, 1, 16, 16, dtype=torch.float32)
    target = torch.zeros(2, 1, 16, 16, dtype=torch.float32)
    target[:, :, 2:6, 2:6] = 1.0

    out = loss_fn(logits, target)
    assert isinstance(out, dict)
    assert set(out.keys()) == {"total", "bce", "dice"}
    assert torch.isfinite(out["total"]).item()
    assert out["total"].item() >= 0.0


def test_combined_shapes() -> None:
    loss_fn = CombinedLoss(cls_weight=1.0, seg_weight=1.0)
    cls_logits = torch.randn(2, 1, dtype=torch.float32)
    seg_logits = torch.randn(2, 1, 64, 64, dtype=torch.float32)
    cls_target = torch.tensor([0, 1], dtype=torch.int64)
    seg_target = torch.zeros(2, 1, 64, 64, dtype=torch.float32)
    seg_target[1, :, 10:20, 10:20] = 1.0

    out = loss_fn(cls_logits, seg_logits, cls_target, seg_target)
    assert isinstance(out, dict)
    assert set(out.keys()) == {"total", "cls", "seg"}
    assert torch.isfinite(out["total"]).item()


def test_gradient_flows() -> None:
    loss_fn = BCEDiceLoss()
    logits = torch.randn(2, 1, 16, 16, dtype=torch.float32, requires_grad=True)
    target = torch.zeros(2, 1, 16, 16, dtype=torch.float32)
    target[:, :, 5:9, 5:9] = 1.0

    out = loss_fn(logits, target)
    out["total"].backward()

    assert logits.grad is not None
    assert torch.any(logits.grad != 0).item()
