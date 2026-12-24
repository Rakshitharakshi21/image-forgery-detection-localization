"""CPU-only smoke training run (3 epochs x max 5 batches = 20 images/epoch).

Never uses a GPU and never runs full dataset training.
"""

import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ForgeryDataset
from src.data.paths import load_config
from src.models.classifier import ForgeryClassifier
from src.train.engine import evaluate, set_seed, train_one_epoch


def _weight_checksum(tensor: torch.Tensor) -> float:
    return float(tensor.detach().cpu().double().sum().item())


def main() -> None:
    device = torch.device("cpu")
    data_cfg = load_config("configs/data.yaml")
    with open(PROJECT_ROOT / "configs" / "model.yaml", "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    seed = 42
    set_seed(seed)

    # Build train and val loaders with batch_size=4, num_workers=0 (CPU smoke run)
    train_ds = ForgeryDataset(data_cfg["split_file"], data_cfg, split="train")
    val_ds = ForgeryDataset(data_cfg["split_file"], data_cfg, split="val")

    train_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        generator=train_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=4,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    model = ForgeryClassifier(
        num_classes=int(model_cfg["num_classes"]),
        pretrained=True,
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    # Check gradients (None/NaN) and weight update on the very first step explicitly
    head_weight = model.backbone.fc[-1].weight
    checksum_before = _weight_checksum(head_weight)

    first_batch = next(iter(train_loader))
    model.train()
    optimizer.zero_grad()
    t_step = time.perf_counter()
    first_images = first_batch["image"].to(device)
    first_labels = first_batch["label"].to(device, dtype=torch.float32).view(-1, 1)
    first_logits = model(first_images)
    first_loss = criterion(first_logits, first_labels)
    first_loss.backward()

    none_grads = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    nan_grads = [n for n, p in model.named_parameters() if p.grad is not None and torch.isnan(p.grad).any().item()]
    optimizer.step()
    checksum_after = _weight_checksum(head_weight)
    step_sec = time.perf_counter() - t_step

    print(f"Device: {device}")
    print(f"First-step head weight checksum: before={checksum_before:.8f}, after={checksum_after:.8f}")
    assert checksum_before != checksum_after, "Model weights did not change after the first step!"
    print(f"First-step grad check: none_grads={len(none_grads)}, nan_grads={len(nan_grads)}, step_sec={step_sec:.2f}s")
    assert len(none_grads) == 0, f"Found None gradients: {none_grads}"
    assert len(nan_grads) == 0, f"Found NaN gradients: {nan_grads}"

    # Re-seed and run 3 clean epochs (max 5 train batches = 20 images, max 5 val batches)
    # Note: reset model? No, keep the verified trained model and log epoch 1..3 cleanly.
    epochs = 3
    max_batches = 5
    print(f"\nRunning {epochs} smoke epochs (max {max_batches} train batches / {max_batches} val batches each)...")
    train_losses = []
    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device, max_batches=max_batches)
        va = evaluate(model, val_loader, criterion, device, max_batches=max_batches)
        train_losses.append(tr["loss"])
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={tr['loss']:.4f}, train_acc={tr['accuracy']:.4f} ({tr['num_batches']}b, {tr['seconds']:.2f}s) | "
            f"val_loss={va['loss']:.4f}, val_acc={va['accuracy']:.4f} ({va['num_batches']}b, {va['seconds']:.2f}s)"
        )

    print(f"Train loss decreased (ep1 -> ep3): {train_losses[0]:.4f} -> {train_losses[-1]:.4f} ({train_losses[-1] < train_losses[0]})")

    # Save checkpoint under checkpoints/smoke/model_smoke.pth
    ckpt_dir = PROJECT_ROOT / "checkpoints" / "smoke"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "model_smoke.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epochs,
            "config": {"data": data_cfg, "model": model_cfg},
        },
        ckpt_path,
    )
    ckpt_bytes = ckpt_path.stat().st_size
    print(f"\nSaved checkpoint: {ckpt_path} ({ckpt_bytes:,} bytes, {ckpt_bytes / (1024*1024):.2f} MB)")

    # Verify reload into a fresh model without error
    reloaded = torch.load(ckpt_path, map_location=device, weights_only=False)
    fresh_model = ForgeryClassifier(
        num_classes=int(model_cfg["num_classes"]),
        pretrained=False,
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    fresh_model.load_state_dict(reloaded["model_state_dict"])
    fresh_model.eval()
    print(f"Checkpoint reload OK (saved epoch={reloaded['epoch']}).")

    # Confirm checkpoints/ is gitignored
    res = subprocess.run(
        ["git", "check-ignore", "-v", "checkpoints/smoke/model_smoke.pth"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    is_ignored = res.returncode == 0
    print(f"Gitignored check: {is_ignored} | {res.stdout.strip()}")
    assert is_ignored, "checkpoints/smoke/model_smoke.pth is NOT gitignored!"


if __name__ == "__main__":
    main()
