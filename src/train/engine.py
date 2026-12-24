"""Reusable CPU/GPU training and evaluation loops for image-level classification."""

import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float | int]:
    """Train model for one epoch (or up to max_batches) and return metrics dict."""
    model.train()
    t0 = time.perf_counter()

    loss_sum = 0.0
    correct = 0
    total_samples = 0
    num_batches = 0

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device, dtype=torch.float32).view(-1, 1)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.shape[0]
        loss_sum += float(loss.item()) * batch_size
        preds = (torch.sigmoid(logits.detach()) > 0.5).to(dtype=torch.float32)
        correct += int((preds == labels).sum().item())
        total_samples += batch_size
        num_batches += 1

        if max_batches is not None and num_batches >= max_batches:
            break

    elapsed = time.perf_counter() - t0
    avg_loss = loss_sum / total_samples if total_samples > 0 else 0.0
    accuracy = correct / total_samples if total_samples > 0 else 0.0

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "num_batches": num_batches,
        "seconds": elapsed,
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float | int]:
    """Evaluate model under torch.no_grad() and return the same metrics dict."""
    model.eval()
    t0 = time.perf_counter()

    loss_sum = 0.0
    correct = 0
    total_samples = 0
    num_batches = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device, dtype=torch.float32).view(-1, 1)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.shape[0]
            loss_sum += float(loss.item()) * batch_size
            preds = (torch.sigmoid(logits) > 0.5).to(dtype=torch.float32)
            correct += int((preds == labels).sum().item())
            total_samples += batch_size
            num_batches += 1

            if max_batches is not None and num_batches >= max_batches:
                break

    elapsed = time.perf_counter() - t0
    avg_loss = loss_sum / total_samples if total_samples > 0 else 0.0
    accuracy = correct / total_samples if total_samples > 0 else 0.0

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "num_batches": num_batches,
        "seconds": elapsed,
    }
