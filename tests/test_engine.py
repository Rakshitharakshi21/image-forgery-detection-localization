"""Unit tests for src/train/engine.py on CPU using tiny synthetic batches."""

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.train.engine import evaluate, set_seed, train_one_epoch


class _TinyDictDataset(Dataset):
    def __init__(self, n: int = 8) -> None:
        g = torch.Generator().manual_seed(0)
        self.images = torch.randn(n, 3, 16, 16, generator=g)
        self.labels = torch.tensor([i % 2 for i in range(n)], dtype=torch.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {"image": self.images[idx], "label": self.labels[idx]}


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(x).flatten(1))


def test_train_one_epoch_runs() -> None:
    set_seed(42)
    device = torch.device("cpu")
    model = _TinyModel().to(device)
    loader = DataLoader(_TinyDictDataset(8), batch_size=4, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    before = model.fc.weight.detach().clone()
    metrics = train_one_epoch(model, loader, optimizer, criterion, device, max_batches=2)
    after = model.fc.weight.detach().clone()

    assert set(metrics.keys()) == {"loss", "accuracy", "num_batches", "seconds"}
    assert metrics["num_batches"] == 2
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["loss"] >= 0.0
    assert not torch.equal(before, after)


def test_evaluate_no_grad() -> None:
    set_seed(42)
    device = torch.device("cpu")
    model = _TinyModel().to(device)
    loader = DataLoader(_TinyDictDataset(8), batch_size=4, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()

    # Clear any grads and confirm evaluate never populates .grad
    model.zero_grad(set_to_none=True)
    metrics = evaluate(model, loader, criterion, device, max_batches=2)

    assert set(metrics.keys()) == {"loss", "accuracy", "num_batches", "seconds"}
    assert metrics["num_batches"] == 2
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert all(p.grad is None for p in model.parameters())


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    set_seed(42)
    model = _TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "tiny_ckpt.pth"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": 1,
            "config": {"seed": 42},
        },
        ckpt_path,
    )

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    restored = _TinyModel()
    restored.load_state_dict(loaded["model_state_dict"])

    for k, v in model.state_dict().items():
        assert torch.equal(v, restored.state_dict()[k])
    assert loaded["epoch"] == 1
    assert loaded["config"] == {"seed": 42}
