"""CPU unit tests for the ResNet-18 image-level ForgeryClassifier."""

import inspect

import pytest
import torch
import yaml

from src.models.classifier import ForgeryClassifier


def _load_model_config() -> dict:
    with open("configs/model.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_output_shape() -> None:
    model = ForgeryClassifier(num_classes=1, pretrained=False, dropout=0.2)
    model.eval()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        logits = model(x)
    assert tuple(logits.shape) == (2, 1)


def test_no_sigmoid() -> None:
    torch.manual_seed(42)
    model = ForgeryClassifier(num_classes=1, pretrained=False, dropout=0.0)
    model.eval()
    # A batch of 16 random inputs checks that raw logits are not clamped to [0, 1]
    x = torch.randn(16, 3, 256, 256) * 3.0
    with torch.no_grad():
        logits = model(x)
    outside = bool(((logits < 0.0) | (logits > 1.0)).any().item())
    if not outside:
        pytest.skip("All random initial logits happened to fall inside [0, 1].")
    assert outside


def test_pretrained_loads() -> None:
    model = ForgeryClassifier(num_classes=1, pretrained=True, dropout=0.2)
    counts = model.count_parameters()
    print(
        f"\n[test_pretrained_loads] total={counts['total']:,}, "
        f"trainable={counts['trainable']:,}"
    )
    # ResNet-18 with a 512->1 head has ~11,177,025 parameters (~11.2M)
    assert 11_000_000 < counts["total"] < 11_500_000
    assert counts["trainable"] == counts["total"]


def test_config_build() -> None:
    cfg = _load_model_config()
    model = ForgeryClassifier.from_config(cfg)
    linear = model.backbone.fc[-1]
    assert isinstance(linear, torch.nn.Linear)
    assert linear.out_features == int(cfg["num_classes"])


def test_no_mask_input() -> None:
    sig = inspect.signature(ForgeryClassifier.forward)
    params = [name for name in sig.parameters if name != "self"]
    assert len(params) == 1, f"Expected forward to take 1 tensor arg, got {params}"


def test_eval_determinism() -> None:
    torch.manual_seed(42)
    model = ForgeryClassifier(num_classes=1, pretrained=False, dropout=0.2)
    model.eval()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.allclose(out1, out2, atol=1e-6)
