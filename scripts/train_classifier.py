"""Training and evaluation CLI for the ResNet-18 image-level ForgeryClassifier.

Uses:
  - src/train/engine.py (set_seed)
  - src/data/dataset.py (ForgeryDataset)
  - src/models/classifier.py (ForgeryClassifier)
  - src/metrics.py (compute_metrics)

The test split is NEVER touched during training or model selection; it is
evaluated once after training by reloading out_dir/best.pth.
--limit-batches caps ONLY train and val loops; --limit-test-batches independently
caps the final test evaluation (default 0 means evaluate the full test split).
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ForgeryDataset
from src.data.loaders import seed_worker
from src.data.paths import load_config
from src.metrics import compute_metrics
from src.models.classifier import ForgeryClassifier
from src.train.engine import set_seed


def build_lr_lambda(
    base_lr: float,
    min_lr: float,
    total_epochs: int,
    warmup_epochs: int,
):
    """Create a per-group LambdaLR multiplier: linear warmup, then cosine decay to min_lr."""
    min_ratio = min_lr / base_lr if base_lr > 0 else 0.0

    def lr_lambda(epoch_idx: int) -> float:
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        if total_epochs <= warmup_epochs:
            return 1.0
        progress = float(epoch_idx - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return lr_lambda


def build_split_loader(
    data_cfg: dict,
    split: str,
    batch_size: int,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    """Create a DataLoader for a single split using ForgeryDataset."""
    ds = ForgeryDataset(data_cfg["split_file"], data_cfg, split=split)
    is_train = split == "train"
    kwargs: dict = {
        "batch_size": batch_size,
        "shuffle": is_train,
        "drop_last": is_train,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker,
    }
    if is_train:
        gen = torch.Generator()
        gen.manual_seed(seed)
        kwargs["generator"] = gen
    return DataLoader(ds, **kwargs)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    scaler: torch.amp.GradScaler,
    max_batches: int | None,
) -> tuple[float, float, float]:
    """Run one training epoch with optional CUDA AMP."""
    model.train()
    t0 = time.perf_counter()
    loss_sum = 0.0
    correct = 0
    total = 0

    for b_idx, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=(device.type == "cuda"))
        labels = batch["label"].to(device, dtype=torch.float32, non_blocking=(device.type == "cuda")).view(-1, 1)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", enabled=True):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        bs = labels.shape[0]
        loss_sum += float(loss.item()) * bs
        preds = (torch.sigmoid(logits.detach()) > 0.5).to(dtype=torch.float32)
        correct += int((preds == labels).sum().item())
        total += bs

        if max_batches is not None and (b_idx + 1) >= max_batches:
            break

    elapsed = time.perf_counter() - t0
    return (
        loss_sum / total if total > 0 else 0.0,
        correct / total if total > 0 else 0.0,
        elapsed,
    )


def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_batches: int | None,
) -> dict:
    """Evaluate model under torch.no_grad() and return loss, labels, and probabilities."""
    model.eval()
    loss_sum = 0.0
    total = 0
    all_labels: list[int] = []
    all_probs: list[float] = []

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            images = batch["image"].to(device, non_blocking=(device.type == "cuda"))
            labels = batch["label"].to(device, dtype=torch.float32, non_blocking=(device.type == "cuda")).view(-1, 1)

            if use_amp:
                with torch.amp.autocast("cuda", enabled=True):
                    logits = model(images)
                    loss = criterion(logits, labels)
            else:
                logits = model(images)
                loss = criterion(logits, labels)

            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy().tolist()
            y_true = labels.squeeze(-1).cpu().numpy().astype(int).tolist()

            bs = labels.shape[0]
            loss_sum += float(loss.item()) * bs
            total += bs
            all_labels.extend(y_true)
            all_probs.extend(probs)

            if max_batches is not None and (b_idx + 1) >= max_batches:
                break

    y_arr = np.array(all_labels, dtype=int)
    p_arr = np.array(all_probs, dtype=float)
    m = compute_metrics(y_arr, p_arr, threshold=0.5)

    return {
        "loss": loss_sum / total if total > 0 else 0.0,
        "acc": m["accuracy"],
        "f1": m["f1"],
        "y_true": y_arr,
        "y_prob": p_arr,
        "metrics": m,
    }


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path) -> None:
    """Save a readable 2x2 confusion matrix PNG."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = ["Authentic (0)", "Tampered (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title="Test Confusion Matrix (threshold = 0.5)",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    default_workers = 0 if os.name == "nt" else 2
    parser = argparse.ArgumentParser(
        description="Train and evaluate the ResNet-18 image-level ForgeryClassifier."
    )
    parser.add_argument("--config-data", default="configs/data.yaml")
    parser.add_argument("--config-model", default="configs/model.yaml")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Head learning rate (default 3e-4; encoder uses lr_encoder from config, default 1e-4).",
    )
    parser.add_argument(
        "--limit-batches",
        type=int,
        default=0,
        help="Max batches per train/val epoch only (0 means all batches; does NOT cap test).",
    )
    parser.add_argument(
        "--limit-test-batches",
        type=int,
        default=0,
        help="Max batches for the final test evaluation only (0 means full test split).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, cuda, or cpu (default: auto).",
    )
    parser.add_argument("--out-dir", default="results/baseline_resnet18")
    parser.add_argument("--num-workers", type=int, default=default_workers)
    return parser.parse_args()


def main() -> None:
    t_wall_start = time.perf_counter()
    args = parse_args()

    data_cfg = load_config(args.config_data)
    with open(args.config_model, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    seed = int(model_cfg["seed"])
    set_seed(seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = device.type == "cuda"
    pin_memory = device.type == "cuda"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(args.epochs)
    batch_size = int(args.batch_size)
    lr_head = float(args.lr)
    lr_encoder = float(model_cfg["lr_encoder"])
    weight_decay = float(model_cfg["weight_decay"])
    warmup_epochs = int(model_cfg["warmup_epochs"])
    patience = int(model_cfg["patience"])
    max_batches = args.limit_batches if args.limit_batches > 0 else None
    max_test_batches = args.limit_test_batches if args.limit_test_batches > 0 else None

    print(
        f"Device: {device} | AMP: {use_amp} | seed={seed} | epochs={epochs} | "
        f"batch_size={batch_size} | num_workers={args.num_workers} | "
        f"lr_encoder={lr_encoder} | lr_head={lr_head} | "
        f"limit_batches={max_batches or 'all'} | limit_test_batches={max_test_batches or 'all'}"
    )

    # Build train and val loaders ONLY (test loader is untouched during training)
    train_loader = build_split_loader(
        data_cfg, "train", batch_size, args.num_workers, seed, pin_memory
    )
    val_loader = build_split_loader(
        data_cfg, "val", batch_size, args.num_workers, seed, pin_memory
    )

    model = ForgeryClassifier(
        num_classes=int(model_cfg["num_classes"]),
        pretrained=True,
        dropout=float(model_cfg["dropout"]),
    ).to(device)

    # Split parameters cleanly into encoder vs head groups
    head_params = list(model.backbone.fc.parameters())
    head_ids = {id(p) for p in head_params}
    encoder_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr_encoder},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=[
            build_lr_lambda(lr_encoder, 1e-6, epochs, warmup_epochs),
            build_lr_lambda(lr_head, 1e-6, epochs, warmup_epochs),
        ],
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    combined_cfg = {"data": data_cfg, "model": model_cfg, "args": vars(args)}
    best_path = out_dir / "best.pth"
    last_path = out_dir / "last.pth"

    history: list[dict] = []
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        cur_lr_enc = float(optimizer.param_groups[0]["lr"])
        cur_lr_head = float(optimizer.param_groups[1]["lr"])

        tr_loss, tr_acc, tr_sec = train_epoch(
            model, train_loader, optimizer, criterion, device, use_amp, scaler, max_batches
        )
        va = eval_epoch(model, val_loader, criterion, device, use_amp, max_batches)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "train_acc": round(tr_acc, 6),
            "val_loss": round(va["loss"], 6),
            "val_acc": round(va["acc"], 6),
            "val_f1": round(va["f1"], 6),
            "lr": cur_lr_head,
            "lr_encoder": cur_lr_enc,
            "seconds": round(tr_sec, 2),
        }
        history.append(row)

        print(
            f"Epoch {epoch:2d}/{epochs} | lr_enc={cur_lr_enc:.2e}, lr_head={cur_lr_head:.2e} | "
            f"train_loss={tr_loss:.4f}, train_acc={tr_acc:.4f} | "
            f"val_loss={va['loss']:.4f}, val_acc={va['acc']:.4f}, val_f1={va['f1']:.4f} | "
            f"{tr_sec:.2f}s"
        )

        ckpt_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "config": combined_cfg,
        }
        torch.save(ckpt_payload, last_path)

        if va["f1"] > best_val_f1:
            best_val_f1 = va["f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(ckpt_payload, best_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"\nEarly stopping triggered after {patience} epochs without val_f1 improvement. "
                    f"Best epoch was {best_epoch} (val_f1={best_val_f1:.4f})."
                )
                break

    # Write training_log.csv
    log_path = out_dir / "training_log.csv"
    fieldnames = [
        "epoch", "train_loss", "train_acc", "val_loss", "val_acc",
        "val_f1", "lr", "lr_encoder", "seconds",
    ]
    with open(log_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    # Single final evaluation on the Test split using reloaded best.pth
    print(f"\nReloading best checkpoint (epoch {best_epoch}) from {best_path}...")
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_loader = build_split_loader(
        data_cfg, "test", batch_size, args.num_workers, seed, pin_memory
    )
    te = eval_epoch(model, test_loader, criterion, device, use_amp, max_test_batches)
    te_m = te["metrics"]

    if te_m["metrics_backend"] == "numpy_fallback":
        print("WARNING: numpy_fallback metrics; do not report these numbers")

    if te_m["roc_auc"] is None:
        print("Warning: test subset contains only one class; roc_auc set to null.")

    cm_info = te_m["confusion_matrix"]
    tn, fp, fn, tp = cm_info["tn"], cm_info["fp"], cm_info["fn"], cm_info["tp"]
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)

    metrics = {
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "accuracy": te_m["accuracy"],
        "precision": te_m["precision"],
        "recall": te_m["recall"],
        "f1": te_m["f1"],
        "roc_auc": te_m["roc_auc"],
        "confusion_matrix": cm_info,
        "n_samples": te_m["n_samples"],
        "num_test_samples": te_m["n_samples"],
        "metrics_backend": te_m["metrics_backend"],
        "threshold": 0.5,
    }
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm_path = out_dir / "confusion_matrix.png"
    save_confusion_matrix_plot(cm, cm_path)

    total_wall = time.perf_counter() - t_wall_start
    roc_str = f"{te_m['roc_auc']:.4f}" if te_m["roc_auc"] is not None else "N/A (single class)"
    print("\n=== SUMMARY ===")
    print(f"Best epoch:       {best_epoch}")
    print(f"Best val F1:      {best_val_f1:.4f}")
    print(f"Metrics backend:  {te_m['metrics_backend']}")
    print(f"Test samples:     {te_m['n_samples']}")
    print(f"Test accuracy:    {te_m['accuracy']:.4f}")
    print(f"Test precision:   {te_m['precision']:.4f}")
    print(f"Test recall:      {te_m['recall']:.4f}")
    print(f"Test F1:          {te_m['f1']:.4f}")
    print(f"Test ROC-AUC:     {roc_str}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Total wall time:  {total_wall:.2f}s")
    print(f"Saved log:        {log_path}")
    print(f"Saved metrics:    {metrics_path}")
    print(f"Saved plot:       {cm_path}")


if __name__ == "__main__":
    main()
