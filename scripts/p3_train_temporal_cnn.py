"""Final-project experiment C: temporal 1D-CNN for (N, 30, 99) pose windows.

Run from project root:
    python scripts/p3_train_temporal_cnn.py --dataset baseline
    python scripts/p3_train_temporal_cnn.py --dataset augmented

Reads immutable snapshots data/experiments/{mode}, NOT data/dataset.
Does NOT touch any MLP checkpoints, original videos, or hold-out Test clips.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent


class TemporalCNN(nn.Module):
    """Temporal convolution across 30 frames, with 99 3D pose features per frame."""

    def __init__(self, features: int = 99, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(features, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(output_size=5),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 5, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [batch, frames, features], got {tuple(x.shape)}")
        # [batch, frames, features] -> Conv1d [batch, features, frames]
        x = x.transpose(1, 2)
        return self.classifier(self.features(x))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(mode: str):
    d = ROOT / "data" / "experiments" / mode
    wanted = ("X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy", "labels.json", "split_manifest.json")
    missing = [n for n in wanted if not (d / n).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} under {d}; run p2_build_fixed_split.py --mode {mode}")
    x_train = np.load(d / "X_train.npy", allow_pickle=False)
    y_train = np.load(d / "y_train.npy", allow_pickle=False)
    x_val = np.load(d / "X_val.npy", allow_pickle=False)
    y_val = np.load(d / "y_val.npy", allow_pickle=False)
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    if x_train.ndim != 3 or x_val.ndim != 3 or x_train.shape[1:] != (30, 99) or x_val.shape[1:] != (30, 99):
        raise ValueError(f"Expected (N,30,99): got train {x_train.shape}, val {x_val.shape}")
    if not np.isfinite(x_train).all() or not np.isfinite(x_val).all():
        raise ValueError("NaN or Inf in inputs")
    if len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise ValueError("X/y length mismatch")
    if sorted(labels.values()) != list(range(len(labels))):
        raise ValueError(f"Labels must be contiguous 0..C-1, found {labels}")
    if (np.min(y_train) < 0 or np.max(y_train) >= len(labels)
            or np.min(y_val) < 0 or np.max(y_val) >= len(labels)):
        raise ValueError("Label out of range")
    return (x_train, y_train, x_val, y_val, labels, d)


def eval_model(model, loader, criterion, device, n_items):
    model.eval()
    loss_sum, correct = 0., 0
    preds = []
    actual = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            scores = model(x)
            loss = criterion(scores, y)
            loss_sum += loss.item() * len(y)
            correct += int((scores.argmax(1) == y).sum())
            preds.extend(scores.argmax(1).cpu().tolist())
            actual.extend(y.cpu().tolist())
    return loss_sum / n_items, correct / n_items, np.asarray(actual), np.asarray(preds)


def save_charts(history, cm, names, output_dir, mode):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; CSV and models saved, charts skipped.")
        return
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot([r['epoch'] for r in history], [r['train_accuracy'] for r in history], label="Train")
    ax.plot([r['epoch'] for r in history], [r['validation_accuracy'] for r in history], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Accuracy", title=f"Temporal CNN — {mode}")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"cnn_{mode}_accuracy.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot([r['epoch'] for r in history], [r['train_loss'] for r in history], label="Train")
    ax.plot([r['epoch'] for r in history], [r['validation_loss'] for r in history], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title=f"Temporal CNN — {mode}")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"cnn_{mode}_loss.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(names)), labels=names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), labels=names)
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"CNN {mode} validation (windows)")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    fig.tight_layout()
    fig.savefig(output_dir / f"cnn_{mode}_validation_confusion_matrix.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Temporal CNN vs provided MLP — same fixed train/validation split")
    parser.add_argument("--dataset", choices=("baseline", "augmented"), default="augmented")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs and batch-size must be positive, lr > 0")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train, y_train, x_val, y_val, labels, data_dir = load_data(args.dataset)
    n_classes = len(labels)
    names = [name for name, index in sorted(labels.items(), key=lambda p: p[1])]
    print(f"Device: {device}, dataset: {args.dataset}")
    print(f"Training: {x_train.shape}, Validation: {x_val.shape}, labels: {labels}")
    model = TemporalCNN(features=x_train.shape[-1], num_classes=n_classes).to(device)
    print(f"CNN trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    train_loader = DataLoader(TensorDataset(torch.from_numpy(x_train.astype(np.float32)),
                                            torch.from_numpy(y_train.astype(np.int64))),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(x_val.astype(np.float32)),
                                          torch.from_numpy(y_val.astype(np.int64))),
                            batch_size=args.batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ckpt_dir = ROOT / "checkpoints"
    out_dir = ROOT / "results" / "cnn_experiments"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ckpt_dir / f"temporal_cnn_{args.dataset}.pth"
    best_accuracy = -1.
    best_epoch = 0
    best_loss = float("inf")
    best_matrix = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum, train_correct = 0., 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(y)
            train_correct += int((output.argmax(1) == y).sum())
        train_loss = train_loss_sum / len(y_train)
        train_acc = train_correct / len(y_train)
        val_loss, val_acc, truth, predicted = eval_model(model, val_loader, criterion, device, len(y_val))
        history.append({"epoch": epoch, "train_loss": round(train_loss, 6),
                        "train_accuracy": round(train_acc, 6), "validation_loss": round(val_loss, 6),
                        "validation_accuracy": round(val_acc, 6)})
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.3f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}")
        # Same checkpoint selection rule as provided p3_train_mlp.py: strict best accuracy.
        if val_acc > best_accuracy:
            best_accuracy, best_epoch, best_loss = val_acc, epoch, val_loss
            best_matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
            for a, b in zip(truth, predicted):
                best_matrix[int(a), int(b)] += 1
            torch.save({"model_state_dict": model.state_dict(), "labels": labels,
                        "dataset": args.dataset, "best_epoch": best_epoch,
                        "best_val_accuracy": best_accuracy, "best_val_loss": best_loss,
                        "hyperparameters": {"epochs": args.epochs, "batch_size": args.batch_size,
                                            "learning_rate": args.lr, "seed": args.seed},
                        "architecture": "TemporalCNN Conv1d(99,64,5) Conv1d(64,64,3) MaxPool "
                                        "Conv1d(64,128,3) AdaptiveAvgPool1d(5) Dense(640,64) Dense(64,3)"},
                       checkpoint_path)
    hist_file = out_dir / f"cnn_{args.dataset}_history.csv"
    with hist_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    summary = {"dataset": args.dataset, "train_samples_windows": int(len(y_train)),
               "validation_samples_windows": int(len(y_val)), "labels": labels,
               "best_validation_accuracy": best_accuracy, "best_validation_loss": best_loss,
               "best_epoch": best_epoch, "checkpoint": str(checkpoint_path.relative_to(ROOT)),
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
               "note": "Validation has overlapping windows from only one clip per class; no Test used."}
    (out_dir / f"cnn_{args.dataset}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_charts(history, best_matrix, names, out_dir, args.dataset)
    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_accuracy:.3f} at epoch {best_epoch}")
    print(f"Saved model: {checkpoint_path}")
    print(f"Saved training records: {out_dir}")


if __name__ == "__main__":
    main()
