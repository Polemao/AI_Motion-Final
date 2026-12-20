"""Compare original MLP checkpoints and trained CNN checkpoints on SAME validation clips.

Does NOT read the already-viewed Test videos. Does NOT select a final model by Test.
Run: python scripts/p4_compare_validation_models.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from p3_train_mlp import ActionMLP
from p3_train_temporal_cnn import TemporalCNN

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "data" / "experiments"
OUT = ROOT / "results" / "cnn_experiments"
CKPT = ROOT / "checkpoints"


def load_val(mode):
    d = SNAP / mode
    x = np.load(d / "X_val.npy", allow_pickle=False)
    y = np.load(d / "y_val.npy", allow_pickle=False)
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    manifest = json.loads((d / "split_manifest.json").read_text(encoding="utf-8"))
    return x, y, labels, manifest


def load_model(family, mode, n_classes, device):
    if family == "MLP":
        path = CKPT / f"{mode}_mlp.pth"
        model = ActionMLP(num_classes=n_classes).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    else:
        path = CKPT / f"temporal_cnn_{mode}.pth"
        model = TemporalCNN(num_classes=n_classes).to(device)
        data = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(data["model_state_dict"])
    model.eval()
    return model, path


def main():
    x, y, labels, manifest = load_val("baseline")
    xx, yy, other_labels, other_manifest = load_val("augmented")
    if not (np.array_equal(x, xx) and np.array_equal(y, yy) and labels == other_labels):
        raise RuntimeError("Baseline and augmented validation sets differ! Stop; comparison must use identical validation clips.")
    names = [n for n, i in sorted(labels.items(), key=lambda z: z[1])]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensors = torch.from_numpy(x.astype(np.float32)).to(device)
    results = []
    for mode in ("baseline", "augmented"):
        for family in ("MLP", "CNN"):
            path = CKPT / (f"{mode}_mlp.pth" if family == "MLP" else f"temporal_cnn_{mode}.pth")
            if not path.is_file():
                print(f"Skipped {family} / {mode}: missing {path.name}")
                continue
            model, _ = load_model(family, mode, len(labels), device)
            with torch.no_grad():
                logits = model(tensors)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                avg_loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(y.astype(np.int64)).to(device)).item()
            predictions = probs.argmax(axis=1)
            accuracy = float(np.mean(predictions == y))
            recalls = [float(np.mean(predictions[y == i] == i)) for i in range(len(labels))]
            # Each validation class currently has exactly one 04 clip, split into overlapping windows.
            start = 0
            clip_results = []
            for name in names:
                entries = manifest["val"][name]
                for entry in entries:
                    n = int(entry["windows"])
                    subprobs = probs[start:start + n].mean(axis=0)
                    predicted_label = names[int(np.argmax(subprobs))]
                    clip_results.append((entry["file"], name, predicted_label))
                    start += n
            if start != len(y):
                raise ValueError(f"Mismatch: manifest val windows total {start}, array length {len(y)}")
            row = {"model": f"{family}_{mode}", "model_type": family,
                   "train_set": mode, "val_window_accuracy": round(accuracy, 6),
                   "val_window_loss": round(avg_loss, 6),
                   "val_video_accuracy": round(sum(t == p for _, t, p in clip_results) / len(clip_results), 6)}
            row.update({f"recall_{name}": round(recalls[i], 6) for i, name in enumerate(names)})
            results.append(row)
            print(f"{family:3s} {mode:9s} | val windows {int(np.sum(predictions==y))}/{len(y)} "
                  f"({accuracy*100:.1f}%) | CE loss {avg_loss:.4f} | "
                  f"validation videos {sum(t==p for _, t, p in clip_results)}/{len(clip_results)}")
            for file, true, pred in clip_results:
                print(f"   {file:25s} actual={true:13s} predicted={pred:13s}")
    if not results:
        raise RuntimeError("No valid checkpoints found")
    OUT.mkdir(parents=True, exist_ok=True)
    outfile = OUT / "validation_model_comparison.csv"
    with outfile.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved: {outfile}")
    print("Reminder: 04 validation has 3 videos, while window samples overlap. No new independent Test is run here.")


if __name__ == "__main__":
    main()
