"""Plot training loss, validation accuracy, and confusion matrices for 1D and 2D CNN models."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_confusion_matrix(cm: list[list[int]], labels: list[str], title: str, out_path: Path) -> None:
    arr = np.array(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=220)
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=[lbl.upper() for lbl in labels],
        yticklabels=[lbl.upper() for lbl in labels],
        ylabel="Nhãn thực tế (True Label)",
        xlabel="Nhãn dự đoán (Predicted Label)",
        title=title,
    )

    thresh = arr.max() / 2.0 if arr.size else 0.0
    row_sums = arr.sum(axis=1, keepdims=True)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            pct = 100.0 * arr[i, j] / max(1, row_sums[i, 0])
            ax.text(
                j,
                i,
                f"{arr[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=10,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_single_run_charts(metrics: dict, out_dir: Path, run_id: str) -> list[Path]:
    """Save training curves and confusion matrix for a single training run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arch_label = "1D CNN" if metrics["arch"] == "1d" else "2D Log-Mel CNN"
    epochs = [h["epoch"] for h in metrics["history"]]
    losses = [h["train_loss"] for h in metrics["history"]]
    accs = [h["val_acc"] for h in metrics["history"]]

    curves_path = out_dir / f"{run_id}_curves.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=220)

    ax1.plot(epochs, losses, marker="o", markersize=3.5, linewidth=1.8, color="#d95f02", label="Train Loss")
    ax1.set_title(f"{arch_label} — Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_xlim(1, max(epochs))
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right")

    ax2.plot(
        epochs,
        accs,
        marker="s",
        markersize=3.5,
        linewidth=1.8,
        color="#1b9e77",
        label=f"Val Acc (Best {metrics['best_val_acc']:.2f}%)",
    )
    ax2.set_title(f"{arch_label} — Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Accuracy (%)")
    ax2.set_ylim(min(35.0, min(accs) - 5.0), 102.0)
    ax2.set_xlim(1, max(epochs))
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(curves_path, dpi=220)
    plt.close(fig)

    cm_path = out_dir / f"{run_id}_cm.png"
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        metrics["labels"],
        f"Ma trận nhầm lẫn {arch_label} (Val Acc: {metrics['best_val_acc']:.2f}%)",
        cm_path,
    )
    return [curves_path, cm_path]


def plot_comparison_charts(m1: dict, m2: dict, out_dir: Path, prefix: str = "") -> list[Path]:
    """Save 1D vs 2D comparison charts (val accuracy, train loss, and both confusion matrices)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs_1d = [h["epoch"] for h in m1["history"]]
    loss_1d = [h["train_loss"] for h in m1["history"]]
    acc_1d = [h["val_acc"] for h in m1["history"]]

    epochs_2d = [h["epoch"] for h in m2["history"]]
    loss_2d = [h["train_loss"] for h in m2["history"]]
    acc_2d = [h["val_acc"] for h in m2["history"]]

    max_epoch = max(max(epochs_1d), max(epochs_2d))

    val_acc_path = out_dir / f"{prefix}cnn_val_acc.png"
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=220)
    ax.plot(epochs_1d, acc_1d, marker="o", markersize=4, linewidth=1.8, label=f"1D CNN (Best {m1['best_val_acc']:.2f}%)")
    ax.plot(epochs_2d, acc_2d, marker="s", markersize=4, linewidth=1.8, label=f"2D Log-Mel CNN (Best {m2['best_val_acc']:.2f}%)")
    ax.set_title(f"Độ chính xác tập kiểm định (Validation Accuracy) qua {max_epoch} Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(35, 102)
    ax.set_xlim(1, max_epoch)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(val_acc_path, dpi=220)
    plt.close(fig)

    train_loss_path = out_dir / f"{prefix}cnn_train_loss.png"
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=220)
    ax.plot(epochs_1d, loss_1d, marker="o", markersize=4, linewidth=1.8, label="1D CNN Train Loss")
    ax.plot(epochs_2d, loss_2d, marker="s", markersize=4, linewidth=1.8, label="2D Log-Mel CNN Train Loss")
    ax.set_title(f"Hàm mất mát huấn luyện (Training Loss) qua {max_epoch} Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xlim(1, max_epoch)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(train_loss_path, dpi=220)
    plt.close(fig)

    cm1_path = out_dir / f"{prefix}cnn_1d_cm.png"
    plot_confusion_matrix(
        m1["confusion_matrix"],
        m1["labels"],
        f"Ma trận nhầm lẫn 1D CNN (Val Acc: {m1['best_val_acc']:.2f}%)",
        cm1_path,
    )

    cm2_path = out_dir / f"{prefix}cnn_2d_cm.png"
    plot_confusion_matrix(
        m2["confusion_matrix"],
        m2["labels"],
        f"Ma trận nhầm lẫn 2D Log-Mel CNN (Val Acc: {m2['best_val_acc']:.2f}%)",
        cm2_path,
    )
    return [val_acc_path, train_loss_path, cm1_path, cm2_path]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    m1_path = root / "models" / "language_cnn_1d.metrics.json"
    m2_path = root / "models" / "language_cnn_model.metrics.json"
    m1 = _load_metrics(m1_path)
    m2 = _load_metrics(m2_path)
    out_dir = root / "reports" / "cnn"
    saved = plot_comparison_charts(m1, m2, out_dir)
    print(f"Saved {len(saved)} charts to {out_dir}")


if __name__ == "__main__":
    main()
