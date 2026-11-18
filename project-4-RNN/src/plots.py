from pathlib import Path
from typing import Dict, List
import numpy as np
import matplotlib.pyplot as plt


def plot_learning_curves(
    history: Dict[str, List[float]],
    title: str,
    save_path: str,
) -> None:
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Treino", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Validação", linewidth=2, linestyle="--")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Treino", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], label="Validação", linewidth=2, linestyle="--")
    axes[1].set_title(f"{title} — Acurácia")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Acurácia")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close(fig)


def plot_models_comparison(
    histories: Dict[str, Dict[str, List[float]]],
    save_path: str,
) -> None:
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for name, hist in histories.items():
        epochs = range(1, len(hist["val_loss"]) + 1)
        axes[0].plot(epochs, hist["val_loss"], label=name, linewidth=2)
        axes[1].plot(epochs, hist["val_acc"], label=name, linewidth=2)

    axes[0].set_title("Validação — Comparativo de Loss")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validação — Comparativo de Acurácia")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Acurácia")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close(fig)


def plot_confusion_matrix(
    cm: List[List[int]],
    activity_labels: Dict[int, str],
    title: str,
    save_path: str,
) -> None:
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    cm_arr = np.array(cm, dtype=np.float64)
    cm_norm = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)

    ordered_ids = sorted(activity_labels.keys())
    short_names = [
        activity_labels[i].replace("WALKING_", "W_") for i in ordered_ids
    ]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(short_names)),
        yticks=np.arange(len(short_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        title=title,
        ylabel="Classe Real",
        xlabel="Classe Predita",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            count = int(cm_arr[i, j])
            pct = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j, i, f"{count}\n({pct:.1f}%)",
                ha="center", va="center", color=color, fontsize=8.5,
            )

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close(fig)