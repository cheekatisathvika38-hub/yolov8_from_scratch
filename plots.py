# -*- coding: utf-8 -*-

import matplotlib.pyplot as plt


def plot_history(history, save_path="training_curves.png"):
    epochs_range = range(1, len(history["train_total"]) + 1)

    fig, axes = plt.subplots(3, 2, figsize=(14, 14))

    # ---- Train loss (all 4 components together) ----
    ax = axes[0, 0]
    ax.plot(epochs_range, history["train_total"], label="Total")
    ax.plot(epochs_range, history["train_ciou"], label="CIoU")
    ax.plot(epochs_range, history["train_cls"], label="CLS")
    ax.plot(epochs_range, history["train_dfl"], label="DFL")
    ax.set_title("Train Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    
    ax = axes[0, 1]
    ax.plot(epochs_range, history["val_total"], label="Total")
    ax.plot(epochs_range, history["val_ciou"], label="CIoU")
    ax.plot(epochs_range, history["val_cls"], label="CLS")
    ax.plot(epochs_range, history["val_dfl"], label="DFL")
    ax.set_title("Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ---- Precision ----
    ax = axes[1, 0]
    ax.plot(epochs_range, history["precision"], color="tab:blue")
    ax.set_title("Precision")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # ---- Recall ----
    ax = axes[1, 1]
    ax.plot(epochs_range, history["recall"], color="tab:orange")
    ax.set_title("Recall")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # ---- mAP@0.5 ----
    ax = axes[2, 0]
    ax.plot(epochs_range, history["map50"], color="tab:green")
    ax.set_title("mAP@0.5")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP@0.5")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # ---- mAP@0.5:0.95 ----
    ax = axes[2, 1]
    ax.plot(epochs_range, history["map50_95"], color="tab:red")
    ax.set_title("mAP@0.5:0.95")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP@0.5:0.95")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved training curves to {save_path}")
