"""Contact sheets and plots. Everything is saved to disk so it can go into the README."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def crop_sheet(items, load, out_path: Path, cols: int = 8, size: float = 2.2, title: str = ""):
    """items: list of (label, image_id, x1, y1, x2, y2)."""
    if not items:
        return
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size + 0.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (label, i, x1, y1, x2, y2) in zip(axes.ravel(), items):
        ax.imshow(load(i).crop((x1, y1, x2, y2)))
        ax.set_title(label, fontsize=7)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def recall_curve(curve, out_path: Path, title: str):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(curve.thr, curve.recall_wrapped, "o-", label="wrapped")
    ax[0].plot(curve.thr, curve.recall_unwrapped, "s-", label="not wrapped")
    ax[0].set(xlabel="confidence threshold", ylabel="recall", title=title, ylim=(0, 1.02))
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(curve.thr, curve.fp_per_img, "o-", color="gray")
    ax[1].set(xlabel="confidence threshold", ylabel="false positives per image"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
