"""Draw the README figures from the training history and the test results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bharatasr.data.config import load_config

BLUE, ORANGE = "#257de0", "#f47230"
NOISE_CONDITIONS = {"subset_clean": "clean", "subset_10dB": "+10 dB", "subset_0dB": "0 dB"}


def style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)


def plot_training(history: pd.DataFrame, path: Path) -> None:
    # epoch 0 is the pretrained model on padded val batches, which inflates its WER (see README)
    epochs = history[history["epoch"] > 0]
    fig, (loss_ax, wer_ax) = plt.subplots(1, 2, figsize=(10, 4))

    loss_ax.plot(epochs["epoch"], epochs["train_loss"], "o-", color=BLUE, label="train")
    loss_ax.plot(epochs["epoch"], epochs["val_loss"], "o-", color=ORANGE, label="validation")
    loss_ax.legend(frameon=False)
    style(loss_ax, "CTC loss", "epoch", "loss")

    wer = 100 * epochs["val_wer"]
    wer_ax.plot(epochs["epoch"], wer, "o-", color=BLUE)
    best = epochs.loc[epochs["val_wer"].idxmin()]
    wer_ax.annotate(
        f"best {100 * best['val_wer']:.2f}% (epoch {int(best['epoch'])})",
        (best["epoch"], 100 * best["val_wer"]),
        xytext=(0, 12),
        textcoords="offset points",
        ha="right",
    )
    style(wer_ax, "Validation WER", "epoch", "WER (%)")

    for ax in (loss_ax, wer_ax):
        ax.set_xticks(epochs["epoch"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_noise(results: pd.DataFrame, path: Path) -> None:
    wer = (
        results[results["condition"].isin(NOISE_CONDITIONS)]
        .pivot(index="condition", columns="model", values="wer")
        .loc[list(NOISE_CONDITIONS)]
        * 100
    )
    x = np.arange(len(wer))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, model, label, color in [
        (-width / 2, "pretrained", "pretrained", BLUE),
        (width / 2, "finetuned", "fine-tuned", ORANGE),
    ]:
        bars = ax.bar(x + offset, wer[model], width * 0.95, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=2)
    ax.set_xticks(x, list(NOISE_CONDITIONS.values()))
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, loc="upper left")
    style(ax, "Test WER with white noise (same 200 clips)", "noise level (SNR)", "WER (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--out-dir", default="docs/figures")
    args = parser.parse_args()

    history = pd.read_json(load_config(args.config)["history_path"], lines=True)
    report_dir = Path(load_config(args.data_config)["paths"]["report_dir"])
    results = pd.read_json(report_dir / "test_results.json")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_training(history, out_dir / "training.png")
    plot_noise(results, out_dir / "noise.png")
    print(f"wrote training.png and noise.png to {out_dir}")


if __name__ == "__main__":
    main()
