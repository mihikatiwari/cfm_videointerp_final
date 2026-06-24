#!/usr/bin/env python3
"""
Plot training/validation loss curves from the CSV log produced by train_vimeo_interpolation.py.
"""
import argparse
import os
import csv
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Plot loss curves from CSV log")
    parser.add_argument("--csv", required=True, help="Path to CSV log (epoch, train_loss, val_loss)")
    parser.add_argument("--out", default="loss_curves.png", help="Output image path")
    args = parser.parse_args()

    epochs = []
    train_losses = []
    val_losses = []
    with open(args.csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))

    if not epochs:
        raise RuntimeError(f"No data found in {args.csv}")

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="train_loss")
    plt.plot(epochs, val_losses, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (L1)")
    plt.title("Vimeo90K Interpolation Loss Curves")
    plt.grid(True, alpha=0.3)
    plt.legend()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"Saved plot to {args.out}")


if __name__ == "__main__":
    main()

