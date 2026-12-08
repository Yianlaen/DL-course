import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def read_losses(run_name):
    with (ASSETS / f"{run_name}_losses.csv").open(newline="") as source:
        return list(csv.DictReader(source))


def save_figure(fig, filename):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / filename, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot the MLP GAN training losses.")
    parser.add_argument("--run_name", default="p2t1_gan")
    args = parser.parse_args()
    rows = read_losses(args.run_name)
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True, layout="constrained")
    for ax, name, color in zip(axes, ["Discriminator", "Generator"], ["#285e85", "#aa4b26"]):
        losses = [float(row[f"{name.lower()}_loss"]) for row in rows]
        ax.plot(epochs, losses, color=color, linewidth=1.7)
        ax.set(title=name, xlabel="Epoch", ylabel="Mean BCE", ylim=(0, None))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, "p2t1_gan_losses.png")


if __name__ == "__main__":
    main()
