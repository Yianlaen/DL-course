import matplotlib.pyplot as plt
import torch

from p2t1_my_gan import Generator, load_generator
from p2t1_residual_gan import ResidualGenerator
from p2t2_mnist_samples import draw_sample_grid
from p2t3_latent_interpolation import draw_interpolation, latent_path
from shared_plot_gan import read_losses, save_figure


MLP_75 = "p2t1_gan_75"
CNN_75 = "p2t1_conv_gan_75"
CNN_100 = "p2t1_conv_gan_100"


def plot_losses():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    for label, run, color in [("MLP", MLP_75, "#4c6078"), ("CNN", CNN_100, "#ab4f2d")]:
        rows = read_losses(run)
        epochs = [int(row["epoch"]) for row in rows]
        for ax, name in zip(axes, ["Discriminator", "Generator"]):
            losses = [float(row[f"{name.lower()}_loss"]) for row in rows]
            ax.plot(epochs, losses, color=color, label=label)
            ax.set(title=name, xlabel="Epoch", ylabel="Mean BCE")
    axes[0].legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.spines[["right", "top"]].set_visible(False)
    save_figure(fig, "p2_extra_gan_training.png")


def plot_samples():
    noise = torch.randn(25, 100, generator=torch.Generator().manual_seed(43))
    stages = [("start", 0), ("epoch25", 25), ("epoch50", 50), ("final", 75)]
    fig, axes = plt.subplots(2, 5, figsize=(12.4, 5.4), layout="constrained")
    for row, (label, run, model_class) in zip(axes, [("MLP", MLP_75, Generator), ("CNN", CNN_75, ResidualGenerator)]):
        for ax, (stage, _) in zip(row, stages):
            model, _ = load_generator(run, model_class, stage)
            draw_sample_grid(ax, model, noise)
        row[0].set_ylabel(label)
    for ax, (_, epoch) in zip(axes[0], stages):
        ax.set_title(f"Epoch {epoch}", fontsize=11)
    model, _ = load_generator(CNN_100, ResidualGenerator, "final")
    draw_sample_grid(axes[1, -1], model, noise)
    axes[0, -1].set_box_aspect(1)
    axes[0, -1].set_title("Epoch 100", fontsize=11)
    axes[0, -1].set_axis_off()
    axes[0, -1].text(0.5, 0.5, "MLP ended at epoch 75", ha="center", va="center", color="0.4")
    save_figure(fig, "p2_extra_gan_samples.png")


def plot_interpolations():
    path = latent_path(100, 401, 187)
    models = [("MLP 75", MLP_75, Generator), ("CNN 75", CNN_75, ResidualGenerator),
              ("CNN 100", CNN_100, ResidualGenerator)]
    fig, axes = plt.subplots(len(models), len(path), figsize=(9.6, 3.8), layout="constrained")
    for i, (label, run, model_class) in enumerate(models):
        model, _ = load_generator(run, model_class, "final")
        draw_interpolation(axes[i], model, path, show_alpha=(i == 0))
        axes[i, 0].set_ylabel(label)
    save_figure(fig, "p2_extra_gan_interpolation.png")


if __name__ == "__main__":
    plot_losses()
    plot_samples()
    plot_interpolations()
