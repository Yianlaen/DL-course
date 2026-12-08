from fractions import Fraction

import matplotlib.pyplot as plt
import torch

from p2t1_my_gan import Generator, load_generator
from shared_plot_gan import save_figure


def latent_path(latent_dim, start_index, end_index):
    noise = torch.randn(512, latent_dim, generator=torch.Generator().manual_seed(45))
    alpha = torch.linspace(0, 1, 9).unsqueeze(1)
    return (1 - alpha) * noise[start_index] + alpha * noise[end_index]


@torch.inference_mode()
def draw_interpolation(axes, model, path, *, show_alpha):
    images = (model(path)[:, 0] + 1) / 2
    for i, (ax, image) in enumerate(zip(axes, images)):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        if show_alpha:
            ax.set_title(rf"$\alpha={Fraction(i, len(path) - 1)}$", fontsize=10)


def main():
    model, _ = load_generator("p2t1_gan_75", Generator, "final")
    path = latent_path(model.latent_dim, 64, 103)
    fig, axes = plt.subplots(1, len(path), figsize=(9.6, 1.5), layout="constrained")
    draw_interpolation(axes, model, path, show_alpha=True)
    for ax in axes:
        ax.set_axis_off()
    save_figure(fig, "p2t3_latent_interpolation.png")


if __name__ == "__main__":
    main()
