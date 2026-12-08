import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from p2t1_my_gan import Generator, load_generator
from shared_plot_gan import save_figure


@torch.inference_mode()
def draw_sample_grid(ax, model, noise):
    pixels = (model(noise) + 1) / 2
    grid = make_grid(pixels, nrow=5, padding=1, pad_value=0)
    ax.imshow(grid[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set(xticks=[], yticks=[])


def main():
    noise = torch.randn(25, 100, generator=torch.Generator().manual_seed(43))
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.3), layout="constrained")
    stages = [("start", "Start"), ("half", "Halfway"), ("final", "Final")]
    for ax, (stage, title) in zip(axes, stages):
        model, step = load_generator("p2t1_gan_75", Generator, stage)
        draw_sample_grid(ax, model, noise)
        ax.set_title(f"{title} · step {step:,}", fontsize=12)
        ax.set_axis_off()
    save_figure(fig, "p2t2_mnist_samples.png")


if __name__ == "__main__":
    main()
