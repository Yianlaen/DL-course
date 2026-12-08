import torch
from torch import nn
from torch.nn import functional as F


class UpsampleBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs), nn.LeakyReLU(0.2),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        self.skip = nn.Conv2d(inputs, outputs, 1, bias=False)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return F.leaky_relu(self.main(x) + self.skip(x), negative_slope=0.2)


class ResidualGenerator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.latent_dim = latent_dim
        self.project = nn.Linear(latent_dim, 192 * 7 * 7)
        self.layers = nn.Sequential(
            UpsampleBlock(192, 128), UpsampleBlock(128, 64),
            nn.Conv2d(64, 1, 3, padding=1), nn.Tanh(),
        )

    def forward(self, z):
        x = self.project(z).reshape(-1, 192, 7, 7)
        return self.layers(x.contiguous(memory_format=torch.channels_last))


class ConvDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 192, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Flatten(), nn.Linear(192 * 3 * 3, 1),
        )

    def forward(self, img):
        return self.layers(img).flatten()


if __name__ == "__main__":
    from p2t1_my_gan import main

    main(ResidualGenerator, "p2t1_conv_gan", discriminator_class=ConvDiscriminator)
