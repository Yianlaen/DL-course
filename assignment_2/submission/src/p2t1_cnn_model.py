from torch import nn


class CNN(nn.Module):
    def __init__(self, n_channels=3, n_classes=10):
        super().__init__()
        layers = []
        for block in ([64], [128], [256, 256], [512, 512], [512, 512]):
            for width in block:
                layers += [nn.Conv2d(n_channels, width, 3, padding=1),
                           nn.BatchNorm2d(width), nn.ReLU()]
                n_channels = width
            layers.append(nn.MaxPool2d(3, stride=2, padding=1))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(512, n_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))
