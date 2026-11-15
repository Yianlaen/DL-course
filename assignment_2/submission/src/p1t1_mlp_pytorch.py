from torch import nn


class MLP(nn.Module):
    def __init__(self, n_inputs, n_hidden, n_classes, dropout=0.0):
        super().__init__()
        layers = [nn.Flatten()]
        for width in n_hidden:
            layers += [nn.Linear(n_inputs, width), nn.ReLU()]
            if dropout:
                layers.append(nn.Dropout(dropout))
            n_inputs = width
        self.layers = nn.Sequential(*layers, nn.Linear(n_inputs, n_classes))

    def forward(self, x):
        return self.layers(x)
