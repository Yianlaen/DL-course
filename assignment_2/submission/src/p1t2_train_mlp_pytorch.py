"""NumPy and PyTorch MLPs with their own initialization and the same GD schedule."""

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from torch import nn

from shared_common import ASSETS, CHECKPOINTS, DATA, seed_all
from p1t1_mlp_pytorch import MLP
from p1t2_numpy_mlp import NumpyMLP


def train():
    seed_all(42)
    x, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
    train, test = train_test_split(np.arange(len(x)), test_size=0.2, random_state=42)
    pd.DataFrame({'x1': x[:, 0], 'x2': x[:, 1], 'label': y,
                  'split': np.where(np.isin(np.arange(len(x)), train), 'train', 'test')}
                 ).to_csv(DATA / 'moons.csv', index=False)
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    numpy_model, torch_model = NumpyMLP(), MLP(2, [20], 2).double()
    for layer in torch_model.modules():
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
            nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(torch_model.parameters(), lr=0.01)
    history = []
    for epoch in range(1, 1501):
        numpy_model.forward(x[train])
        gradients = numpy_model.gradients(y[train])
        optimizer.zero_grad()
        logits = torch_model(tx[train])
        loss = nn.functional.cross_entropy(logits, ty[train])
        loss.backward()
        optimizer.step()
        numpy_model.step(gradients)
        if epoch % 10 == 0:
            for name, model in [('NumPy', numpy_model), ('PyTorch', torch_model)]:
                with torch.no_grad():
                    p = model.forward(x) if name == 'NumPy' else model(tx).softmax(1).numpy()
                row = {'engine': name, 'epoch': epoch}
                for split, indices in [('train', train), ('test', test)]:
                    row[f'{split}_accuracy'] = 100 * np.mean(p[indices].argmax(1) == y[indices])
                    row[f'{split}_loss'] = -np.log(p[indices, y[indices]]).mean()
                history.append(row)
    pd.DataFrame(history).to_csv(ASSETS / 'mlp_comparison.csv', index=False)
    np.savez(ASSETS / 'mlp_weights.npz', **{f'w{i}': w for i, w in enumerate(numpy_model.weights)},
             **{f'b{i}': b for i, b in enumerate(numpy_model.biases)})
    torch.save(torch_model.state_dict(), CHECKPOINTS / 'mlp_moons.pt')
    print(pd.DataFrame(history).groupby('engine').tail(1).to_string(index=False))


if __name__ == '__main__':
    train()
