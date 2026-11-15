import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision.datasets import CIFAR10

from shared_common import ASSETS, CHECKPOINTS, DATA, seed_all
from p2t1_cnn_model import CNN
from p1t1_mlp_pytorch import MLP


def load_data(device):
    dataset = CIFAR10(DATA, train=True, download=True)
    labels = np.array(dataset.targets)
    train, val = train_test_split(np.arange(len(labels)), test_size=5000,
                                 stratify=labels, random_state=42)
    x = torch.tensor(dataset.data, device=device).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(labels, device=device)
    return (x[train], y[train]), (x[val], y[val])


def augment(x, generator):
    """Independent padded crops and horizontal flips for each image."""
    n = len(x)
    offsets = torch.randint(9, (2, n), device=x.device, generator=generator)
    rows = offsets[0, :, None, None] + torch.arange(32, device=x.device)[None, :, None]
    cols = offsets[1, :, None, None] + torch.arange(32, device=x.device)[None, None, :]
    padded = nn.functional.pad(x, (4, 4, 4, 4)).permute(0, 2, 3, 1)
    x = padded[torch.arange(n, device=x.device)[:, None, None], rows, cols].permute(0, 3, 1, 2)
    flip = torch.rand(n, device=x.device, generator=generator) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)


@torch.no_grad()
def evaluate(model, data, mean, std, batch_size=512):
    model.eval()
    totals = torch.zeros(3, device=mean.device)
    for start in range(0, len(data[0]), batch_size):
        x, y = data[0][start:start + batch_size], data[1][start:start + batch_size]
        with torch.autocast(mean.device.type, enabled=mean.is_cuda):
            logits = model((x.float() / 255 - mean) / std)
            loss = nn.functional.cross_entropy(logits, y, reduction='sum')
        totals += torch.stack((loss, (logits.argmax(1) == y).sum(), y.new_tensor(len(y))))
    loss, correct, count = totals.tolist()
    return {'loss': loss / count, 'accuracy': 100 * correct / count}


def train(family='cnn', variant='baseline', epochs=30, batch_size=128, seed=42):
    seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_data, val_data = load_data(device)
    floats = train_data[0].float() / 255
    mean = floats.mean((0, 2, 3), keepdim=True)
    std = floats.std((0, 2, 3), keepdim=True, correction=0)
    del floats
    dropout = 0.3 if variant in ('dropout', 'all') and family == 'mlp' else 0.0
    model = (CNN() if family == 'cnn' else MLP(3072, [512, 256], 10, dropout)).to(device)
    use_augmentation = family == 'cnn' and variant in ('augment', 'all')
    weight_decay = 1e-4 if variant in ('decay', 'all') else 0.0
    optimizer = torch.optim.Adam(model.parameters(), weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
    order_rng = torch.Generator(device=device).manual_seed(seed + 100)
    augment_rng = torch.Generator(device=device).manual_seed(seed + 200)
    name = f'cifar_{family}_{variant}'
    history, best_loss, best_epoch = [], float('inf'), 0
    for epoch in range(1, epochs + 1):
        model.train()
        indices = torch.randperm(len(train_data[0]), device=device, generator=order_rng)
        for batch in indices.split(batch_size):
            x, y = train_data[0][batch], train_data[1][batch]
            if use_augmentation:
                x = augment(x, augment_rng)
            x = (x.float() / 255 - mean) / std
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                loss = nn.functional.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        row = {'epoch': epoch, 'learning_rate': optimizer.param_groups[0]['lr']}
        for split, data in [('train', train_data), ('val', val_data)]:
            row.update({f'{split}_{key}': value for key, value in evaluate(model, data, mean, std).items()})
        history.append(row)
        if row['val_loss'] < best_loss:
            best_loss, best_epoch = row['val_loss'], epoch
            torch.save({'model': model.state_dict(), 'mean': mean, 'std': std,
                        'family': family, 'variant': variant, 'dropout': dropout,
                        'best_epoch': best_epoch, 'seed': seed}, CHECKPOINTS / f'{name}.pt')
        pd.DataFrame(history).to_csv(ASSETS / f'{name}.csv', index=False)
        print(f'{name} epoch {epoch}/{epochs}: train {row["train_accuracy"]:.2f}%, '
              f'val {row["val_accuracy"]:.2f}%, CE {row["val_loss"]:.4f}', flush=True)


def test_checkpoints():
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = CIFAR10(DATA, train=False, download=True)
    data = (torch.tensor(dataset.data, device=device).permute(0, 3, 1, 2).contiguous(),
            torch.tensor(dataset.targets, device=device))
    results = []
    for path in sorted(CHECKPOINTS.glob('cifar_*.pt')):
        state = torch.load(path, map_location=device, weights_only=True)
        family, variant = state['family'], state['variant']
        model = CNN() if family == 'cnn' else MLP(3072, [512, 256], 10, state['dropout'])
        model.to(device).load_state_dict(state['model'])
        row = dict(family=family, variant=variant, epoch=state['best_epoch'])
        row.update({f'test_{k}': v for k, v in evaluate(model, data, state['mean'], state['std']).items()})
        history = pd.read_csv(ASSETS / f'{path.stem}.csv')
        selected = history[history.epoch == state['best_epoch']].iloc[0]
        row.update({k: selected[k] for k in ['train_loss', 'train_accuracy', 'val_loss', 'val_accuracy']})
        results.append(row)
        print(row, flush=True)
        predictions = []
        with torch.no_grad():
            for x in data[0].split(512):
                with torch.autocast(device.type, enabled=device.type == 'cuda'):
                    predictions.append(model((x.float() / 255 - state['mean']) / state['std']).argmax(1))
        np.savez(ASSETS / f'{path.stem}_predictions.npz', targets=np.array(dataset.targets),
                 predictions=torch.cat(predictions).cpu().numpy())
    pd.DataFrame(results).to_csv(ASSETS / 'cifar_results.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--variant', choices=['baseline', 'augment', 'decay', 'all'], default='baseline')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if args.evaluate:
        test_checkpoints()
    else:
        train('cnn', args.variant, args.epochs, args.batch_size)
