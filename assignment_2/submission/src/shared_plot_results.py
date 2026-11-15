"""Build the report's PNG figures from measured CSV/JSON results."""

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torchvision.datasets import CIFAR10

from shared_common import ASSETS, CHECKPOINTS, DATA
from p1t1_mlp_pytorch import MLP
from p1t2_numpy_mlp import NumpyMLP

plt.rcParams.update({'font.size': 10, 'figure.dpi': 120, 'axes.grid': True,
                     'grid.alpha': 0.2, 'axes.spines.top': False, 'axes.spines.right': False})
LABELS = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
NAMES = {'baseline': 'Baseline', 'dropout': 'Dropout', 'augment': 'Crop + flip',
         'decay': 'Weight decay', 'all': 'Combined',
         'orthogonal': 'Orthogonal'}
RNN_NAMES = {'baseline': 'One-hot baseline', 'orthogonal': 'Orthogonal recurrence', 'glu': 'GLU recurrence'}


def save(fig, name):
    fig.savefig(ASSETS / f'{name}.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_mlp():
    data = pd.read_csv(DATA / 'moons.csv')
    history = pd.read_csv(ASSETS / 'mlp_comparison.csv')
    weights = np.load(ASSETS / 'mlp_weights.npz')
    model = NumpyMLP()
    model.weights = [weights['w0'], weights['w1']]
    model.biases = [weights['b0'], weights['b1']]
    xx, yy = np.meshgrid(np.linspace(data.x1.min() - .3, data.x1.max() + .3, 180),
                         np.linspace(data.x2.min() - .3, data.x2.max() + .3, 180))
    p = model.forward(np.column_stack((xx.ravel(), yy.ravel())))[:, 1].reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.contour(xx, yy, p, levels=[.5], colors='black')
    torch_model = MLP(2, [20], 2).double().eval()
    torch_model.load_state_dict(torch.load(CHECKPOINTS / 'mlp_moons.pt', map_location='cpu', weights_only=True))
    grid = torch.from_numpy(np.column_stack((xx.ravel(), yy.ravel())))
    with torch.no_grad():
        q = torch_model(grid).softmax(1)[:, 1].numpy().reshape(xx.shape)
    ax.contour(xx, yy, q, levels=[.5], colors='purple', linestyles='--')
    ax.plot([], [], color='black', label='NumPy boundary')
    ax.plot([], [], color='purple', linestyle='--', label='PyTorch boundary')
    for label, color in [(0, 'tab:blue'), (1, 'tab:orange')]:
        for split, marker in [('train', 'o'), ('test', '^')]:
            points = data[(data.label == label) & (data.split == split)]
            ax.scatter(points.x1, points.x2, s=12, alpha=.6, c=color, marker=marker,
                       label=f'{split}, class {label}')
    ax.set(xlabel='x1', ylabel='x2', title='NumPy / PyTorch decision boundary')
    ax.legend(fontsize=10)
    fig.tight_layout()
    save(fig, 'mlp_boundary')

    for metric, ylabel, title in [('accuracy', 'Accuracy (%)', 'Accuracy'),
                                   ('loss', 'Mean cross-entropy', 'Loss')]:
        fig, ax = plt.subplots(figsize=(7, 5))
        for engine, color in [('NumPy', 'tab:blue'), ('PyTorch', 'tab:orange')]:
            rows = history[history.engine == engine]
            for split, style in [('train', '-'), ('test', '--')]:
                ax.plot(rows.epoch, rows[f'{split}_{metric}'], style, color=color,
                        label=f'{engine} {split}', linewidth=3 if engine == 'NumPy' else 1.5)
        ax.set(xlabel='Epoch', ylabel=ylabel, title=f'NumPy / PyTorch {title.lower()}')
        ax.legend(fontsize=10)
        fig.tight_layout()
        save(fig, f'mlp_{metric}')


def plot_cifar():
    results = pd.read_csv(ASSETS / 'cifar_results.csv')
    for family in ['mlp', 'cnn']:
        for variants, suffix in [([('baseline', 'tab:blue')], 'baseline_curves'),
                                 ([('baseline', 'tab:blue'), ('all', 'tab:orange')], 'curves')]:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for variant, color in variants:
                rows = pd.read_csv(ASSETS / f'cifar_{family}_{variant}.csv')
                for split, style in [('train', '-'), ('val', '--')]:
                    label = f'{NAMES[variant]}, {split}'
                    axes[0].plot(rows.epoch, rows[f'{split}_accuracy'], style, color=color, label=label)
                    axes[1].plot(rows.epoch, rows[f'{split}_loss'], style, color=color, label=label)
                selected = results[(results.family == family) & (results.variant == variant)].iloc[0]
                axes[1].scatter(selected.epoch, selected.val_loss, c=color, marker='*', s=90, zorder=4)
            axes[0].set(xlabel='Epoch', ylabel='Accuracy (%)')
            axes[1].set(xlabel='Epoch', ylabel='Mean cross-entropy')
            axes[0].legend(fontsize=8)
            fig.suptitle(f'CIFAR-10 {family.upper()}: training and validation; stars mark selected checkpoints')
            fig.tight_layout()
            save(fig, f'cifar_{family}_{suffix}')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, family in zip(axes, ['mlp', 'cnn']):
        values = np.load(ASSETS / f'cifar_{family}_all_predictions.npz')
        cm = confusion_matrix(values['targets'], values['predictions'], normalize='true') * 100
        picture = ax.imshow(cm, vmin=0, vmax=100, cmap='Blues')
        ax.set(xticks=range(10), yticks=range(10), xticklabels=LABELS, yticklabels=LABELS,
               xlabel='Predicted class', ylabel='True class', title=f'{family.upper()}, combined run')
        ax.tick_params(axis='x', rotation=60)
        ax.grid(False)
        for i in range(10):
            ax.text(i, i, f'{cm[i, i]:.0f}', color='white' if cm[i, i] > 50 else 'black',
                    ha='center', va='center', fontsize=8)
    fig.colorbar(picture, ax=axes, label='Fraction of true class (%)', shrink=.8)
    save(fig, 'cifar_confusion')
    plot_cifar_examples()


def plot_cifar_examples():
    dataset = CIFAR10(DATA, train=False, download=False)
    indices = [0, 1, 3]  # First test images from three distinct classes.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state = torch.load(CHECKPOINTS / 'cifar_mlp_all.pt', map_location=device, weights_only=True)
    model = MLP(3072, [512, 256], 10, state['dropout']).to(device).eval()
    model.load_state_dict(state['model'])
    images = dataset.data[indices]
    x = torch.tensor(images, device=device).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == 'cuda'):
        logits = model((x - state['mean']) / state['std'])
    scores, predictions = logits.float().softmax(1).max(1)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, index, image, prediction, score in zip(axes, indices, images, predictions.tolist(), scores.tolist()):
        actual, predicted = dataset.classes[dataset.targets[index]], dataset.classes[prediction]
        ax.imshow(image, interpolation='nearest')
        ax.set_title(f'True: {actual}\nPredicted: {predicted}\nSoftmax score: {100 * score:.1f}%', fontsize=12)
        ax.axis('off')
    fig.tight_layout()
    save(fig, 'cifar_mlp_examples')


def plot_rnn():
    torch.set_num_threads(1)
    records = [json.loads(path.read_text()) for path in sorted(ASSETS.glob('rnn_*.json'))]
    results = pd.DataFrame(records)
    results.drop(columns='input_gradient_norms').to_csv(ASSETS / 'rnn_results.csv', index=False)
    plot_rnn_length(results, ['baseline'], 'rnn_baseline_length')
    plot_rnn_length(results)
    plot_rnn_length(results, ('baseline', 'orthogonal', 'glu'), 'rnn_glu_length')
    plot_rnn_ablations()
    plot_rnn_memory(records)


def plot_rnn_length(results, variants=('baseline', 'orthogonal'), filename='rnn_length'):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for variant in variants:
        color = {'baseline': 'tab:blue', 'orthogonal': 'tab:orange', 'glu': 'tab:green'}[variant]
        observations = results[results.variant == variant]
        rows = observations.groupby('length')
        for ax, metric in zip(axes, ['test_accuracy', 'test_loss']):
            summary = rows[metric].agg(['mean', 'std'])
            ax.errorbar(summary.index, summary['mean'], yerr=summary['std'], color=color,
                        marker='o', capsize=4, label=RNN_NAMES[variant])
    axes[0].axhline(10, color='gray', linestyle=':', label='Chance: 10%')
    axes[1].axhline(np.log(10), color='gray', linestyle=':', label='Uniform CE: ln(10)')
    axes[0].set(xlabel='Full palindrome length T', ylabel='Test accuracy (%)')
    axes[0].set_ylim(bottom=0)
    axes[1].set(xlabel='Full palindrome length T', ylabel='Test cross-entropy')
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.suptitle('Manual RNN: 10,000 updates per run; mean ± sample SD over three seeds')
    fig.tight_layout()
    save(fig, filename)


def plot_rnn_ablations():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for variant in ['baseline', 'orthogonal', 'glu']:
        histories = [pd.read_csv(path) for path in ASSETS.glob(f'rnn_{variant}_T20_seed*.csv')]
        groups = pd.concat(histories).groupby('step')
        for ax, metric in zip(axes, ['val_accuracy', 'val_loss']):
            mean, std = groups[metric].mean(), groups[metric].std()
            ax.plot(mean.index, mean, label=RNN_NAMES[variant])
            ax.fill_between(mean.index, mean - std, mean + std, alpha=.15)
    axes[0].set(xlabel='Optimizer step', ylabel='Validation accuracy (%)')
    axes[1].set(xlabel='Optimizer step', ylabel='Validation cross-entropy')
    axes[0].legend(fontsize=8)
    fig.suptitle('T = 20: mean ± sample SD over three seeds')
    fig.tight_layout()
    save(fig, 'rnn_ablations')


def plot_rnn_memory(records):
    variants = ['baseline', 'orthogonal', 'glu']
    fig, ax = plt.subplots(figsize=(8, 4))
    for variant in variants:
        rows = [r for r in records if r['variant'] == variant and r['length'] == 30]
        curves = np.array([r['input_gradient_norms'] for r in rows])
        curves = curves / curves.max(axis=1, keepdims=True)
        mean, std = curves.mean(0), curves.std(0, ddof=1)
        positions = np.arange(1, 30)
        ax.plot(positions, mean, marker='.', label=RNN_NAMES[variant])
        ax.fill_between(positions, mean - std, mean + std, alpha=.15)
    ax.set(xlabel='Input position (1 is the target-relevant first digit)',
           ylabel='Gradient norm / maximum within each seed',
           title='T = 30: input sensitivity, mean ± sample SD over three seeds')
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, 'rnn_sensitivity')



if __name__ == '__main__':
    plot_mlp()
    plot_cifar()
    plot_rnn()
