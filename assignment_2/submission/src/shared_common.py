"""Paths, seeds, and small result helpers shared by the experiment scripts."""

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'
DATA = ROOT / 'data'
CHECKPOINTS = ROOT / 'checkpoints'
for path in (ASSETS, DATA, CHECKPOINTS):
    path.mkdir(exist_ok=True)


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def save_json(name, value):
    (ASSETS / name).write_text(json.dumps(value, indent=2) + '\n')


def metrics(logits, targets):
    loss = torch.nn.functional.cross_entropy(logits, targets).item()
    accuracy = 100 * (logits.argmax(1) == targets).float().mean().item()
    return {'loss': loss, 'accuracy': accuracy}
