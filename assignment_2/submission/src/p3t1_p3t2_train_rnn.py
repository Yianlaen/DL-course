"""One-hot palindrome RNN: tanh baseline, orthogonal initialization, or GLU."""

import argparse

import pandas as pd
import torch
from torch import nn

from shared_common import ASSETS, CHECKPOINTS, metrics, save_json, seed_all
from p3t1_dataset import PalindromeDataset
from p3t1_vanilla_rnn import VanillaRNN


@torch.no_grad()
def evaluate(model, inputs, targets):
    model.eval()
    logits = torch.cat([model(x) for x in inputs.split(512)])
    return metrics(logits, targets)


def train(length, variant, seed=42, steps=10000, batch_size=128, hidden=128, eval_freq=500):
    seed_all(seed)
    stream = PalindromeDataset(length, seed)
    vx, vy = PalindromeDataset(length, seed + 1000).batch(2000)
    tx, ty = PalindromeDataset(length, seed + 2000).batch(10000)
    model = VanillaRNN(length - 1, 10, hidden, 10, batch_size, gated=variant == 'glu')
    if variant == 'orthogonal':
        torch.manual_seed(seed + 300)
        nn.init.orthogonal_(model.recurrent.weight)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001)
    history, best_loss, best_step = [], float('inf'), 0
    name = f'rnn_{variant}_T{length}_seed{seed}'
    for step in range(1, steps + 1):
        model.train()
        x, y = stream.batch(batch_size)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        if step % eval_freq == 0 or step == steps:
            row = dict(step=step)
            row.update({f'val_{k}': v for k, v in evaluate(model, vx, vy).items()})
            history.append(row)
            if row['val_loss'] < best_loss:
                best_loss, best_step = row['val_loss'], step
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            print(f'{name} step {step}: val {row["val_accuracy"]:.2f}%, '
                  f'CE {row["val_loss"]:.4f}', flush=True)
    pd.DataFrame(history).to_csv(ASSETS / f'{name}.csv', index=False)
    model.load_state_dict(best_state)
    result = dict(length=length, input_length=length - 1, variant=variant, seed=seed,
                  steps=steps, batch_size=batch_size, hidden=hidden, best_step=best_step)
    result.update({f'val_{k}': v for k, v in evaluate(model, vx, vy).items()})
    result.update({f'test_{k}': v for k, v in evaluate(model, tx, ty).items()})
    # Sensitivity to each input position diagnoses temporal attenuation within a model.
    probe = tx[:512].clone().requires_grad_()
    nn.functional.cross_entropy(model(probe), ty[:512]).backward()
    result['input_gradient_norms'] = probe.grad.norm(dim=2).mean(0).tolist()
    save_json(f'{name}.json', result)
    torch.save(best_state, CHECKPOINTS / f'{name}.pt')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lengths', type=int, nargs='+', default=[5, 10, 15, 20, 25, 30])
    parser.add_argument('--variants', nargs='+', choices=['baseline', 'orthogonal', 'glu'], default=['baseline'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--eval-freq', type=int, default=500)
    args = parser.parse_args()
    for variant in args.variants:
        for length in args.lengths:
            for seed in args.seeds:
                train(length, variant, seed, args.steps, eval_freq=args.eval_freq)


if __name__ == '__main__':
    main()
