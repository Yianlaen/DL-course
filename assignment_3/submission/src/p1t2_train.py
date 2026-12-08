import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from torch import nn

from p1t1_lstm import LSTM
from p1t1_train import main as fit
from p1t1_train import training_parser


class VanillaRNN(nn.Module):
    """The Assignment 2 tanh baseline."""

    def __init__(self, seq_length, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_dim)
        self.recurrent = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h = x.new_zeros(len(x), self.recurrent.in_features)
        for projected in self.input(x).unbind(1):
            h = (projected + self.recurrent(h)).tanh()
        return self.output(h)


def run(config, model_class, length, seeds):
    config.input_length = length - 1
    rows = []
    for seed in seeds:
        config.seed = seed
        loss, accuracy = fit(config, model_class, verbose=False)
        rows.append((model_class.__name__, length, config.input_dim, config.num_hidden, seed, loss, accuracy))
        print(f"{model_class.__name__} T={length} H={config.num_hidden} input_dim={config.input_dim} seed={seed}"
              f"  val CE {loss:.4f}  acc {accuracy:.2%}", flush=True)
    accuracies = [100 * row[-1] for row in rows]
    print(f"  Mean accuracy {mean(accuracies):.2f}% ± {stdev(accuracies):.2f} pp", flush=True)
    return rows


def main(num_hidden):
    config = training_parser().parse_args([])
    seeds = (42, 43, 44)
    rows = []
    filename = f"p1t2_results_h{num_hidden}.csv"
    if num_hidden == config.num_hidden:
        rows.extend(run(config, LSTM, 5, seeds))
        filename = "p1t2_results.csv"

    config.num_hidden = num_hidden
    config.input_dim = 10
    config.data_size = 5000
    for length in (5, 10, 20):
        for model_class in (LSTM, VanillaRNN):
            rows.extend(run(config, model_class, length, seeds))

    path = Path(__file__).resolve().parents[1] / "assets" / filename
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["model", "length", "input_dim", "num_hidden", "seed", "val_loss", "val_accuracy"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare LSTM and RNN palindrome accuracy at a shared hidden width.")
    parser.add_argument("--num_hidden", type=int, default=128, help="Width of each recurrent state vector")
    main(parser.parse_args().num_hidden)
