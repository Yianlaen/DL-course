"""Required NumPy MLP experiments with batch GD or (mini-batch) SGD."""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from mlp_numpy import MLP
from modules import CrossEntropy


def accuracy(predictions, targets):
    return 100 * np.mean(predictions.argmax(axis=1) == targets.argmax(axis=1))


def train_epoch(model, x, y, loss, learning_rate, batch_size, rng=None):
    indices = np.arange(len(x)) if rng is None else rng.permutation(len(x))
    for start in range(0, len(x), batch_size):
        batch = indices[start:start + batch_size]
        predictions = model.forward(x[batch])
        model.backward(loss.backward(predictions, y[batch]))
        model.step(learning_rate)


def make_data(validation=False):
    x, labels = make_moons(n_samples=1000, noise=0.1, random_state=42)
    train_indices, test_indices = train_test_split(np.arange(len(x)), test_size=0.2, random_state=42)
    splits = {"train": train_indices, "test": test_indices}
    if validation:
        # A quarter of the remaining 80% gives 20% of the full dataset.
        splits["train"], splits["val"] = train_test_split(train_indices, test_size=0.25, random_state=42)
    data = pd.DataFrame(x, columns=["x1", "x2"])
    data["label"] = labels
    for split, indices in splits.items():
        data.loc[indices, "split"] = split
    Path("data").mkdir(exist_ok=True)
    filename = "moons_tuned_data.csv" if validation else "moons_data.csv"
    data.to_csv(Path("data") / filename, index=False)
    return data, x, np.eye(2)[labels], splits


def plot_results(model, data, history, title, filename, best_epoch=None, scaler=None):
    fig, (points, curves, losses) = plt.subplots(1, 3, figsize=(16, 4))
    x1, x2 = np.meshgrid(
        np.linspace(data.x1.min() - 0.3, data.x1.max() + 0.3, 150),
        np.linspace(data.x2.min() - 0.3, data.x2.max() + 0.3, 150),
    )
    grid = np.concatenate((x1.reshape(-1, 1), x2.reshape(-1, 1)), axis=1)
    if scaler is not None:
        grid = scaler.transform(grid)
    probabilities = model.forward(grid)[:, 1].reshape(x1.shape)
    points.contourf(x1, x2, probabilities, levels=[0, 0.5, 1],
                    colors=["tab:blue", "tab:orange"], alpha=0.12)
    points.contour(x1, x2, probabilities, levels=[0.5], colors="black", linestyles="--")
    markers = {"train": "o", "val": "s", "test": "^"}
    for label, color in [(0, "tab:blue"), (1, "tab:orange")]:
        for split in data["split"].unique():
            samples = data[(data["label"] == label) & (data["split"] == split)]
            points.scatter(samples.x1, samples.x2, color=color, marker=markers[split],
                           s=14, alpha=0.6, label=f"Class {label}, {split}")
    points.set(xlabel="x1", ylabel="x2", title="Data and decision boundary")
    points.set_aspect("equal", adjustable="box")
    points.legend(fontsize=7)
    for split in ["train", "val", "test"]:
        if f"{split}_accuracy" in history:
            curves.plot(history.epoch, history[f"{split}_accuracy"], label=split.title())
            losses.plot(history.epoch, history[f"{split}_loss"], label=split.title())
    if best_epoch is not None:
        for ax in (curves, losses):
            ax.axvline(best_epoch, color="gray", linestyle="--", label="Selected epoch")
    curves.set(xlabel="Epoch", ylabel="Accuracy (%)", ylim=(0, 100), title="Accuracy")
    losses.set(xlabel="Epoch", ylabel="Mean cross-entropy", title="Loss")
    curves.legend()
    losses.legend()
    fig.suptitle(title)
    fig.tight_layout()
    Path("assets").mkdir(exist_ok=True)
    fig.savefig(Path("assets") / filename, dpi=150)
    plt.close(fig)


def train(dnn_hidden_units="20", learning_rate=0.01, max_steps=1500, eval_freq=10,
          method="batch", batch_size=1):
    data, x, y, splits = make_data()
    x_train, y_train = x[splits["train"]], y[splits["train"]]
    x_test, y_test = x[splits["test"]], y[splits["test"]]
    hidden = [int(units) for units in dnn_hidden_units.split(",")]
    model = MLP(2, hidden, 2, rng=np.random.RandomState(42))
    loss = CrossEntropy()
    batch_size = len(x_train) if method == "batch" else batch_size
    shuffle_rng = None if method == "batch" else np.random.RandomState(42)
    rows = []
    started = perf_counter()
    for epoch in range(1, max_steps + 1):
        train_epoch(model, x_train, y_train, loss, learning_rate, batch_size, shuffle_rng)
        if epoch % eval_freq == 0 or epoch == max_steps:
            train_predictions = model.forward(x_train)
            test_predictions = model.forward(x_test)
            rows.append({"epoch": epoch,
                         "train_accuracy": accuracy(train_predictions, y_train),
                         "test_accuracy": accuracy(test_predictions, y_test),
                         "train_loss": loss.forward(train_predictions, y_train),
                         "test_loss": loss.forward(test_predictions, y_test),
                         "time_s": perf_counter() - started})
            print(f"Epoch {epoch}: {rows[-1]}")
    history = pd.DataFrame(rows)
    architecture = " → ".join(map(str, [2] + hidden + [2]))
    optimizer = "batch GD" if method == "batch" else f"SGD, batch size={batch_size}"
    filename = "mlp_numpy.png" if method == "batch" else f"mlp_sgd_{batch_size}.png"
    if method == "sgd" and learning_rate != 0.01:
        filename = f"mlp_sgd_{batch_size}_lr_{learning_rate:g}.png"
    plot_results(model, data, history, f"Plain MLP: {architecture}, {optimizer}, lr={learning_rate}",
                 filename)
    elapsed = history.time_s.iloc[-1]
    print(f"Training: {elapsed:.3f} s, {max_steps / elapsed:.2f} epochs/s, "
          f"{max_steps * len(x_train) / elapsed:.0f} examples/s", flush=True)
    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dnn_hidden_units", default="20")
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--max_steps", type=int, default=1500)
    parser.add_argument("--eval_freq", type=int, default=10)
    parser.add_argument("--method", choices=["batch", "sgd"], default="batch")
    parser.add_argument("--batch_size", type=int, default=1)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
