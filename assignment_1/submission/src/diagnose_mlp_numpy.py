"""Isolate the plain MLP's optimization budget using training metrics only."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from mlp_numpy import MLP
from modules import CrossEntropy
from train_mlp_numpy import accuracy, make_data, train_epoch


def main():
    _, x, y, splits = make_data()
    x, y = x[splits["train"]], y[splits["train"]]
    loss = CrossEntropy()
    histories = []
    # Change only the learning rate or number of full-batch updates.
    with threadpool_limits(limits=1, user_api="blas"):
        for rate, epochs in [(0.01, 10000), (0.1, 1500)]:
            model = MLP(2, [20], 2, rng=np.random.RandomState(42))
            rows = []
            for epoch in range(1, epochs + 1):
                train_epoch(model, x, y, loss, rate, len(x))
                if epoch % 10 == 0:
                    predictions = model.forward(x)
                    rows.append({"learning_rate": rate, "epoch": epoch,
                                 "train_accuracy": accuracy(predictions, y),
                                 "train_loss": loss.forward(predictions, y)})
            histories.append(pd.DataFrame(rows))
    history = pd.concat(histories, ignore_index=True)
    results = history[((history.learning_rate == 0.01) & history.epoch.isin([1500, 10000])) |
                      ((history.learning_rate == 0.1) & (history.epoch == 1500))]
    Path("assets").mkdir(exist_ok=True)
    history.to_json("assets/mlp_plain_diagnostic_histories.json", orient="records", double_precision=15)
    results.to_csv("assets/mlp_plain_diagnostic.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for run in histories:
        label = f"GD lr={run.learning_rate.iloc[0]:g}"
        axes[0].plot(run.epoch, run.train_accuracy, label=label)
        axes[1].semilogy(run.epoch, run.train_loss, label=label)
    for ax in axes:
        ax.axvline(1500, color="gray", linestyle="--", label="Required 1,500 epochs")
        ax.set_xlabel("Full-batch updates / epochs")
        ax.legend(fontsize=8)
    axes[0].set(ylabel="Training accuracy (%)", ylim=(0, 102))
    axes[1].set(ylabel="Training mean CE (log scale)")
    fig.suptitle("Plain 2→20→2: same data, initialization, and optimizer")
    fig.savefig("assets/mlp_plain_diagnostic.png", dpi=150)
    plt.close(fig)
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
