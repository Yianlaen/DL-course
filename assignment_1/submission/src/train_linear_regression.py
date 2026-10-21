"""Part I extension: least-squares classification on the Gaussian datasets."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from generate_perceptron_data import generate_perceptron_data


def main():
    Path("assets").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    rows = []
    for ax, name, mean2, variance in zip(
        axes, ["Baseline", "Closer means", "Larger variance"],
        [(3, 3), (0.5, 0.5), (3, 3)], [1, 1, 4]
    ):
        data = generate_perceptron_data(mean2=mean2, variance=variance)
        train = data[data["split"] == "train"]
        model = LinearRegression().fit(train[["x1", "x2"]], train.label)
        row = {"dataset": name}
        for split, marker in [("train", "o"), ("test", "^")]:
            samples = data[data["split"] == split]
            scores = model.predict(samples[["x1", "x2"]])
            row[f"{split}_accuracy"] = 100 * (np.where(scores >= 0, 1, -1) == samples.label).mean()
            row[f"{split}_mse"] = mean_squared_error(samples.label, scores)
            for label, color in [(-1, "tab:blue"), (1, "tab:orange")]:
                points = samples[samples.label == label]
                ax.scatter(points.x1, points.x2, marker=marker, color=color, s=18,
                           alpha=0.7, label=f"Class {label:+d}, {split}")
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        x1, x2 = np.meshgrid(np.linspace(*xlim, 100), np.linspace(*ylim, 100))
        scores = model.intercept_ + model.coef_[0] * x1 + model.coef_[1] * x2
        ax.contour(x1, x2, scores, levels=[0], colors="black", linestyles="--")
        ax.set(xlabel="x1", ylabel="x2", xlim=xlim, ylim=ylim,
               title=f"{name}: test accuracy {row['test_accuracy']:.1f}%")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(fontsize=7)
        rows.append(row)
    fig.suptitle("Linear regression on ±1 labels, classified at score 0")
    fig.savefig("assets/perceptron_linear_regression.png", dpi=150)
    plt.close(fig)
    results = pd.DataFrame(rows)
    results.to_csv("assets/perceptron_linear_regression.csv", index=False)
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
