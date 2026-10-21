"""Part I, Tasks 3 and 4: compare Gaussian datasets using a perceptron."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generate_perceptron_data import generate_perceptron_data
from perceptron import Perceptron


def train_and_plot(data, name, epochs=50, decay=False):
    train = data[data["split"] == "train"]
    test = data[data["split"] == "test"]
    x_train, y_train = train[["x1", "x2"]].to_numpy(), train["label"].to_numpy()
    x_test, y_test = test[["x1", "x2"]].to_numpy(), test["label"].to_numpy()

    # Each call performs one epoch while keeping the learned weights.
    model = Perceptron(n_inputs=2, max_epochs=1, learning_rate=0.001)
    train_accuracy, test_accuracy = [], []
    train_loss, test_loss = [], []
    for epoch in range(epochs):
        model.learning_rate = 0.001 / (epoch + 1) if decay else 0.001
        model.train(x_train, y_train)
        train_accuracy.append((model.forward(x_train) == y_train).mean())
        test_accuracy.append((model.forward(x_test) == y_test).mean())
        train_loss.append(np.maximum(0, -y_train * (x_train @ model.weights[1:] + model.weights[0])).mean())
        test_loss.append(np.maximum(0, -y_test * (x_test @ model.weights[1:] + model.weights[0])).mean())

    epoch = range(1, epochs + 1)
    fig, (ax, curves, losses) = plt.subplots(1, 3, figsize=(16, 4))
    for label, color in [(-1, "tab:blue"), (1, "tab:orange")]:
        for split, marker in [("train", "o"), ("test", "^")]:
            points = data[(data["label"] == label) & (data["split"] == split)]
            ax.scatter(points["x1"], points["x2"], color=color, marker=marker,
                       label=f"Class {label:+d}, {split}", alpha=0.7)
    bias, w1, w2 = model.weights
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.axline((0, -bias / w2), slope=-w1 / w2, color="black", linestyle="--",
              label=f"Boundary at epoch {epochs}")
    ax.set(xlabel="x1", ylabel="x2", xlim=xlim, ylim=ylim,
           title=f"Test accuracy: {test_accuracy[-1]:.2%}")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    curves.plot(epoch, train_accuracy, label="Train")
    curves.plot(epoch, test_accuracy, label="Test")
    curves.set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.05), title="Accuracy")
    curves.legend()
    losses.plot(epoch, train_loss, label="Train")
    losses.plot(epoch, test_loss, label="Test")
    losses.set(xlabel="Epoch", ylabel="Mean perceptron loss", title="Loss")
    losses.legend()
    fig.suptitle(name.replace("_", " "))
    fig.tight_layout()
    fig.savefig(f"assets/{name}.png", dpi=150)
    plt.close(fig)

    print(f"{name}: train={train_accuracy[-1]:.2%}, test={test_accuracy[-1]:.2%}")


def main():
    Path("data").mkdir(exist_ok=True)
    Path("assets").mkdir(exist_ok=True)
    for name, mean2, variance in [
        ("perceptron", (3, 3), 1),
        ("perceptron_close_means", (0.5, 0.5), 1),
        ("perceptron_high_variance", (3, 3), 4),
    ]:
        data = generate_perceptron_data(mean2=mean2, variance=variance)
        data.to_csv(f"data/{name}_data.csv", index=False)
        train_and_plot(data, name)
        train_and_plot(data, f"{name}_decay", decay=True)


if __name__ == "__main__":
    main()
