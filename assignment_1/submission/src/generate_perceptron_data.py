"""Part I, Task 1: generate two Gaussian classes with an 80/20 split."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_perceptron_data(mean1=(0, 0), mean2=(3, 3), variance=1, seed=42):
    rng = np.random.default_rng(seed)
    frames = []
    for label, mean in [(-1, mean1), (1, mean2)]:
        points = rng.multivariate_normal(mean, variance * np.eye(2), size=100)
        frame = pd.DataFrame(points, columns=["x1", "x2"])
        frame["label"] = label
        frame["split"] = ["train"] * 80 + ["test"] * 20
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    generate_perceptron_data().to_csv("data/perceptron_data.csv", index=False)
