"""Quick L2 and initialization ablations with standardized inputs."""

from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from train_mlp_numpy import make_data
from tune_mlp_numpy import fit


def plot_ablation(runs, kind):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for index, (label, run) in enumerate(runs):
        history = run["history"]
        if kind == "l2":
            left.plot([0, *history.epoch],
                      [run["initial_weight_norm"], *history.weight_norm], label=label)
            right.plot(history.epoch, history.val_accuracy, label=label)
        else:
            left.plot(history.epoch, history.val_accuracy, label=label)
            for split, style in [("train", "--"), ("val", "-")]:
                right.semilogy([0, *history.epoch],
                               [run[f"initial_{split}_loss"], *history[f"{split}_loss"]],
                               linestyle=style, color=f"C{index}",
                               label=f"{label}, {split}")
    if kind == "l2":
        left.set(ylabel=r"$\sqrt{\sum_l\|W_l\|_F^2}$", title="Weight norm (biases excluded)")
        right.set(ylabel="Validation accuracy (%)", ylim=(0, 100), title="Validation accuracy")
    else:
        left.set(ylabel="Validation accuracy (%)", ylim=(0, 100), title="Validation accuracy")
        right.set(ylabel="Mean cross-entropy (log scale)", title="Data loss")
    for ax in (left, right):
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
    strength = f"0 vs {runs[1][1]['l2']:g}" if kind == "l2" else f"{runs[0][1]['l2']:g}"
    fig.suptitle(f"{'L2' if kind == 'l2' else 'Initialization'} ablation: 2→20→2, λ={strength}\n"
                 "Standardized inputs, Adam, 1,000 epochs")
    fig.tight_layout()
    fig.savefig(f"assets/mlp_{kind}_ablation.png", dpi=150)
    plt.close(fig)


def main():
    _, x, y, splits = make_data(validation=True)
    train, val = splits["train"], splits["val"]
    x = StandardScaler().fit(x[train]).transform(x)
    configurations = [("He, L2 off", 0, "he"),
                      ("He, L2=0.001", 0.001, "he"),
                      ("He, L2 on", 0.0001, "he"),
                      ("Unscaled normal, L2 on", 0.0001, "standard_normal")]
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(fit, x[train], y[train], x[val], y[val], 1, 20, l2,
                            max_epochs=1000, patience=None, initialization=initialization)
                for _, l2, initialization in configurations]
        runs = [(config[0], job.result()) for config, job in zip(configurations, jobs)]
    plot_ablation(runs[:2], "l2")
    plot_ablation(runs[2:], "init")
    # Report the last epoch, rather than the best checkpoint returned by fit.
    rows = [{"run": label, "l2": run["l2"], "initial_norm": run["initial_weight_norm"],
             "initial_train_loss": run["initial_train_loss"],
             **run["history"].iloc[-1].to_dict()} for label, run in runs]
    results = pd.DataFrame(rows)
    results.to_csv("assets/mlp_ablations.csv", index=False)
    pd.concat([run["history"].assign(run=label) for label, run in runs]).to_json(
        "assets/mlp_ablation_histories.json", orient="records", double_precision=15)
    print("L2 ablation:")
    print(results.iloc[:2][["run", "initial_norm", "weight_norm", "val_accuracy"]].to_string(
        index=False, float_format=lambda value: f"{value:.6f}"))
    print("Initialization ablation:")
    print(results.iloc[2:][["run", "initial_train_loss", "train_loss", "val_loss", "val_accuracy"]].to_string(
        index=False, float_format=lambda value: f"{value:.6f}"))
    return runs


if __name__ == "__main__":
    main()
