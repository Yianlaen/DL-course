"""Validation-based MLP tuning with Adam, L2, and early stopping."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from mlp_numpy import MLP
from modules import CrossEntropy, Linear
from train_mlp_numpy import accuracy, make_data, plot_results


class Adam:
    def __init__(self, model, learning_rate=0.001, l2=0.001):
        self.layers = [layer for layer in model.layers if isinstance(layer, Linear)]
        self.learning_rate, self.l2 = learning_rate, l2
        self.m = [{name: np.zeros_like(value) for name, value in layer.params.items()}
                  for layer in self.layers]
        self.v = [{name: np.zeros_like(value) for name, value in layer.params.items()}
                  for layer in self.layers]
        self.t = 0

    def step(self):
        self.t += 1
        for layer, m, v in zip(self.layers, self.m, self.v):
            for name, parameter in layer.params.items():
                gradient = layer.grads[name]
                if name == "weight":
                    gradient = gradient + self.l2 * parameter
                m[name] *= 0.9
                m[name] += 0.1 * gradient
                v[name] *= 0.999
                v[name] += 0.001 * gradient ** 2
                m_hat = m[name] / (1 - 0.9 ** self.t)
                v_hat = v[name] / (1 - 0.999 ** self.t)
                parameter -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)


def weight_norm(layers):
    return np.sqrt(sum(np.sum(layer.params["weight"] ** 2) for layer in layers))


def fit(x_train, y_train, x_val, y_val, layers, units, l2, max_epochs=3000, patience=20,
        initialization="he", target_loss=0.01):
    """Train on preprocessed arrays, selecting a checkpoint by validation loss."""
    started = perf_counter()
    model = MLP(2, [units] * layers, 2, rng=np.random.RandomState(42))
    optimizer = Adam(model, l2=l2)
    if initialization == "standard_normal":
        # Undo He scaling, retaining the same Gaussian draws and zero biases.
        for layer in optimizer.layers:
            layer.params["weight"] /= np.sqrt(2 / layer.params["weight"].shape[0])
    initial_weight_norm = weight_norm(optimizer.layers)
    loss = CrossEntropy()
    initial_train_loss = loss.forward(model.forward(x_train), y_train)
    initial_val_loss = loss.forward(model.forward(x_val), y_val)
    rows = []
    best_loss, progress_loss = np.inf, np.inf
    target_epoch, target_time = np.nan, np.nan
    stale = 0
    for epoch in range(1, max_epochs + 1):
        predictions = model.forward(x_train)
        model.backward(loss.backward(predictions, y_train))
        optimizer.step()
        if epoch % 10 == 0 or epoch == max_epochs:
            train_predictions = model.forward(x_train)
            val_predictions = model.forward(x_val)
            val_loss = loss.forward(val_predictions, y_val)
            rows.append({"epoch": epoch,
                         "train_accuracy": accuracy(train_predictions, y_train),
                         "val_accuracy": accuracy(val_predictions, y_val),
                         "train_loss": loss.forward(train_predictions, y_train),
                         "val_loss": val_loss,
                         "weight_norm": weight_norm(optimizer.layers)})
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_parameters = [{name: value.copy() for name, value in layer.params.items()}
                                   for layer in optimizer.layers]
            if val_loss < progress_loss - 1e-5:
                progress_loss, stale = val_loss, 0
            else:
                stale += 1
            rows[-1]["time_s"] = perf_counter() - started
            if np.isnan(target_time) and val_loss <= target_loss:
                target_epoch, target_time = epoch, rows[-1]["time_s"]
            if patience is not None and stale >= patience:
                break

    elapsed = perf_counter() - started
    for layer, parameters in zip(optimizer.layers, best_parameters):
        for name, value in parameters.items():
            layer.params[name][...] = value
    train_predictions = model.forward(x_train)
    val_predictions = model.forward(x_val)
    return {"layers": layers, "units": units, "l2": l2, "best_epoch": best_epoch,
            "stop_epoch": epoch, "train_accuracy": accuracy(train_predictions, y_train),
            "val_accuracy": accuracy(val_predictions, y_val),
            "train_loss": loss.forward(train_predictions, y_train),
            "val_loss": loss.forward(val_predictions, y_val),
            "best_val_accuracy": max(row["val_accuracy"] for row in rows),
            "target_loss": target_loss, "target_reached": not np.isnan(target_time),
            "target_epoch": target_epoch, "target_time_s": target_time,
            "train_time_s": elapsed, "epochs_per_s": epoch / elapsed,
            "stop_reason": "patience" if patience is not None and stale >= patience else "epoch_limit",
            "initial_weight_norm": initial_weight_norm,
            "initial_train_loss": initial_train_loss, "initial_val_loss": initial_val_loss,
            "model": model, "history": pd.DataFrame(rows)}


def main(max_epochs=3000, patience=20, target_loss=0.01):
    data, x, y, splits = make_data(validation=True)
    train_indices, val_indices = splits["train"], splits["val"]
    scaler = StandardScaler().fit(x[train_indices])
    standardized = scaler.transform(x)
    runs = []
    Path("assets").mkdir(exist_ok=True)
    # Sequential fits avoid CPU contention in the training-speed comparison.
    with threadpool_limits(limits=1, user_api="blas"):
        for layers, units in product([1, 2], [20, 40]):
            run = fit(standardized[train_indices], y[train_indices],
                      standardized[val_indices], y[val_indices], layers, units,
                      0.0001, max_epochs, patience, target_loss=target_loss)
            runs.append(run)
            print(f"{run['layers']}x{run['units']}, L2={run['l2']}: "
                  f"val={run['val_accuracy']:.2f}%, loss={run['val_loss']:.5f}, "
                  f"best epoch={run['best_epoch']}, stopped={run['stop_epoch']}, "
                  f"target={run['target_time_s']:.3f}s, total={run['train_time_s']:.3f}s", flush=True)

    # Keep the smallest architecture for the tuned run and all controls.
    best = next(run for run in runs if run["layers"] == 1 and run["units"] == 20)
    results = pd.DataFrame([{key: value for key, value in run.items()
                             if key not in ("model", "history")} for run in runs])
    results.to_csv("assets/mlp_tuning.csv", index=False)
    pd.concat([run["history"].assign(layers=run["layers"], units=run["units"])
               for run in runs]).to_json("assets/mlp_tuning_histories.json", orient="records", double_precision=15)
    print(results.sort_values("val_loss").to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Selected: {best['layers']}x{best['units']}, L2={best['l2']}, epoch={best['best_epoch']}")
    # Test only the fixed 2→20→2 model at its validation-selected checkpoint.
    test_predictions = best["model"].forward(standardized[splits["test"]])
    test_accuracy = accuracy(test_predictions, y[splits["test"]])
    test_loss = CrossEntropy().forward(test_predictions, y[splits["test"]])
    print(f"Selected scores: train={best['train_accuracy']:.4f}%, "
          f"val={best['val_accuracy']:.4f}%, test={test_accuracy:.4f}%")
    print(f"Selected CE: train={best['train_loss']:.6f}, val={best['val_loss']:.6f}, test={test_loss:.6f}")
    selected = results[(results.layers == 1) & (results.units == 20)].iloc[0].to_dict()
    pd.DataFrame([{**selected, "test_accuracy": test_accuracy, "test_loss": test_loss}]).to_csv(
        "assets/mlp_tuned_summary.csv", index=False)
    title = (f"Standardized MLP: {best['layers']}x{best['units']}, Adam lr=0.001, L2={best['l2']}, "
             f"selected epoch {best['best_epoch']}")
    plot_results(best["model"], data, best["history"], title, "mlp_tuned.png",
                 best["best_epoch"], scaler=scaler)
    plot_tuning(results)
    with threadpool_limits(limits=1, user_api="blas"):
        raw = fit(x[train_indices], y[train_indices], x[val_indices], y[val_indices],
                  best["layers"], best["units"], best["l2"], max_epochs, patience)
    plot_standardization_ablation(raw, best).to_csv("assets/mlp_standardization.csv", index=False)
    best["scaler"] = scaler
    return best, results, {"test_accuracy": test_accuracy, "test_loss": test_loss}


def plot_standardization_ablation(raw, standardized):
    """Reuse the selected standardized fit and change only input preprocessing."""
    fig, (curves, losses) = plt.subplots(1, 2, figsize=(10, 4))
    rows = []
    for label, run, color in [("Raw", raw, "tab:orange"), ("Standardized", standardized, "tab:blue")]:
        history = run["history"]
        for split, style in [("train", "--"), ("val", "-")]:
            curves.plot(history.epoch, history[f"{split}_accuracy"], color=color,
                        linestyle=style, label=f"{label}, {split}")
            losses.semilogy(history.epoch, history[f"{split}_loss"], color=color,
                            linestyle=style, label=f"{label}, {split}")
        losses.scatter(run["best_epoch"], run["val_loss"], color=color, zorder=3)
        rows.append({"inputs": label, **{key: run[key] for key in [
            "best_epoch", "stop_epoch", "train_accuracy", "val_accuracy", "val_loss"]}})
    curves.set(xlabel="Epoch", ylabel="Accuracy (%)", ylim=(0, 100), title="Accuracy")
    losses.set(xlabel="Epoch", ylabel="Mean cross-entropy (log scale)", title="Data loss")
    for ax in (curves, losses):
        ax.legend(fontsize=8)
    fig.suptitle(f"Standardization ablation: {standardized['layers']}x{standardized['units']}, "
                 f"L2={standardized['l2']}")
    fig.tight_layout()
    fig.savefig("assets/mlp_standardization.png", dpi=150)
    plt.close(fig)
    results = pd.DataFrame(rows)
    print("Standardization ablation (fixed selected configuration):")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    return results


def plot_tuning(results):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, column, title in zip(axes.flat,
                                 ["target_time_s", "val_loss", "best_val_accuracy", "epochs_per_s"],
                                 ["Seconds to target (NR = not reached)", "Best validation CE",
                                  "Best validation accuracy (%)", "Epochs per second"]):
        values = results.pivot(index="layers", columns="units", values=column)
        array = values.to_numpy()
        finite = array[np.isfinite(array)]
        scale = LogNorm(vmin=finite.min(), vmax=finite.max()) if column in ("target_time_s", "val_loss") and finite.size else None
        heatmap = ax.imshow(np.ma.masked_invalid(array), aspect="auto", norm=scale,
                            cmap="viridis" if column in ("best_val_accuracy", "epochs_per_s") else "viridis_r",
                            vmin=0 if column == "best_val_accuracy" else None,
                            vmax=100 if column == "best_val_accuracy" else None)
        for row in range(len(values)):
            for col in range(len(values.columns)):
                value = values.iloc[row, col]
                label = "NR" if pd.isna(value) else (f"{value:.1f}" if column == "best_val_accuracy" else f"{value:.3g}")
                ax.text(col, row, label, ha="center", va="center", color="white",
                        bbox={"facecolor": "black", "alpha": 0.4, "edgecolor": "none"})
        ax.set(xticks=range(len(values.columns)), xticklabels=values.columns,
               yticks=range(len(values.index)), yticklabels=values.index,
               xlabel="Units per hidden layer", ylabel="Hidden layers", title=title)
        fig.colorbar(heatmap, ax=ax)
    fig.suptitle(f"Architecture grid: full-batch Adam, validation CE target ≤ {results.target_loss.iloc[0]:g}")
    fig.savefig("assets/mlp_tuning.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_epochs", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=20, help="Evaluations without significant improvement")
    parser.add_argument("--target_loss", type=float, default=0.01)
    main(**vars(parser.parse_args()))
