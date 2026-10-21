"""Batch-size/Adam-rate grid for a 2→20→2 MLP, timed in fresh processes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from mlp_numpy import MLP
from modules import CrossEntropy
from train_mlp_numpy import accuracy, make_data, plot_results
from tune_mlp_numpy import Adam


def snapshot(layers):
    return [{key: value.copy() for key, value in layer.params.items()} for layer in layers]


def rss_mib(field="VmRSS"):
    # /proc's VmHWM resets at exec, unlike getrusage's inherited high-water mark.
    status = Path("/proc/self/status").read_text().splitlines()
    return float(next(line for line in status if line.startswith(f"{field}:")).split()[1]) / 1024


def fit(x_train, y_train, x_val, y_val, batch_size, learning_rate,
        max_epochs=3000, patience=20, target_loss=0.001):
    start_rss = rss_mib()
    started = perf_counter()
    model = MLP(2, [20], 2, rng=np.random.RandomState(42))
    optimizer = Adam(model, learning_rate=learning_rate, l2=0.0001)
    shuffle_rng = np.random.RandomState(42)
    loss = CrossEntropy()
    best_loss, progress_loss, stale = np.inf, np.inf, 0
    target_epoch, target_time = np.nan, np.nan
    rows, epoch_times = [], []
    update_time = 0
    updates_per_epoch = (len(x_train) + batch_size - 1) // batch_size
    for epoch in range(1, max_epochs + 1):
        epoch_started = perf_counter()
        indices = (np.arange(len(x_train)) if batch_size >= len(x_train)
                   else shuffle_rng.permutation(len(x_train)))
        for start in range(0, len(x_train), batch_size):
            batch = indices[start:start + batch_size]
            predictions = model.forward(x_train[batch])
            model.backward(loss.backward(predictions, y_train[batch]))
            optimizer.step()
        update_time += perf_counter() - epoch_started
        if epoch % 10 == 0 or epoch == max_epochs:
            train_predictions = model.forward(x_train)
            val_predictions = model.forward(x_val)
            val_loss = loss.forward(val_predictions, y_val)
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_parameters = snapshot(optimizer.layers)
            if val_loss < progress_loss - 1e-5:
                progress_loss, stale = val_loss, 0
            else:
                stale += 1
            row = {"epoch": epoch,
                   "train_accuracy": accuracy(train_predictions, y_train),
                   "val_accuracy": accuracy(val_predictions, y_val),
                   "train_loss": loss.forward(train_predictions, y_train), "val_loss": val_loss}
            row["time_s"] = perf_counter() - started
            rows.append(row)
            if np.isnan(target_time) and val_loss <= target_loss:
                target_epoch, target_time = epoch, row["time_s"]
            if epoch % 100 == 0:
                print(f"Progress B={batch_size}, lr={learning_rate}, epoch={epoch}: "
                      f"val CE={val_loss:.6f}, best={best_loss:.6f}", flush=True)
        epoch_times.append(perf_counter() - epoch_started)
        if stale >= patience:
            break
    elapsed = perf_counter() - started
    stopped_parameters = snapshot(optimizer.layers)
    stopped = rows[-1]
    for layer, parameters in zip(optimizer.layers, best_parameters):
        for key, value in parameters.items():
            layer.params[key][...] = value
    train_predictions = model.forward(x_train)
    val_predictions = model.forward(x_val)
    parameters_bytes = sum(value.nbytes for layer in optimizer.layers for value in layer.params.values())
    moments_bytes = sum(value.nbytes for moment in optimizer.m + optimizer.v for value in moment.values())
    return {"batch_size": batch_size, "learning_rate": learning_rate,
            "target_loss": target_loss, "target_reached": not np.isnan(target_time),
            "target_epoch": target_epoch, "target_time_s": target_time,
            "target_updates": target_epoch * updates_per_epoch,
            "best_epoch": best_epoch, "stop_epoch": epoch,
            "stop_reason": "patience" if stale >= patience else "epoch_limit",
            "train_loss": loss.forward(train_predictions, y_train),
            "val_loss": loss.forward(val_predictions, y_val),
            "train_accuracy": accuracy(train_predictions, y_train),
            "val_accuracy": accuracy(val_predictions, y_val),
            "best_val_accuracy": max(row["val_accuracy"] for row in rows),
            "stop_train_loss": stopped["train_loss"], "stop_val_loss": stopped["val_loss"],
            "stop_train_accuracy": stopped["train_accuracy"], "stop_val_accuracy": stopped["val_accuracy"],
            "train_time_s": elapsed, "update_time_s": update_time,
            "median_epoch_s": np.median(epoch_times), "epochs_per_s": epoch / elapsed,
            "examples_per_s": len(x_train) * epoch / elapsed,
            "updates": epoch * updates_per_epoch, "updates_per_s": epoch * updates_per_epoch / elapsed,
            "start_rss_mib": start_rss,
            "peak_rss_mib": rss_mib("VmHWM"),
            "parameters_mib": parameters_bytes / 2**20, "adam_moments_mib": moments_bytes / 2**20,
            "model": model, "stopped_parameters": stopped_parameters, "history": pd.DataFrame(rows)}


def measured_fit(*args):
    with threadpool_limits(limits=1, user_api="blas"):
        return fit(*args)


def choose_run(runs):
    reached = [run for run in runs if run["target_reached"]]
    if reached:
        return min(reached, key=lambda run: run["target_time_s"])
    return min(runs, key=lambda run: run["val_loss"])


def plot_search(results, winners, target_loss):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), layout="constrained")
    for ax, column, title in zip(axes, ["target_time_s", "val_loss", "best_val_accuracy"],
                                 ["Seconds to target (NR = not reached)", "Best validation CE", "Best validation accuracy (%)"]):
        values = results.pivot(index="learning_rate", columns="batch_size", values=column)
        array = values.to_numpy()
        finite = array[np.isfinite(array)]
        is_accuracy = column == "best_val_accuracy"
        scale = LogNorm(vmin=finite.min(), vmax=finite.max()) if finite.size and not is_accuracy else None
        im = ax.imshow(np.ma.masked_invalid(array), aspect="auto",
                       cmap="viridis" if is_accuracy else "viridis_r", norm=scale)
        for row in range(len(values)):
            for col in range(len(values.columns)):
                value = values.iloc[row, col]
                label = "NR" if pd.isna(value) else (f"{value:.1f}" if is_accuracy else
                                                    f"{value:.2e}".replace("e-0", "e-")
                                                    if column == "val_loss" else f"{value:.2g}")
                ax.text(col, row, label, ha="center", va="center",
                        fontsize=6 if column == "val_loss" else 7, color="white",
                        bbox={"facecolor": "black", "alpha": 0.35, "pad": 1, "edgecolor": "none"})
        ax.set(xticks=range(len(values.columns)), xticklabels=values.columns,
               yticks=range(len(values.index)), yticklabels=values.index,
               xlabel="Batch size", ylabel="Adam learning rate", title=title)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"2→20→2 MLP: time to validation CE ≤ {target_loss:g} and best validation metrics")
    fig.savefig("assets/mlp_batch_search.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
    positions = np.arange(len(winners))
    for ax, column, label in zip(axes, ["target_time_s", "train_time_s", "epochs_per_s", "peak_rss_mib"],
                                 ["Seconds to target", "Total training time (s)", "Epochs per second", "Peak process RSS (MiB)"]):
        ax.bar(positions, [run[column] for run in winners])
        ax.set(xticks=positions, xticklabels=[run["batch_size"] for run in winners],
               xlabel="Batch size", ylabel=label)
    fig.suptitle("Cost at the fastest target-reaching rate for each batch size")
    fig.savefig("assets/mlp_batch_cost.png", dpi=150)
    plt.close(fig)


def main(max_epochs=3000, patience=20, target_loss=0.001):
    data, x, y, splits = make_data(validation=True)
    train, val, test = splits["train"], splits["val"], splits["test"]
    scaler = StandardScaler().fit(x[train])
    x = scaler.transform(x)
    Path("assets").mkdir(exist_ok=True)
    runs = []
    started = perf_counter()
    for batch_size in [1, 4, 16, 32, 64, 128, 256, len(train)]:
        for learning_rate in [0.0001, 0.001, 0.01]:
            # A new worker per run isolates OS memory peaks. Runs are sequential for timing.
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
                run = pool.submit(measured_fit, x[train], y[train], x[val], y[val],
                                  batch_size, learning_rate, max_epochs, patience, target_loss).result()
            runs.append(run)
            results = pd.DataFrame([{key: value for key, value in result.items()
                                     if key not in ("model", "history", "stopped_parameters")} for result in runs])
            results.to_csv("assets/mlp_batch_search.csv", index=False)
            histories = pd.concat([result["history"].assign(batch_size=result["batch_size"],
                                                           learning_rate=result["learning_rate"]) for result in runs])
            histories.to_json("assets/mlp_batch_histories.json", orient="records", double_precision=15)
            target = f"{run['target_time_s']:.3f}s at epoch {run['target_epoch']:.0f}" if run["target_reached"] else "not reached"
            print(f"B={batch_size}, lr={learning_rate}: target {target}, "
                  f"stop CE={run['stop_val_loss']:.6f}, best CE={run['val_loss']:.6f}, "
                  f"best/stop={run['best_epoch']}/{run['stop_epoch']}, {run['stop_reason']}, "
                  f"total={run['train_time_s']:.2f}s, peak RSS={run['peak_rss_mib']:.1f}MiB", flush=True)
    search_time = perf_counter() - started
    best = choose_run(runs)
    with threadpool_limits(limits=1, user_api="blas"):
        # Both checkpoints are tested only after selecting a configuration by validation target time.
        predictions = best["model"].forward(x[test])
        test_metrics = {"test_accuracy": accuracy(predictions, y[test]),
                        "test_loss": CrossEntropy().forward(predictions, y[test])}
        layers = [layer for layer in best["model"].layers if hasattr(layer, "params")]
        best_parameters = snapshot(layers)
        for layer, parameters in zip(layers, best["stopped_parameters"]):
            for key, value in parameters.items():
                layer.params[key][...] = value
        predictions = best["model"].forward(x[test])
        test_metrics.update(stop_test_accuracy=accuracy(predictions, y[test]),
                            stop_test_loss=CrossEntropy().forward(predictions, y[test]))
        for layer, parameters in zip(layers, best_parameters):
            for key, value in parameters.items():
                layer.params[key][...] = value
        selected = results[(results.batch_size == best["batch_size"]) &
                           (results.learning_rate == best["learning_rate"])].iloc[0].to_dict()
        pd.DataFrame([{**selected, **test_metrics, "search_time_s": search_time}]).to_csv(
            "assets/mlp_batch_selected.csv", index=False)
        winners = [choose_run([run for run in runs if run["batch_size"] == size])
                   for size in sorted(results.batch_size.unique())]
        plot_search(results, winners, target_loss)
        plot_results(best["model"], data, best["history"],
                     f"Fastest to target: Adam 2→20→2, L2=0.0001, batch={best['batch_size']}, lr={best['learning_rate']}",
                     "mlp_batch_selected.png", best["best_epoch"], scaler=scaler)
    print(f"Fastest to target: B={best['batch_size']}, lr={best['learning_rate']}, "
          f"target={best['target_time_s']:.3f}s, best/stop epochs={best['best_epoch']}/{best['stop_epoch']}", flush=True)
    print(f"Test results: {test_metrics}. Total search time: {search_time:.2f}s", flush=True)
    return best, results, test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_epochs", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--target_loss", type=float, default=0.001)
    main(**vars(parser.parse_args()))
