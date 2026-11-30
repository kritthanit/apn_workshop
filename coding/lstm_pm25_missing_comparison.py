"""Compare missing-value strategies using the workshop's LSTM and grid search."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from tempfile import mkdtemp

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

TARGET = "PM2.5"
LOOKBACK = 30
BATCH_SIZE = 4
SEED = 42
METHODS = {
    "interpolate_drop": "Interpolate + drop",
    "missing_indicators": "Median + missing indicators",
}


@dataclass
class Windows:
    inputs: np.ndarray
    targets: pd.Series

    def on_dates(self, dates):
        indices = self.targets.index.get_indexer(dates)
        if (indices < 0).any():
            raise ValueError("A requested date has no input window.")
        return Windows(self.inputs[indices], self.targets.loc[dates])


def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_input_data(data, output):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(data.index, data[TARGET], linewidth=0.8)
    ax.set(title="PM2.5 time series", xlabel="Date", ylabel=TARGET)
    save_plot(fig, output / "01_pm25_time_series.png")

    missing = data.isna()
    missing = missing.loc[:, missing.any()]
    if not missing.empty:
        positions = np.linspace(0, len(data) - 1, min(12, len(data)), dtype=int)
        fig, ax = plt.subplots(figsize=(12, 3.5))
        sns.heatmap(missing.T, cmap=["#28465b", "#edbd40"], vmin=0, vmax=1,
                    xticklabels=False, cbar_kws={"ticks": [0, 1], "label": "0 present, 1 missing"}, ax=ax)
        ax.set_xticks(positions + 0.5, data.index[positions].strftime("%Y-%m-%d"), rotation=35, ha="right")
        ax.set(title="Missing feature values over time", xlabel="Date")
        save_plot(fig, output / "02_missing_values.png")

    fig_hist, hist_axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    fig_box, box_axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for column, hist, box in zip(data, hist_axes.flat, box_axes.flat):
        observed = data[column].dropna()
        hist.hist(observed, bins=30, color="#317594", edgecolor="white")
        hist.set(title=column, ylabel="Days")
        hist.text(0.97, 0.95, f"Median {observed.median():.2f}\nSkew {observed.skew():.2f}",
                  transform=hist.transAxes, ha="right", va="top", fontsize=8)
        sns.boxplot(y=observed, color="#317594", ax=box)
        box.set(title=column, ylabel="")
    for ax in list(hist_axes.flat)[len(data.columns):] + list(box_axes.flat)[len(data.columns):]:
        ax.set_visible(False)
    fig_hist.suptitle("Distribution of numerical features")
    fig_box.suptitle("Boxplots of numerical features")
    save_plot(fig_hist, output / "03_histograms.png")
    save_plot(fig_box, output / "04_boxplots.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Feature correlations")
    save_plot(fig, output / "05_correlation.png")


def make_windows(data, method, scaler, medians, indicator_columns):
    if method == "missing_indicators":
        values = scaler.transform(data.fillna(medians))
        indicators = data[indicator_columns].isna().to_numpy(dtype=np.float32)
        features = np.column_stack([values, indicators])
        inputs = np.lib.stride_tricks.sliding_window_view(features, LOOKBACK, axis=0)
        inputs = inputs[:-1].swapaxes(1, 2).astype(np.float32)
        return Windows(inputs, data[TARGET].iloc[LOOKBACK:])

    windows = []
    positions = []
    for position in range(LOOKBACK, len(data)):
        # Interpolate using only observations available before the prediction date.
        history = data.iloc[:position].interpolate(method="linear", limit=7).dropna()
        if len(history) >= LOOKBACK:
            windows.append(scaler.transform(history.iloc[-LOOKBACK:]))
            positions.append(position)
    return Windows(np.asarray(windows, dtype=np.float32), data[TARGET].iloc[positions])


def prepare_inputs(data, splits, indicator_columns):
    prepared = {}
    train = splits["train"]
    medians = train.median()
    if medians.isna().any():
        raise ValueError(f"No training values for {medians.index[medians.isna()].tolist()}")

    for method in METHODS:
        filled_train = (train.fillna(medians) if method == "missing_indicators"
                        else train.interpolate(method="linear", limit=7).dropna())
        scaler = MinMaxScaler().fit(filled_train)
        windows = {
            name: make_windows(split, method, scaler, medians, indicator_columns)
            for name, split in {**splits, "full": data}.items()
        }
        windows["train"] = windows["train"].on_dates(windows["train"].targets.dropna().index)
        windows["test_all"] = windows["test"]
        names = list(data.columns)
        if method == "missing_indicators":
            names += [f"{column}_missing" for column in indicator_columns]
        metadata = {
            "inputs": names,
            "training_medians": medians.to_dict() if method == "missing_indicators" else {},
            "scale": dict(zip(data.columns, scaler.scale_)),
            "offset": dict(zip(data.columns, scaler.min_)),
            "lookback": LOOKBACK,
        }
        prepared[method] = (windows, metadata)

    # Use identical dates with measured targets when tuning and comparing performance.
    for name in ("validation", "test"):
        observed_dates = [windows[name].targets.dropna().index for windows, _ in prepared.values()]
        common = observed_dates[0].intersection(observed_dates[1])
        if len(common) < 2:
            raise ValueError(f"Need at least two shared observed {name} dates.")
        for windows, _ in prepared.values():
            windows[name] = windows[name].on_dates(common)
    return prepared


def train_method(method, prepared, output, epochs):
    import tensorflow as tf
    from tensorflow import keras

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    output.mkdir()
    windows, metadata = prepared
    (output / "preprocessing.json").write_text(json.dumps(metadata, indent=2) + "\n")
    target_scale, target_offset = metadata["scale"][TARGET], metadata["offset"][TARGET]
    input_shape = windows["train"].inputs.shape[1:]

    def dataset(window, training=False):
        labels = (window.targets.to_numpy() * target_scale + target_offset).astype(np.float32)
        batches = tf.data.Dataset.from_tensor_slices((window.inputs, labels)).batch(BATCH_SIZE)
        if training:
            batches = batches.shuffle(len(batches), seed=SEED)
        return batches.prefetch(1)

    def predict(model, window):
        prediction = model(window.inputs, training=False).numpy().reshape(-1)
        return (prediction - target_offset) / target_scale

    def metrics(actual, predicted):
        return {
            "r2": r2_score(actual, predicted),
            "rmse": np.sqrt(mean_squared_error(actual, predicted)),
            "mae": mean_absolute_error(actual, predicted),
        }

    def fit(optimizer, rate):
        # Use the original network, batch size, learning rates and dropout.
        keras.utils.set_random_seed(SEED)
        model = keras.Sequential([
            keras.Input(shape=input_shape),
            keras.layers.LSTM(16, return_sequences=True),
            keras.layers.Dropout(0.2),
            keras.layers.LSTM(16),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(25, activation="relu"),
            keras.layers.Dense(1),
        ])
        optimizer_class = {"adam": keras.optimizers.Adam, "rmsprop": keras.optimizers.RMSprop}[optimizer]
        model.compile(optimizer=optimizer_class(learning_rate=rate), loss="mse", steps_per_execution=16)
        print(f"{method}: training {optimizer}, lr={rate:g}, {epochs} epochs", flush=True)
        history = model.fit(dataset(windows["train"], training=True), validation_data=dataset(windows["validation"]),
                            epochs=epochs, shuffle=False, verbose=0).history
        if len(history["loss"]) != epochs or not np.isfinite(history["val_loss"]).all():
            raise RuntimeError(f"Incomplete or invalid training for {method}, {optimizer}, lr={rate:g}.")
        print(f"{method}: finished {optimizer}, lr={rate:g}, {len(history['loss'])} epochs, "
              f"validation loss {history['val_loss'][-1]:.6f}", flush=True)
        return model, history

    baseline, baseline_history = fit("rmsprop", 0.001)
    baseline.save(output / "lstm_model_1.keras")
    grid_results = []
    best = None
    for rate, optimizer in product((0.001, 0.01), ("adam", "rmsprop")):
        model, history = fit(optimizer, rate)
        score = metrics(windows["validation"].targets, predict(model, windows["validation"]))
        grid_results.append({"optimizer": optimizer, "learning_rate": rate, **score})
        if best is None or score["r2"] > best["r2"]:
            model.save(output / "lstm_model_2.keras")
            best = grid_results[-1]
            best_history = history
    pd.DataFrame(grid_results).to_csv(output / "grid_search.csv", index=False)

    rows = []
    measured = windows["test"]
    comparison = pd.DataFrame({"actual_pm25": measured.targets})
    for index, history in [(1, baseline_history), (2, best_history)]:
        model = keras.models.load_model(output / f"lstm_model_{index}.keras", compile=False)
        forecast = {}
        for name in ("test_all", "full"):
            window = windows[name]
            forecast[name] = pd.DataFrame({"actual_pm25": window.targets, "predicted_pm25": predict(model, window)})
        paired = forecast["test_all"].loc[measured.targets.index].assign(actual_pm25=measured.targets)
        comparison[f"model_{index}_pm25"] = paired["predicted_pm25"]
        rows.append({"method": method, "model": index, "test_days": len(paired),
                     **metrics(paired["actual_pm25"], paired["predicted_pm25"])})
        plot_model(output, index, history, forecast, windows["validation"].targets.var(ddof=0) * target_scale**2)
        forecast["test_all"].to_csv(output / f"model_{index}_test_predictions.csv")
    print(f"{method}: completed 5 training runs; best grid config {best}", flush=True)
    return rows, comparison


def plot_model(output, index, history, forecast, val_variance):
    fig, (loss, r2) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    epochs = np.arange(1, len(history["loss"]) + 1)
    loss.plot(epochs, history["loss"], label="Training")
    loss.plot(epochs, history["val_loss"], label="Validation")
    loss.set(xlabel="Epoch", ylabel="Scaled MSE", title="Loss")
    loss.legend()
    val_loss = np.asarray(history["val_loss"])
    r2_scores = 1 - val_loss / val_variance if val_variance else (val_loss == 0).astype(float)
    pd.DataFrame({"epoch": epochs, **history, "val_r2": r2_scores}).to_csv(
        output / f"model_{index}_history.csv", index=False
    )
    r2.plot(epochs, r2_scores)
    r2.set(xlabel="Epoch", ylabel="R²", title="Validation R²")
    fig.suptitle(f"Model {index} learning curves")
    save_plot(fig, output / f"model_{index}_learning_curves.png")

    for name, frame in forecast.items():
        fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
        ax.plot(frame.index, frame["actual_pm25"], label="Observed")
        ax.plot(frame.index, frame["predicted_pm25"], "--", label="Predicted")
        title = "Test set" if name == "test_all" else "Full period (includes training dates)"
        ax.set(title=f"Model {index} · {title}", xlabel="Date", ylabel="PM2.5 (original scale)")
        ax.legend()
        save_plot(fig, output / f"model_{index}_{'test' if name == 'test_all' else name}_predictions.png")


def plot_comparison(output, results, comparison):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True, layout="constrained")
    span = comparison.max().max() - comparison.min().min()
    lower = comparison.min().min() - 0.04 * span
    upper = comparison.max().max() + 0.04 * span
    for row, (method, label) in enumerate(METHODS.items()):
        for column, model in enumerate((1, 2)):
            ax = axes[row, column]
            score = results.loc[(results["method"] == method) & (results["model"] == model)].iloc[0]
            ax.scatter(comparison["actual_pm25"], comparison[f"{method}_model_{model}_pm25"],
                       s=24, alpha=0.72, color=("#20738d", "#994d71")[row])
            ax.plot([lower, upper], [lower, upper], "--", color="#515b68", linewidth=1.2)
            ax.set(xlim=(lower, upper), ylim=(lower, upper), aspect="equal", title=f"{label} · Model {model}",
                   xlabel="Observed PM2.5", ylabel="Predicted PM2.5")
            ax.text(0.04, 0.96, f"RMSE {score.rmse:.2f}\nMAE {score.mae:.2f}\nR² {score.r2:.3f}",
                    transform=ax.transAxes, va="top", bbox={"facecolor": "white", "edgecolor": "#cccccc"})
            ax.grid(alpha=0.2)
            ax.set_axisbelow(True)
    fig.suptitle(f"PM2.5 predictions on {len(comparison)} shared test days")
    save_plot(fig, output / "test_scatter_comparison.png")


def run_original_reference(raw, indicator_columns, output, reference, epochs):
    # Reconstruct the original splits and scaler so the saved baseline can be
    # evaluated exactly as before. The original scaler was fitted before splitting.
    legacy = raw.interpolate(method="linear", limit=7).dropna()
    train_end = int(len(legacy) * 0.7)
    val_end = train_end + int(len(legacy) * 0.15)
    validation_start = legacy.index[train_end]
    test_start = legacy.index[val_end]
    legacy_test = legacy.iloc[val_end:]
    test_dates = legacy_test.index[LOOKBACK:]
    validation_dates = legacy.index[train_end + LOOKBACK:val_end]
    scaler = MinMaxScaler().fit(legacy)
    train = raw.loc[raw.index < validation_start]
    validation = raw.loc[(raw.index >= validation_start) & (raw.index < test_start)]
    test = raw.loc[raw.index >= test_start]
    medians = train.median()
    if medians.isna().any():
        raise ValueError("Every feature needs an observed value in the training period.")

    method = "missing_indicators"
    windows = {
        name: make_windows(split, method, scaler, medians, indicator_columns)
        for name, split in {"train": train, "validation": validation, "test_all": test, "full": raw}.items()
    }
    windows["train"] = windows["train"].on_dates(windows["train"].targets.dropna().index)
    observed_validation = windows["validation"].targets.dropna().index
    windows["validation"] = windows["validation"].on_dates(validation_dates.intersection(observed_validation))
    aligned_test = windows["test_all"].on_dates(test_dates)
    windows["test"] = Windows(aligned_test.inputs, legacy.loc[test_dates, TARGET])
    metadata = {
        "inputs": list(raw.columns) + [f"{column}_missing" for column in indicator_columns],
        "training_medians": medians.to_dict(),
        "scale": dict(zip(raw.columns, scaler.scale_)),
        "offset": dict(zip(raw.columns, scaler.min_)),
        "lookback": LOOKBACK,
        "reference_run": str(reference),
        "validation_start": str(validation_start.date()),
        "test_start": str(test_start.date()),
        "scaler_fit": "Original full cleaned dataset",
    }
    print(f"Frozen reference: {reference}", flush=True)
    print(f"Indicator inputs {windows['train'].inputs.shape[1:]}; {len(test_dates)} original test dates, "
          f"{raw.loc[test_dates, TARGET].notna().sum()} with observed targets.", flush=True)
    with ProcessPoolExecutor(max_workers=1) as pool:
        pool.submit(train_method, method, (windows, metadata), output / method, epochs).result()
    evaluate_original_reference(raw, legacy_test, scaler, reference, aligned_test.inputs, output)


def evaluate_original_reference(raw, legacy_test, scaler, reference, indicator_inputs, output):
    import tensorflow as tf
    from tensorflow import keras

    tf.config.set_visible_devices([], "GPU")
    values = scaler.transform(legacy_test)
    reference_inputs = np.lib.stride_tricks.sliding_window_view(values, LOOKBACK, axis=0)
    reference_inputs = reference_inputs[:-1].swapaxes(1, 2).astype(np.float32)
    test_dates = legacy_test.index[LOOKBACK:]
    comparison = pd.DataFrame({
        "actual_pm25": legacy_test.loc[test_dates, TARGET],
        "target_observed": raw.loc[test_dates, TARGET].notna(),
    })
    for index in (1, 2):
        for method, directory, inputs in (
            ("interpolate_drop", reference, reference_inputs),
            ("missing_indicators", output / "missing_indicators", indicator_inputs),
        ):
            model = keras.models.load_model(directory / f"lstm_model_{index}.keras", compile=False)
            predicted = model(inputs, training=False).numpy().reshape(-1)
            comparison[f"{method}_model_{index}_pm25"] = (predicted - scaler.min_[0]) / scaler.scale_[0]

    rows = []
    for scope, subset in (("original_test", comparison),
                          ("observed_only", comparison.loc[comparison["target_observed"]])):
        for name in METHODS:
            for index in (1, 2):
                actual, predicted = subset["actual_pm25"], subset[f"{name}_model_{index}_pm25"]
                rows.append({"scope": scope, "method": name, "model": index, "test_days": len(subset),
                             "r2": r2_score(actual, predicted),
                             "rmse": np.sqrt(mean_squared_error(actual, predicted)),
                             "mae": mean_absolute_error(actual, predicted)})
    results = pd.DataFrame(rows)
    results.to_csv(output / "test_metrics.csv", index=False)
    comparison.to_csv(output / "paired_test_predictions.csv")
    plot_comparison(output, results.loc[results["scope"] == "original_test"],
                    comparison.drop(columns="target_observed"))
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per model (default: 50)")
    parser.add_argument("--reference-run", type=Path, help="Compare with saved models on their original test dates")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    source = Path(__file__).resolve().parent
    raw = pd.read_csv(source / "dataset_pm25.csv", parse_dates=["datetime"]).set_index("datetime").sort_index()
    if not raw.index.equals(pd.date_range(raw.index[0], periods=len(raw), freq="D", name="datetime")):
        raise ValueError("Expected one row per calendar day. Reindex missing dates before running.")
    indicator_columns = raw.columns[raw.isna().any()].tolist()
    train_end = int(len(raw) * 0.7)
    val_end = train_end + int(len(raw) * 0.15)
    splits = {"train": raw.iloc[:train_end], "validation": raw.iloc[train_end:val_end], "test": raw.iloc[val_end:]}

    output_root = source / "outputs"
    output_root.mkdir(exist_ok=True)
    prefix = "original-reference-" if args.reference_run is not None else "missing-comparison-"
    output = Path(mkdtemp(prefix=prefix, dir=output_root))
    print(f"Output directory: {output}", flush=True)
    print(f"Daily input rows retained by indicator method: {len(raw)}", flush=True)
    print(f"Missing values by feature: {raw[indicator_columns].isna().sum().to_dict()}", flush=True)
    if args.reference_run is not None:
        reference = args.reference_run.resolve()
        for index in (1, 2):
            if not (reference / f"lstm_model_{index}.keras").is_file():
                parser.error(f"Missing saved Model {index} in {reference}")
        plot_input_data(raw, output)
        run_original_reference(raw, indicator_columns, output, reference, args.epochs)
        return

    for name, split in splits.items():
        print(f"{name}: {split.index[0].date()} through {split.index[-1].date()}", flush=True)
    plot_input_data(raw, output)
    prepared = prepare_inputs(raw, splits, indicator_columns)
    for method, (windows, _) in prepared.items():
        print(f"{method}: {len(windows['train'].inputs)} train, {len(windows['validation'].inputs)} validation, "
              f"{len(windows['test'].inputs)} shared test windows; {windows['train'].inputs.shape[1:]} input shape",
              flush=True)

    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(train_method, method, prepared[method], output / method, args.epochs)
                for method in METHODS]
        trained = [job.result() for job in jobs]
    results = pd.DataFrame([row for rows, _ in trained for row in rows])
    comparison = trained[0][1][["actual_pm25"]].copy()
    for method, (_, predictions) in zip(METHODS, trained):
        if not predictions["actual_pm25"].equals(comparison["actual_pm25"]):
            raise ValueError("The two methods were evaluated against different observations.")
        for name in ("model_1_pm25", "model_2_pm25"):
            comparison[f"{method}_{name}"] = predictions[name]
    results.to_csv(output / "test_metrics.csv", index=False)
    comparison.to_csv(output / "paired_test_predictions.csv")
    plot_comparison(output, results, comparison)
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"), flush=True)


if __name__ == "__main__":
    main()
