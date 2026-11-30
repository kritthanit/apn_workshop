"""Test validation checkpoints and a smaller LSTM using the existing PM2.5 seed experiment."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler

SEEDS = tuple(range(42, 71))
LOOKBACK = 30
BATCH_SIZE = 4
EPOCHS = 50
ROOT = Path(__file__).resolve().parent
BASELINE_SOURCE = ROOT / "kritthanit_lstm_pm2,5.py"
METHODS = ("original_epoch_50", "original_best_validation", "small_best_validation")


def load_data():
    raw = pd.read_csv(ROOT / "dataset_pm25.csv", parse_dates=["datetime"]).set_index("datetime")
    cleaned = raw.interpolate(method="linear", limit=7).dropna()
    scaled = MinMaxScaler().fit_transform(cleaned)
    split_train = int(len(scaled) * 0.7)
    split_test = split_train + int(len(scaled) * 0.15)
    return (
        scaled[:split_train], scaled[split_train:split_test], scaled[split_test:],
        cleaned.index[split_test + LOOKBACK:],
    )


def build_original_model(keras, feature_count):
    definition = next(node for node in ast.parse(BASELINE_SOURCE.read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name == "build_lstm_model")
    scope = {name: getattr(keras.layers, name) for name in ("LSTM", "Dense", "Dropout")}
    scope.update(Input=keras.Input, Sequential=keras.Sequential,
                 Adam=keras.optimizers.Adam, RMSprop=keras.optimizers.RMSprop)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(BASELINE_SOURCE), "exec"), scope)
    return scope["build_lstm_model"]((LOOKBACK, feature_count), 16, "rmsprop", 0.001, 0.2)


def best_validation_weights(keras):
    class BestValidationWeights(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.loss = np.inf

        def on_epoch_end(self, epoch, logs=None):
            loss = logs["val_loss"]
            if loss < self.loss:
                self.loss = loss
                self.epoch = epoch + 1
                self.weights = self.model.get_weights()

    return BestValidationWeights()


def train_seed(seed, train, validation, test):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.preprocessing.sequence import TimeseriesGenerator

    # Reuse each worker for multiple seeds. Set TensorFlow options before building its first model.
    if not getattr(train_seed, "configured", False):
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.experimental.enable_op_determinism()
        train_seed.configured = True

    def configure_seed():
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)

    def sequences(data):
        return TimeseriesGenerator(data, data[:, 0], length=LOOKBACK, batch_size=BATCH_SIZE)

    def fit(model, shuffle):
        best = best_validation_weights(keras)
        history = model.fit(sequences(train), validation_data=sequences(validation),
                            epochs=EPOCHS, shuffle=shuffle, callbacks=[best], verbose=0)
        if len(history.history["loss"]) != EPOCHS or not np.isfinite(history.history["val_loss"]).all():
            raise RuntimeError(f"Seed {seed} did not complete a finite training run.")
        return best

    def predict(model):
        return model.predict(sequences(test), verbose=0).ravel()

    configure_seed()
    original = build_original_model(keras, train.shape[1])
    original_best = fit(original, shuffle=True)
    original_final_prediction = predict(original)
    original.set_weights(original_best.weights)
    original_best_prediction = predict(original)

    configure_seed()
    # The compact model removes inter-layer dropout, and training batches stay in time order.
    smaller = keras.Sequential([
        keras.Input(shape=(LOOKBACK, train.shape[1])),
        keras.layers.LSTM(8),
        keras.layers.Dense(1),
    ])
    smaller.compile(optimizer=keras.optimizers.RMSprop(learning_rate=0.001), loss="mse")
    smaller_best = fit(smaller, shuffle=False)
    smaller.set_weights(smaller_best.weights)
    smaller_prediction = predict(smaller)
    return (
        seed,
        (EPOCHS, original_best.epoch, smaller_best.epoch),
        (original_final_prediction, original_best_prediction, smaller_prediction),
    )


def plot_results(scores, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "original_epoch_50": "Original LSTM · epoch 50",
        "original_best_validation": "Original LSTM · best validation",
        "small_best_validation": "8-unit LSTM · best validation",
        "ensemble_5": "Original LSTM · average of 5 seeds",
    }
    fig, ax = plt.subplots(figsize=(9.5, 5), layout="constrained")
    for position, (method, group) in enumerate(scores.groupby("method", sort=False)):
        jitter = np.linspace(-0.11, 0.11, len(group))
        ax.scatter(group["test_r2"], position + jitter, alpha=0.7, s=25)
        ax.scatter(group["test_r2"].mean(), position, color="#18374a", marker="D", s=50, zorder=3)
    ax.set(yticks=range(len(labels)), yticklabels=list(labels.values()), xlabel="Test R²")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_title("PM2.5 LSTM stability across seeds", loc="left", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    train, validation, test, dates = load_data()
    actual = test[LOOKBACK:, 0]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train_seed, seed, train, validation, test) for seed in SEEDS]
        runs = {}
        for job in as_completed(jobs):
            seed, epochs, predictions = job.result()
            runs[seed] = (epochs, predictions)
            print(f"Seed {seed}, {len(runs)}/{len(SEEDS)} complete: "
                  + ", ".join(f"{r2_score(actual, pred):.6f}" for pred in predictions), flush=True)

    rows = []
    frame = pd.DataFrame({"actual_pm25_scaled": actual}, index=dates)
    for method_index, method in enumerate(METHODS):
        for seed in SEEDS:
            epochs, predictions = runs[seed]
            prediction = predictions[method_index]
            rows.append({"method": method, "seed_or_group": str(seed),
                         "selected_epoch": epochs[method_index],
                         "test_r2": r2_score(actual, prediction)})
            frame[f"{method}_{seed}"] = prediction

    # Groups are fixed by seed order, independent of validation and test scores.
    # Five disjoint groups make it possible to measure variation between ensembles.
    for offset in range(0, 25, 5):
        group = SEEDS[offset:offset + 5]
        label = f"{group[0]}–{group[-1]}"
        prediction = np.mean([runs[seed][1][1] for seed in group], axis=0)
        rows.append({"method": "ensemble_5", "seed_or_group": label,
                     "selected_epoch": None, "test_r2": r2_score(actual, prediction)})
        frame[f"ensemble_5_{label}"] = prediction

    scores = pd.DataFrame(rows)
    legacy_csv = ROOT / "outputs" / "seed-sensitivity-42-70" / "seed_results.csv"
    if legacy_csv.is_file():
        legacy = pd.read_csv(legacy_csv)["test_r2_114"].to_numpy()
        current = scores.loc[scores.method == METHODS[0], "test_r2"]
        print(f"Maximum difference from prior 29-seed baseline: {np.max(np.abs(legacy - current)):.6g}", flush=True)

    summary = scores.groupby("method", sort=False).test_r2.agg(["count", "mean", "std", "min", "max"])
    scores.to_csv(args.output / "seed_stability_scores.csv", index=False)
    summary.to_csv(args.output / "seed_stability_summary.csv")
    frame.to_csv(args.output / "test_predictions_by_seed.csv")
    plot_results(scores, args.output / "seed_stability.png")
    print(summary.to_string(float_format=lambda value: f"{value:.6f}"), flush=True)


if __name__ == "__main__":
    main()
