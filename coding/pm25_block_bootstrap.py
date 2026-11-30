"""Compare moving-block bootstrap and bagging on the original PM2.5 LSTM split."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from pm25_seed_stability import (
    BATCH_SIZE, EPOCHS, LOOKBACK, ROOT, SEEDS, best_validation_weights, build_original_model, load_data,
)

BLOCK_WINDOWS = 30
GROUP_SIZE = 5


def sample_blocks(window_count, seed):
    if window_count < BLOCK_WINDOWS:
        raise ValueError("The training split is shorter than one bootstrap block.")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, window_count - BLOCK_WINDOWS + 1, size=ceil(window_count / BLOCK_WINDOWS))
    indices = (starts[:, None] + np.arange(BLOCK_WINDOWS)).ravel()[:window_count]
    return starts, indices


def train_bootstrap(seed, train, validation, test):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.preprocessing.sequence import TimeseriesGenerator

    if not getattr(train_bootstrap, "configured", False):
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.experimental.enable_op_determinism()
        train_bootstrap.configured = True
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)

    # Form intact input/target pairs before sampling, so adjacent bootstrap
    # blocks cannot create artificial jumps inside an LSTM input window.
    windows = np.lib.stride_tricks.sliding_window_view(train, LOOKBACK, axis=0)
    windows = windows[:-1].swapaxes(1, 2)
    targets = train[LOOKBACK:, 0]
    starts, indices = sample_blocks(len(targets), seed)

    class BootstrapBatches(keras.utils.PyDataset):
        def __len__(self):
            return ceil(len(indices) / BATCH_SIZE)

        def __getitem__(self, batch):
            positions = indices[batch * BATCH_SIZE:(batch + 1) * BATCH_SIZE]
            return windows[positions], targets[positions]

    def sequences(data):
        return TimeseriesGenerator(data, data[:, 0], length=LOOKBACK, batch_size=BATCH_SIZE)

    model = build_original_model(keras, train.shape[1])
    best = best_validation_weights(keras)
    history = model.fit(BootstrapBatches(), validation_data=sequences(validation), epochs=EPOCHS,
                        callbacks=[best], verbose=0)
    if len(history.history["loss"]) != EPOCHS or not np.isfinite(history.history["val_loss"]).all():
        raise RuntimeError(f"Seed {seed} did not complete a finite training run.")
    final_prediction = model.predict(sequences(test), verbose=0).ravel()
    model.set_weights(best.weights)
    best_prediction = model.predict(sequences(test), verbose=0).ravel()
    return seed, best.epoch, starts, len(np.unique(indices)), final_prediction, best_prediction


def plot_results(scores, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "original_epoch_50": "Original LSTM · epoch 50",
        "bootstrap_epoch_50": "Block bootstrap · epoch 50",
        "bootstrap_best_validation": "Block bootstrap · best validation",
        "bootstrap_bagging_5": "Block bootstrap · bagging of 5",
    }
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    for position, (method, group) in enumerate(scores.groupby("method", sort=False)):
        jitter = np.linspace(-0.12, 0.12, len(group))
        ax.scatter(group["test_r2"], position + jitter, s=25, alpha=0.7)
        ax.scatter(group["test_r2"].mean(), position, marker="D", s=50, color="#18374a")
    ax.set(yticks=range(len(labels)), yticklabels=list(labels.values()), xlabel="Test R²")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_title("PM2.5 LSTM · moving-block bootstrap", loc="left", fontsize=15, fontweight="bold")
    ax.text(0.0, -0.18, "30 training windows per block · 114 unchanged test samples",
            transform=ax.transAxes, color="#4b5563", fontsize=9)
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    train, validation, test, dates = load_data()
    actual = test[LOOKBACK:, 0]
    legacy_path = ROOT / "outputs/seed-sensitivity-42-70/seed_results.csv"
    legacy = pd.read_csv(legacy_path).set_index("seed").loc[list(SEEDS)]
    rows = [
        {"method": "original_epoch_50", "seed_or_group": str(seed),
         "selected_epoch": EPOCHS, "test_r2": legacy.loc[seed, "test_r2_114"]}
        for seed in SEEDS
    ]
    frame = pd.DataFrame({"actual_pm25_scaled": actual}, index=dates)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train_bootstrap, seed, train, validation, test) for seed in SEEDS]
        outcomes = {}
        for job in as_completed(jobs):
            seed, epoch, starts, unique, final, best = job.result()
            outcomes[seed] = (epoch, starts, unique, final, best)
            print(f"Seed {seed}, {len(outcomes)}/{len(SEEDS)} complete: "
                  f"{r2_score(actual, final):.6f}, {r2_score(actual, best):.6f}; "
                  f"{unique} unique training windows", flush=True)

    for method, prediction_index in (("bootstrap_epoch_50", 3), ("bootstrap_best_validation", 4)):
        for seed in SEEDS:
            prediction = outcomes[seed][prediction_index]
            rows.append({"method": method, "seed_or_group": str(seed),
                         "selected_epoch": EPOCHS if prediction_index == 3 else outcomes[seed][0],
                         "test_r2": r2_score(actual, prediction)})
            frame[f"{method}_{seed}"] = prediction
    for start in range(0, 25, GROUP_SIZE):
        seeds = SEEDS[start:start + GROUP_SIZE]
        label = f"{seeds[0]}–{seeds[-1]}"
        prediction = np.mean([outcomes[seed][4] for seed in seeds], axis=0)
        rows.append({"method": "bootstrap_bagging_5", "seed_or_group": label,
                     "selected_epoch": None, "test_r2": r2_score(actual, prediction)})
        frame[f"bootstrap_bagging_5_{label}"] = prediction

    blocks = pd.DataFrame(
        {"seed": seed, "block_order": order, "start_window": start,
         "unique_windows_in_resample": outcomes[seed][2]}
        for seed in SEEDS
        for order, start in enumerate(outcomes[seed][1], start=1)
    )
    scores = pd.DataFrame(rows)
    summary = scores.groupby("method", sort=False).test_r2.agg(["count", "mean", "std", "min", "max"])
    scores.to_csv(args.output / "bootstrap_scores.csv", index=False)
    summary.to_csv(args.output / "bootstrap_summary.csv")
    blocks.to_csv(args.output / "bootstrap_block_starts.csv", index=False)
    frame.to_csv(args.output / "bootstrap_test_predictions.csv")
    plot_results(scores, args.output / "bootstrap_stability.png")
    print(summary.to_string(float_format=lambda value: f"{value:.6f}"), flush=True)


if __name__ == "__main__":
    main()
