"""Measure test-window permutation importance for the two reported LSTM ensembles."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from pm25_seed_stability import (
    BATCH_SIZE, EPOCHS, LOOKBACK, ROOT, best_validation_weights, build_original_model, load_data,
)

GROUPS = {
    "consecutive": (42, 43, 44, 45, 46),
    "mixed": (42, 56, 60, 35, 48),
}
REPEATS = 30
PERMUTATION_SEED = 2026


def train_and_perturb(seed, train, validation, test, orders):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.preprocessing.sequence import TimeseriesGenerator

    if not getattr(train_and_perturb, "configured", False):
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.experimental.enable_op_determinism()
        train_and_perturb.configured = True
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)

    def sequences(data):
        return TimeseriesGenerator(data, data[:, 0], length=LOOKBACK, batch_size=BATCH_SIZE)

    model = build_original_model(keras, train.shape[1])
    best = best_validation_weights(keras)
    history = model.fit(sequences(train), validation_data=sequences(validation), epochs=EPOCHS,
                        callbacks=[best], shuffle=True, verbose=0).history
    if len(history["loss"]) != EPOCHS or not np.isfinite(history["val_loss"]).all():
        raise RuntimeError(f"Seed {seed} failed to complete {EPOCHS} epochs.")
    model.set_weights(best.weights)

    sequence = sequences(test)
    inputs = np.concatenate([sequence[i][0] for i in range(len(sequence))]).astype(np.float32)
    base = model.predict(sequence, verbose=0).ravel()
    # Permute one feature's complete 30-step history across test windows.
    # Preserve the order within the donor history and keep other features fixed.
    perturbed = []
    n, steps, features = inputs.shape
    for feature in range(features):
        copies = np.broadcast_to(inputs, (len(orders), n, steps, features)).copy()
        copies[:, :, :, feature] = inputs[orders, :, feature]
        prediction = model.predict(copies.reshape(-1, steps, features), batch_size=256, verbose=0)
        perturbed.append(prediction.reshape(len(orders), n))
    prediction = np.stack(perturbed)
    if not np.isfinite(prediction).all():
        raise RuntimeError(f"Seed {seed} returned nonfinite predictions.")
    return seed, best.epoch, base, prediction


def plot_importance(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "PM2.5": "Historical PM2.5", "temp": "Temperature", "dew": "Dew point",
        "humidity": "Humidity", "precip": "Precipitation", "windspeed": "Wind speed",
        "AOD": "Aerosol optical depth",
    }
    ranking = summary[summary.group.eq("consecutive")].sort_values("mean_delta_rmse").feature
    fig, ax = plt.subplots(figsize=(8.8, 4.5), layout="constrained")
    y = np.arange(len(ranking))
    for offset, (group, label, color) in zip(
        (-0.16, 0.16),
        (("consecutive", "Consecutive seeds", "#226D88"), ("mixed", "Mixed seeds", "#A65649")),
    ):
        table = summary[summary.group.eq(group)].set_index("feature").loc[ranking]
        ax.barh(y + offset, table.mean_delta_rmse, height=0.27, color=color, label=label)
        ax.errorbar(table.mean_delta_rmse, y + offset, xerr=table.sd_delta_rmse,
                    color="#22394A", fmt="none", linewidth=0.9, capsize=2)
    ax.set(yticks=y, yticklabels=[labels[feature] for feature in ranking],
           xlabel="Increase in test RMSE after permutation (original PM2.5 scale)")
    ax.axvline(0, color="#526677", linewidth=0.9)
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Permutation importance by feature history", loc="left", fontsize=15, fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(path, dpi=195, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train, validation, test, dates = load_data()
    actual = test[LOOKBACK:, 0]
    rng = np.random.default_rng(PERMUTATION_SEED)
    orders = np.stack([rng.permutation(len(actual)) for _ in range(REPEATS)])
    seeds = sorted({seed for group in GROUPS.values() for seed in group})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train_and_perturb, seed, train, validation, test, orders) for seed in seeds]
        fits = {}
        for job in as_completed(jobs):
            seed, epoch, base, permutations = job.result()
            fits[seed] = (epoch, base, permutations)
            print(f"Seed {seed}: epoch {epoch}, R² {r2_score(actual, base):.6f}", flush=True)

    raw = pd.read_csv(ROOT / "dataset_pm25.csv", parse_dates=["datetime"]).set_index("datetime")
    cleaned = raw.interpolate(method="linear", limit=7).dropna()
    low, high = cleaned["PM2.5"].agg(["min", "max"])
    scale = high - low
    legacy = pd.read_csv(ROOT / "outputs/seed-stability/test_predictions_by_seed.csv", index_col="datetime")
    example = pd.read_csv(ROOT / "outputs/ensemble-seed-grouping/example_group_predictions.csv", index_col="datetime")
    date_strings = dates.strftime("%Y-%m-%d")
    np.testing.assert_array_equal(date_strings, legacy.index)
    np.testing.assert_array_equal(date_strings, example.index)
    np.testing.assert_allclose(actual, legacy.actual_pm25_scaled)
    for seed in seeds:
        prior = example["seed_35"] if seed == 35 else legacy[f"original_best_validation_{seed}"]
        np.testing.assert_allclose(fits[seed][1], prior, atol=2e-6)
    measured = raw.loc[dates, "PM2.5"].notna().to_numpy()
    assert measured.sum() == 86

    rows = []
    checkpoints = []
    for name, members in GROUPS.items():
        base = np.mean([fits[seed][1] for seed in members], axis=0, dtype=np.float64)
        permuted = np.mean([fits[seed][2] for seed in members], axis=0, dtype=np.float64)
        for seed in members:
            checkpoints.append({"group": name, "seed": seed, "checkpoint_epoch": fits[seed][0]})
        for scope, mask in (("original_114", np.ones(len(actual), dtype=bool)), ("observed_86", measured)):
            rmse = np.sqrt(np.mean((base[mask] - actual[mask]) ** 2)) * scale
            deltas = np.sqrt(np.mean((permuted[..., mask] - actual[mask]) ** 2, axis=-1)) * scale - rmse
            for index, feature in enumerate(raw.columns):
                rows.extend({"scope": scope, "group": name, "feature": feature, "repeat": rep,
                             "delta_rmse": delta, "baseline_rmse": rmse}
                            for rep, delta in enumerate(deltas[index], start=1))
            print(f"{name} {scope}: unpermuted RMSE {rmse:.6f}", flush=True)

    table = pd.DataFrame(rows)
    summary = table.groupby(["scope", "group", "feature"], as_index=False).agg(
        mean_delta_rmse=("delta_rmse", "mean"),
        sd_delta_rmse=("delta_rmse", "std"),
        repeats=("delta_rmse", "size"),
    )
    table.to_csv(args.output / "feature_importance_repeats.csv", index=False)
    summary.to_csv(args.output / "feature_importance_summary.csv", index=False)
    pd.DataFrame(checkpoints).to_csv(args.output / "ensemble_checkpoint_epochs.csv", index=False)
    plot_importance(summary[summary.scope.eq("original_114")], args.output / "feature_importance.png")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
