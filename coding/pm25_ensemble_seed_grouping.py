"""Compare consecutive-seed ensembles with 1,000 random seed groups (Table 4, Figure 3).

Needs outputs/seed-stability/ (from pm25_seed_stability.py) and outputs/seed35/.
"""
from itertools import combinations, islice
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent / "outputs"
SOURCE = ROOT / "seed-stability"
POOL = tuple(range(42, 67))
EXAMPLE = (42, 56, 60, 35, 48)
GROUP_DRAW_SEED = 2026
SAMPLE_COUNT = 1000

predictions = pd.read_csv(SOURCE / "test_predictions_by_seed.csv", index_col="datetime")
actual = predictions["actual_pm25_scaled"].to_numpy()
columns = [f"original_best_validation_{seed}" for seed in POOL]
pool_predictions = predictions[columns].to_numpy().T
denominator = np.sum((actual - actual.mean()) ** 2)

def r2(prediction):
    return 1 - np.sum((prediction - actual) ** 2, axis=-1) / denominator

def score(group_positions):
    return r2(pool_predictions[np.asarray(group_positions)].mean(axis=-2))

fixed = np.arange(len(POOL)).reshape(-1, 5)
fixed_scores = score(fixed)
legacy = pd.read_csv(SOURCE / "seed_stability_scores.csv")
legacy = legacy.loc[legacy.method.eq("ensemble_5"), "test_r2"].to_numpy()
np.testing.assert_allclose(fixed_scores, legacy, atol=2e-7)

# Require at least one gap in every sampled seed group.
# The exhaustive distribution below covers all possible 5-member groups.
all_groups = list(combinations(range(len(POOL)), 5))
assert len(all_groups) == comb(25, 5) == 53130
all_group_iter = iter(all_groups)
all_scores = []
while batch := list(islice(all_group_iter, 512)):
    all_scores.append(score(batch))
all_scores = np.concatenate(all_scores)
eligible_groups = [group for group in all_groups if group[-1] - group[0] > 4]
rng = np.random.default_rng(GROUP_DRAW_SEED)
sample_ids = rng.choice(len(eligible_groups), size=SAMPLE_COUNT, replace=False)
randomized = np.asarray([eligible_groups[index] for index in sample_ids])
sample_scores = score(randomized)

seed35 = np.load(ROOT / "seed35" / "seed35_predictions.npz")
assert len(actual) == len(seed35["pred"]) == 114
np.testing.assert_array_equal(predictions.index.to_numpy(dtype=str), seed35["dates"])
np.testing.assert_allclose(actual, seed35["actual"], atol=1e-12)
example_frame = pd.DataFrame({"actual_pm25_scaled": actual}, index=predictions.index)
for seed in EXAMPLE:
    example_frame[f"seed_{seed}"] = (
        seed35["pred"] if seed == 35 else predictions[f"original_best_validation_{seed}"]
    )
example_frame["ensemble_pm25_scaled"] = example_frame.drop(columns="actual_pm25_scaled").mean(axis=1)
example_score = float(r2(example_frame["ensemble_pm25_scaled"].to_numpy()))

rows = []
for method, groups, values in (
    ("fixed_consecutive", fixed, fixed_scores),
    ("random_nonconsecutive", randomized, sample_scores),
):
    for index, (group, value) in enumerate(zip(groups, values), start=1):
        rows.append({"group_type": method, "group_id": index,
                     **{f"seed_{j}": POOL[member] for j, member in enumerate(group, 1)}, "test_r2": value})
rows.append({"group_type": "user_example", "group_id": 1,
             **{f"seed_{j}": seed for j, seed in enumerate(EXAMPLE, 1)}, "test_r2": example_score})
table = pd.DataFrame(rows)
for title, expected in (("fixed_consecutive", 5), ("random_nonconsecutive", 1000), ("user_example", 1)):
    assert len(table.loc[table.group_type.eq(title)]) == expected
assert len({tuple(group) for group in randomized}) == SAMPLE_COUNT

def summarize(name, values, group_draw_seed=None):
    return {
        "study": name, "groups": len(values), "test_samples": len(actual), "members_per_group": 5,
        "group_draw_seed": group_draw_seed, "r2_mean": np.mean(values),
        "r2_sample_sd": np.std(values, ddof=1) if len(values) > 1 else np.nan,
        "r2_min": np.min(values), "r2_p05": np.quantile(values, 0.05),
        "r2_p95": np.quantile(values, 0.95), "r2_max": np.max(values),
    }

summary = pd.DataFrame([
    summarize("fixed_consecutive", fixed_scores),
    summarize("random_nonconsecutive", sample_scores, GROUP_DRAW_SEED),
    summarize("all_combinations_same_pool", all_scores),
    summarize("user_example_outside_pool", np.array([example_score])),
])

output = ROOT / "ensemble-seed-grouping"
output.mkdir(exist_ok=True)
table.to_csv(output / "ensemble_group_scores.csv", index=False)
summary.to_csv(output / "ensemble_group_summary.csv", index=False)
example_frame.to_csv(output / "example_group_predictions.csv")

fig, ax = plt.subplots(figsize=(9.3, 4.8), layout="constrained")
counts, _, _ = ax.hist(sample_scores, bins=24, color="#21718a", alpha=0.78,
                       label="1,000 randomly selected groups")
ax.scatter(fixed_scores, np.full(5, counts.max() * 0.045), color="#122f43", marker="D", s=38,
           zorder=3, label="5 consecutive-seed groups")
ax.axvline(example_score, linestyle="--", linewidth=1.6, color="#9c5038",
           label=f"Example group: R² {example_score:.4f}")
ax.set(title="PM2.5 LSTM ensembles by seed-group selection", xlabel="Test R²", ylabel="Number of random groups")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9)
path = output / "ensemble_seed_grouping.png"
fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
with Image.open(path) as image:
    image.verify()
reopened = pd.read_csv(output / "ensemble_group_scores.csv")
np.testing.assert_allclose(reopened.test_r2, table.test_r2)
print("Consecutive groups:", np.round(fixed_scores, 6))
print(f"Seed 35 best epoch: {int(seed35['epoch'])}, individual test R²: {float(r2(seed35['pred'])):.6f}")
print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
print(output.resolve())
