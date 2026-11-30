# PM2.5 Forecasting with LSTM Ensembles

Code, data, and report for the APN Workshop group study. The study asks whether
averaging five LSTM models makes PM2.5 forecasts less sensitive to the random seed.

**Main result:** single models had a mean test R² of 0.6693 (SD 0.0394 across 29 seeds).
Five-model ensembles kept almost the same accuracy (mean R² 0.6673) with much less
variation (SD 0.0085). Past PM2.5 was the most important input, followed by humidity.

📄 Report: [PM25_LSTM_Ensemble_Group_Report_v2.pdf](PM25_LSTM_Ensemble_Group_Report_v2.pdf)
([Word version](PM25_LSTM_Ensemble_Group_Report_v2.docx))

## 1. Get the project

**Option A — git clone** (needs [Git](https://git-scm.com/downloads)):

```bash
git clone https://github.com/kritthanit/apn_workshop.git
cd apn_workshop
```

**Option B — download ZIP** (no Git needed): on this GitHub page, click the green
**Code** button → **Download ZIP**, then unzip it and open the `apn_workshop-main` folder.

## 2. What is in the repository

| Path | What it is |
|---|---|
| `PM25_LSTM_Ensemble_Group_Report_v2.pdf` / `.docx` | Group report |
| `coding/dataset_pm25.csv` | Workshop dataset: 1,096 daily rows (2022-01-01 to 2024-12-31), PM2.5 + 6 weather/AOD inputs |
| `coding/requirements.txt` | Exact Python package versions used |
| `coding/kritthanit_lstm_pm2,5.py` | Original workshop notebook (exported from Colab): EDA, baseline and tuned LSTM |
| `coding/pm25_seed_stability.py` | 29 seeds × 3 methods + five 5-model ensembles (Table 3, Figure 2) |
| `coding/pm25_ensemble_seed_grouping.py` | Consecutive vs. 1,000 random seed groups (Table 4, Figure 3) |
| `coding/pm25_block_bootstrap.py` | Moving-block bootstrap and bagging (bootstrap rows of Table 3) |
| `coding/pm25_ensemble_feature_importance.py` | Permutation feature importance (Table 5, Figure 5) |
| `coding/lstm_pm25_missing_comparison.py` | Interpolate-and-drop vs. missing-value flags (Section 8.1) |
| `coding/lstm_model_1.keras`, `lstm_model_2.keras` | Saved baseline and tuned models |
| `coding/outputs/` | All results used in the report (CSV tables and PNG figures) |

You do **not** need to run anything to see the results — every number in the
report is already in `coding/outputs/`.

## 3. Set up Python (once)

Use **Python 3.12**. From the project folder:

```bash
cd coding
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

`tensorflow-metal` is installed only on Apple Silicon Macs; other systems skip it automatically.

## 4. Run the experiments

Run every command from inside `coding/`. Times are from an Apple M2 Max (CPU only);
slower computers will take longer.

**Step 1 — Original notebook (optional)**

```bash
python "kritthanit_lstm_pm2,5.py"
```

Keep the quotes: the file name contains a comma. Results go to a new folder
`outputs/run-XXXX/`. Use `--epochs 5` for a quick test.

**Step 2 — Seed stability (about 6 minutes)**

```bash
python pm25_seed_stability.py --output outputs/seed-stability-rerun
```

Main result: `seed_stability_summary.csv`.

**Step 3 — Random seed groups (a few seconds, no training)**

```bash
python pm25_ensemble_seed_grouping.py
```

Reads the bundled `outputs/seed-stability/` and `outputs/seed35/`, and **overwrites**
`outputs/ensemble-seed-grouping/`. Main result: `ensemble_group_summary.csv` (matches Table 4).

**Step 4 — Block bootstrap (about 5 minutes)**

```bash
python pm25_block_bootstrap.py --output outputs/block-bootstrap-rerun
```

Main result: `strategy_comparison.csv` (all rows of Table 3).

**Step 5 — Feature importance (about 1–2 minutes)**

```bash
python pm25_ensemble_feature_importance.py --output outputs/feature-importance-rerun
```

Re-trains the nine ensemble members, checks they match the saved predictions, then
shuffles each input 30 times. Main result: `feature_importance_summary.csv`.

**Step 6 — Missing-data comparison (about 3 minutes)**

```bash
# Second protocol: retrain both methods, 75 measured test days
python lstm_pm25_missing_comparison.py

# First protocol: compare with the saved original models on the 114 test samples
python lstm_pm25_missing_comparison.py --reference-run outputs/run-ewkehwk_
```

Each run writes a new folder with `test_metrics.csv`.

## 5. Things to know

- **`--output` must be a new folder** for Steps 2 and 4; the script stops if it already exists.
- **`--workers`** (default 5) sets how many models train in parallel in Steps 2, 4 and 5.
  Use `--workers 2` on a laptop with little memory.
- **Steps 3–5 read bundled results** in `outputs/` (`seed-stability/`,
  `seed-sensitivity-42-70/`, `ensemble-seed-grouping/`, `seed35/`). Do not delete or rename them.
- **Seed 35 and the 29-seed baseline file** (`outputs/seed35/`, `outputs/seed-sensitivity-42-70/`)
  came from earlier runs and are included as data only.
- **Small differences are normal.** Training is deterministic on CPU, but a different computer,
  operating system, or package version can change R² slightly. Use the exact versions in
  `requirements.txt` for the closest match.
