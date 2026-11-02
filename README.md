# Forecasting Social Media Discussion Intensity Using Sentiment and Interaction Signals

COMP8851 Major Project investigating whether historical sentiment and social-interaction information improve forecasts of future social-media Discussion Intensity beyond using historical Discussion Intensity alone.

## Project Overview

Social-media discussion around real-world events can rise and fall rapidly as public attention changes and users react to, share, and interact with event-related content. Historical discussion volume provides an important forecasting signal, but sentiment and interaction behaviour may contain additional temporal information.

This project uses the current expanded **SURGE** release, which organises event-driven social-media discussions into calendar-aligned time series and provides Discussion Intensity, Sentiment Polarity, and interaction structure at 1-day, 12-hour, and 6-hour resolutions.

The core study uses the **1-day (1D) granularity** and includes the 62 events that have the required daily Discussion Intensity, daily sentiment, and interaction-edge artifacts. **Discussion Intensity (DI) is the number of posts in a daily time bin.** The prediction target is DI over the next seven daily bins.

## Research Gap

SURGE evaluates numerical forecasting, text-augmented forecasting, high-interaction settings, and cross-category generalisation. However, its experiments do not centre on a controlled comparison that isolates the incremental forecasting value of historical Sentiment Polarity and engineered numerical interaction features over a Discussion-Intensity-only baseline.

This project addresses that gap by holding the forecasting model and experimental conditions constant while varying the input signals.

## Research Questions

1. **RQ1:** To what extent do historical sentiment and interaction signals improve the forecasting of future Discussion Intensity beyond historical Discussion Intensity alone?
2. **RQ2:** Which supporting signal, sentiment or interaction information, provides a greater improvement in Discussion Intensity forecasting performance?

## Experimental Design

The project uses a controlled ablation-style comparison with four input configurations:

| Configuration | Historical input features | Purpose |
|---|---|---|
| A | Discussion Intensity | Primary reference configuration |
| B | Discussion Intensity + Sentiment Polarity | Estimate the incremental value of sentiment |
| C | Discussion Intensity + interaction-edge-to-post ratio | Estimate the incremental value of interaction information |
| D | Discussion Intensity + Sentiment Polarity + interaction-edge-to-post ratio | Test whether combining both supporting signals provides additional value |

The same fixed PatchTSMixer backbone, 14-day lookback, 7-day forecast horizon, chronological split, seeds, and evaluation procedure are maintained across Configurations A–D.

## Dataset and Forecasting Setup

- **Dataset:** Current expanded SURGE release
- **Included events:** 62 matched events
- **Core granularity:** 1 day
- **Prediction target:** DI, defined as the number of posts in each future daily time bin
- **Historical look-back:** 14 daily bins
- **Forecast horizon:** 7 days
- **Temporal split:** 70% training, 10% validation, and 20% testing
- **Evaluation metrics:** Mean Absolute Error (MAE) and Mean Squared Error (MSE)

Data is processed chronologically. The core experiment is locked to the 1D granularity; 12-hour and 6-hour variants are not part of the current experiment.

## Current Preprocessing Pipeline

The current implementation:

1. Reads daily Discussion Intensity from `comment_count.csv`.
2. Reads daily Sentiment Polarity from `sentiment_polarity.csv`.
3. Counts all interaction edge types by source day from `edges.jsonl`.
4. Constructs the interaction-edge-to-post ratio as daily interaction-edge count divided by DI when DI is positive.
5. Aligns Discussion Intensity, sentiment, and interaction information by event and day.
6. Normalises the modelling features using training-period statistics only.
7. Handles missing normalised values within the chronological data splits.
8. Generates 14-day historical inputs and 7-day forecasting targets.
9. Produces train, validation, and test arrays for Configurations A–D.

The interaction-edge-to-post ratio is the single interaction feature used in Configurations C and D. No additional interaction feature is part of the current controlled comparison.

## Repository Structure

```text
COMP8851-Major-Project/
|-- README.md
|-- PROJECT_LOG.md
|-- requirements.txt
|-- requirements_reproducible.txt
|-- .gitignore
|-- baseline_models/
|   |-- run_baselines.py
|   `-- outputs/
|-- forecasting_model/
|   |-- config.py
|   |-- data.py
|   |-- model.py
|   |-- train.py
|   |-- evaluate_causal_sensitivity.py
|   `-- evaluate_results.py
|-- results/
|   |-- patchtsmixer_seed_metrics.csv
|   |-- patchtsmixer_summary_metrics.csv
|   `-- final_evaluation/
`-- project_pipeline/
    |-- build_1d_dataset.py
    |-- build_windows.py
    |-- build_1d_dataset_causal.py
    |-- build_windows_causal.py
    `-- output/
        |-- surge_1d_processed.csv
        |-- event_summary.csv
        `-- windows/
            |-- A_DI/
            |-- B_DI_SENTIMENT/
            |-- C_DI_INTERACTION/
            |-- D_DI_SENTIMENT_INTERACTION/
            `-- window_summary.csv
```

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/Sri26-bot/COMP8851-Major-Project.git
cd COMP8851-Major-Project
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements_reproducible.txt` records the exact package versions used for the completed experiments. For closer environment matching, use `pip install -r requirements_reproducible.txt` in a fresh virtual environment. Exact-version dependencies improve repeatability but do not by themselves guarantee identical results across hardware or operating systems.

## Raw Data Requirements

The raw SURGE data is not redistributed in this repository. The primary preprocessing script expects the required files under `data/events/`:

```text
data/events/
|-- event_metadata.json
|-- <event_name>_1D/
|   |-- comment_count.csv
|   `-- sentiment_polarity.csv
`-- <event_name>/
    `-- edges.jsonl
```

The `data/events/` directory is excluded from Git through `.gitignore`. The causal preprocessing script additionally accepts `--data-dir` or the `SURGE_DATA_DIR` environment variable and can discover a sibling `SURGE-official` checkout.

## Running the Pipeline

Commands below may be run from the repository root. The causal scripts resolve their default paths relative to the repository and also expose configurable path arguments.

### 1. Build the processed 1-day dataset

```bash
python project_pipeline/build_1d_dataset.py
```

This creates:

```text
project_pipeline/output/surge_1d_processed.csv
project_pipeline/output/event_summary.csv
```

### 2. Build Forecasting Windows

```bash
python project_pipeline/build_windows.py
```

This creates train, validation, and test arrays for Configurations A–D under:

```text
project_pipeline/output/windows/
```

It creates both complete 21-step windows and explicit `X_<split>.npy`/`y_<split>.npy` arrays. If the raw SURGE files are unavailable, the supplied processed CSV can be used to run this second stage directly.

### 3. Run the canonical baselines

```bash
python baseline_models/run_baselines.py
```

The canonical baselines are **Last Value** and **trailing-7 Moving Average**. Their canonical implementation is `baseline_models/run_baselines.py`, with metrics and predictions written to `baseline_models/outputs/`. `forecasting_model/baselines.py` and `results/baseline_metrics.csv` retain supplementary train/RMSE/Gemini-excluded analysis and are not the baseline source of truth.

### 4. Train the fixed PatchTSMixer backbone

```bash
python -m forecasting_model.train --configuration all --run-name main_experiment
```

PatchTSMixer is the fixed main forecasting backbone for every A/B/C/D configuration. Model selection and hyperparameters must not be changed using test-set performance.

### 5. Run the supplementary causal sensitivity

```bash
python project_pipeline/build_1d_dataset_causal.py
python project_pipeline/build_windows_causal.py
python forecasting_model/evaluate_causal_sensitivity.py
```

This sensitivity uses forward-only causal imputation for historical inputs, retains the locked original DI targets, and evaluates the existing trained PatchTSMixer checkpoints. It is a supplementary robustness analysis, **not model retraining** and not a replacement for the primary SURGE-compatible results.

### 6. Build final evaluation tables

```bash
python forecasting_model/evaluate_results.py
```

Final pooled, horizon, event-level, category-level, bootstrap, Gemini-excluded, baseline, and causal-sensitivity tables are written under `results/final_evaluation/`. The evaluation reads the saved predictions from `forecasting_model/outputs/main_experiment/` and the causal-sensitivity outputs from `forecasting_model/outputs/causal_sensitivity/`; generate those first using the preceding commands.

## Using the Forecasting Arrays

Each legacy window `.npy` file contains a complete 21-day window: 14 historical days followed by the 7-day forecast period. The explicit `X_*.npy` and `y_*.npy` artifacts should be preferred for modelling because they mechanically separate historical inputs from DI-only targets.

```python
import numpy as np

windows = np.load(
    "project_pipeline/output/windows/A_DI/train_windows.npy"
)

X = windows[:, :14, :]
y = windows[:, 14:, 0]

print("Input shape:", X.shape)
print("Target shape:", y.shape)
```

The first channel is always normalised Discussion Intensity. The forecasting target is therefore selected from channel `0`. Future sentiment or interaction values must not be included in the model input.

## Generated Dataset Summary

The current preprocessing output contains:

- 62 included events
- 4,081 daily observations
- 1,634 training windows per configuration
- 184 validation windows per configuration
- 510 testing windows per configuration

All four configurations contain the same samples and differ only in their available input features.

## Baseline, Model, and Evaluation Status

- Canonical baselines: Last Value and trailing-7 Moving Average.
- Canonical baseline script: `baseline_models/run_baselines.py`.
- Fixed main forecasting backbone: PatchTSMixer.
- Main experiment: five seeds for each A/B/C/D configuration.
- Primary metrics: MAE and MSE on the locked chronological splits.
- Final evaluation outputs: `results/final_evaluation/`.
- Supplementary analyses: event/category aggregation, paired event bootstrap intervals, Gemini-excluded sensitivity, and causal-input sensitivity without retraining.

The primary A/B/C/D interpretation is:

- **B versus A:** Does sentiment reduce forecasting error?
- **C versus A:** Does interaction information reduce forecasting error?
- **B versus C:** Which supporting signal produces the larger improvement?
- **D versus A, B, and C:** Does combining sentiment and interaction information provide additional benefit?

## Key Findings (Completed SURGE Evaluation)

All MAE and MSE results below are computed on **event-specific training-normalised DI**, not raw post counts. PatchTSMixer values are mean test metrics across five seeds (42–46).

| Method / configuration | Test MAE | Test MSE |
|---|---:|---:|
| Last Value baseline | **0.930488** | 195.501541 |
| Trailing-7 Moving Average baseline | 0.945438 | 194.465683 |
| PatchTSMixer A: DI only | 0.983574 | 193.895447 |
| PatchTSMixer B: DI + sentiment | 0.982858 | 193.888162 |
| PatchTSMixer C: DI + interaction ratio | 0.986455 | 193.875235 |
| PatchTSMixer D: all three features | 0.988332 | **193.829028** |

- **Pooled test results:** Last Value has the lowest MAE overall, while PatchTSMixer D has the lowest MSE. PatchTSMixer B has the lowest MAE among the PatchTSMixer variants. Differences between A/B/C/D are small and metric-dependent, so pooled results do not demonstrate a consistent benefit from extra historical signals.
- **Equally weighted event-level analysis:** Paired event bootstrap comparisons indicate lower average event-level MAE for B versus A (A–B = 0.007998; 95% interval [0.003750, 0.013153]) and C versus A (A–C = 0.007255; 95% interval [0.002641, 0.012481]). The B–C interval includes zero, so neither supporting signal is clearly superior. These event-weighted results answer a different aggregation question from pooled test MAE.
- **Extreme-event sensitivity:** The `gemini_2_5_release_2025` event strongly influences pooled MSE. It remains in the official evaluation; Gemini-excluded results are diagnostic only.
- **Imputation sensitivity:** Evaluating existing checkpoints with forward-only historical inputs produced small MAE changes, but this is not a full causal retraining experiment and does not rule out all temporal leakage.

Detailed summaries are in [`results/final_evaluation/`](results/final_evaluation/).

## Reproducibility and Generated Artifacts

The repository includes evaluation summary CSVs, but **raw SURGE files and trained-model outputs are not included** in this archive. In particular, `.gitignore` excludes `data/events/` and `forecasting_model/outputs/`, including predictions and checkpoints under `forecasting_model/outputs/main_experiment/`.

To regenerate evaluation outputs, obtain the compatible SURGE raw data, run the preprocessing and window-generation commands above, run the baselines, train PatchTSMixer using the documented `main_experiment` command, and then run causal sensitivity and final evaluation. The final evaluation script requires the saved prediction artifacts; the causal sensitivity script additionally uses trained checkpoints. Therefore, **running only `evaluate_results.py` from a fresh clone is not sufficient**.

The committed summary tables allow inspection of the reported results without retraining. An independent clean-environment rerun of the full workflow has not been verified here.

## Team

- Sri Manju Baargavi Rangaraj Ganesh
- Akshay Kumar Ramesh Kumar 
- Naaz Rashid Shaikh
- Shubhi Shrivastava

Task allocation, meeting outcomes, deadlines, and completed-work evidence are maintained in [`PROJECT_LOG.md`](PROJECT_LOG.md).

## Reference

Chen Su, Pengsen Cheng, Yuanhe Tian, and Yan Song. *SURGE: An Event-Centric Social Media Sentiment Time Series Benchmark with Interaction Structure*. arXiv:2605.21198, 2026.
