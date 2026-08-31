````markdown
# Forecasting Social Media Discussion Intensity Using Sentiment and Interaction Signals

COMP8851 Major Project investigating whether historical sentiment and social-interaction information improve forecasts of future social-media Discussion Intensity beyond using historical Discussion Intensity alone.

## Project Overview

Social-media discussion around real-world events can rise and fall rapidly as public attention changes and users react to, share, and interact with event-related content. Historical discussion volume provides an important forecasting signal, but sentiment and interaction behaviour may contain additional temporal information.

This project uses the **SURGE** benchmark, which organises event-driven social-media discussions into calendar-aligned time series and provides Discussion Intensity, Sentiment Polarity, and reply/repost interaction information at 1-day, 12-hour, and 6-hour resolutions.

The initial study focuses on the **1-day resolution** and uses future **Discussion Intensity**—the number of posts observed within a time interval—as the prediction target.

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
| C | Discussion Intensity + interaction-derived features | Estimate the incremental value of interaction information |
| D | Discussion Intensity + Sentiment Polarity + interaction-derived features | Test whether combining both supporting signals provides additional value |

The same forecasting model, look-back window, forecast horizon, data split, and evaluation procedure will be maintained across Configurations A–D.

## Dataset and Forecasting Setup

- **Dataset:** SURGE
- **Primary resolution:** 1 day
- **Prediction target:** Future Discussion Intensity
- **Historical look-back:** 14 daily bins
- **Forecast horizon:** 7 days
- **Temporal split:** 70% training, 10% validation, and 20% testing
- **Evaluation metrics:** Mean Absolute Error (MAE) and Mean Squared Error (MSE)

Data is processed chronologically to preserve temporal order and reduce the risk of information leakage. Finer 12-hour and 6-hour resolutions may be considered later as optional extensions.

## Current Preprocessing Pipeline

The current implementation:

1. Reads daily Discussion Intensity from `comment_count.csv`.
2. Reads daily Sentiment Polarity from `sentiment_polarity.csv`.
3. Counts reply/repost edges by day from `edges.jsonl`.
4. Constructs an interaction ratio using daily edge count divided by Discussion Intensity.
5. Aligns Discussion Intensity, sentiment, and interaction information by event and day.
6. Normalises the modelling features using training-period statistics only.
7. Handles missing normalised values within the chronological data splits.
8. Generates 14-day historical inputs and 7-day forecasting targets.
9. Produces train, validation, and test arrays for Configurations A–D.

The interaction ratio is the initial engineered interaction feature. Additional interaction features may be retained later if they are available across events, clearly interpretable, consistently constructed, and do not use future information.

## Repository Structure

```text
COMP8851-Major-Project/
|-- README.md
|-- PROJECT_LOG.md
|-- requirements.txt
|-- .gitignore
`-- project_pipeline/
    |-- build_1d_dataset.py
    |-- build_windows.py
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

## Raw Data Requirements

The raw SURGE data is not redistributed in this repository. To reproduce the complete preprocessing stage, place the required files under `data/events/`:

```text
data/events/
|-- event_metadata.json
|-- <event_name>_1D/
|   |-- comment_count.csv
|   `-- sentiment_polarity.csv
`-- <event_name>/
    `-- edges.jsonl
```

The `data/events/` directory is excluded from Git through `.gitignore`.

## Running the Pipeline

Run all commands from the repository root.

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

If the raw SURGE files are unavailable, the supplied processed CSV can be used to run the second stage directly.

## Using the Forecasting Arrays

Each `.npy` file contains a complete 21-day window: 14 historical days followed by the 7-day forecast period.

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

## Initial Generated Output

The current preprocessing output contains:

- 62 included events
- 4,081 daily observations
- 1,634 training windows per configuration
- 184 validation windows per configuration
- 510 testing windows per configuration

All four configurations contain the same samples and differ only in their available input features.

## Baseline and Model Plan

Initial reference forecasts will include:

- Last Value
- Moving Average

After establishing baseline performance, a simple trainable forecasting model will be selected using validation performance, suitability for multivariate inputs, computational feasibility, and consistency with the controlled comparison. The selected model will be applied consistently across Configurations A–D.

## Evaluation Plan

The primary analysis will compare MAE and MSE across Configurations A–D:

- **B versus A:** Does sentiment reduce forecasting error?
- **C versus A:** Does interaction information reduce forecasting error?
- **B versus C:** Which supporting signal produces the larger improvement?
- **D versus A, B, and C:** Does combining sentiment and interaction information provide additional benefit?

## Team

- Sri Manju Baargavi Rangaraj Ganesh
- Akshay Kumar Ramesh Kumar 
- Naaz Rashid Shaikh
- Shubhi Shrivastava

Task allocation, meeting outcomes, deadlines, and completed-work evidence are maintained in [`PROJECT_LOG.md`](PROJECT_LOG.md).

## Reference

Chen Su, Pengsen Cheng, Yuanhe Tian, and Yan Song. *SURGE: An Event-Centric Social Media Sentiment Time Series Benchmark with Interaction Structure*. arXiv:2605.21198, 2026.

## Data and Licence Notice

This repository is currently maintained as a private university project. The original SURGE dataset is not redistributed here. Any future public release of the code or processed data should be reviewed against the original dataset licence and applicable university requirements.
````
