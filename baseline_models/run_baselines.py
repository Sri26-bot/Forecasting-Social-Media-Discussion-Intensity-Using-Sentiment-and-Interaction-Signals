from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    REPO_ROOT
    / "project_pipeline"
    / "output"
    / "windows"
    / "A_DI"
)

OUTPUT_DIR = REPO_ROOT / "baseline_models" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 14
HORIZON = 7


def load_split(split_name):
    """Load one locked A_DI window split."""

    windows = np.load(DATA_DIR / f"{split_name}_windows.npy")

    # Historical DI from the first 14 days.
    X = windows[:, :LOOKBACK, 0]

    # Future DI targets from the following seven days.
    y = windows[:, LOOKBACK:, 0]

    assert X.shape[1] == LOOKBACK
    assert y.shape[1] == HORIZON
    assert not np.isnan(X).any()
    assert not np.isnan(y).any()

    return X, y


def last_value_baseline(X):
    """Repeat the most recent historical DI value for seven days."""

    last_value = X[:, -1:]

    return np.repeat(
        last_value,
        repeats=HORIZON,
        axis=1,
    )


def moving_average_baseline(X):
    """Repeat the mean of the trailing 7 historical DI values for seven days."""

    historical_mean = X[:, -7:].mean(axis=1, keepdims=True)

    return np.repeat(
        historical_mean,
        repeats=HORIZON,
        axis=1,
    )


def evaluate(split_name, model_name, y_true, y_pred):
    """Calculate overall and forecast-day MAE and MSE."""

    rows = []

    rows.append(
        {
            "split": split_name,
            "model": model_name,
            "horizon": "overall",
            "mae": mean_absolute_error(
                y_true.ravel(),
                y_pred.ravel(),
            ),
            "mse": mean_squared_error(
                y_true.ravel(),
                y_pred.ravel(),
            ),
        }
    )

    for day_index in range(HORIZON):
        rows.append(
            {
                "split": split_name,
                "model": model_name,
                "horizon": f"day_{day_index + 1}",
                "mae": mean_absolute_error(
                    y_true[:, day_index],
                    y_pred[:, day_index],
                ),
                "mse": mean_squared_error(
                    y_true[:, day_index],
                    y_pred[:, day_index],
                ),
            }
        )

    return rows


def main():
    all_metrics = []
    saved_predictions = {}

    for split_name in ["val", "test"]:
        X, y_true = load_split(split_name)

        predictions = {
            "last_value": last_value_baseline(X),
            "moving_average": moving_average_baseline(X),
        }

        saved_predictions[f"{split_name}_targets"] = y_true

        for model_name, y_pred in predictions.items():
            assert y_pred.shape == y_true.shape

            all_metrics.extend(
                evaluate(
                    split_name,
                    model_name,
                    y_true,
                    y_pred,
                )
            )

            saved_predictions[
                f"{split_name}_{model_name}"
            ] = y_pred

    metrics = pd.DataFrame(all_metrics)

    metrics_file = OUTPUT_DIR / "baseline_metrics.csv"
    predictions_file = OUTPUT_DIR / "baseline_predictions.npz"

    metrics.to_csv(metrics_file, index=False)

    np.savez_compressed(
        predictions_file,
        **saved_predictions,
    )

    overall = metrics[
        metrics["horizon"] == "overall"
    ].copy()

    print("\nOverall baseline results")
    print(overall.to_string(index=False))

    print("\nSaved:")
    print(metrics_file)
    print(predictions_file)


if __name__ == "__main__":
    main()