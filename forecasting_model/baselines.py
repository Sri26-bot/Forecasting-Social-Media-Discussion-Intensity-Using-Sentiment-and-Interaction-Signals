from pathlib import Path
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

WINDOW_DIR = (
    PROJECT_ROOT
    / "project_pipeline"
    / "output"
    / "windows"
    / "A_DI"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "forecasting_model"
    / "outputs"
    / "baselines"
)

LOOKBACK = 14
HORIZON = 7
DI_CHANNEL = 0

GEMINI_EVENT = "gemini_2_5_release_2025"


def find_array(split):
    """Find the existing window array without changing it."""

    candidates = {
        "train": [
            "train_windows.npy",
            "train.npy",
        ],
        "validation": [
            "val_windows.npy",
            "validation_windows.npy",
            "val.npy",
            "validation.npy",
        ],
        "test": [
            "test_windows.npy",
            "test.npy",
        ],
    }

    for filename in candidates[split]:
        path = WINDOW_DIR / filename

        if path.exists():
            return path

    expected = ", ".join(candidates[split])

    raise FileNotFoundError(
        f"Could not find {split} array in {WINDOW_DIR}. "
        f"Expected one of: {expected}"
    )


def load_split(split):
    """Load inputs and DI targets from an existing window array."""

    path = find_array(split)
    windows = np.load(path)

    expected_length = LOOKBACK + HORIZON

    if windows.ndim != 3:
        raise ValueError(
            f"{path.name} must be three-dimensional. "
            f"Found shape {windows.shape}."
        )

    if windows.shape[1] != expected_length:
        raise ValueError(
            f"{path.name} must contain {expected_length} time steps. "
            f"Found shape {windows.shape}."
        )

    if windows.shape[2] < 1:
        raise ValueError(
            f"{path.name} does not contain a DI channel."
        )

    inputs = windows[
        :,
        :LOOKBACK,
        DI_CHANNEL,
    ]

    targets = windows[
        :,
        LOOKBACK:LOOKBACK + HORIZON,
        DI_CHANNEL,
    ]

    return (
        inputs.astype(np.float32),
        targets.astype(np.float32),
    )


def last_value_forecast(inputs):
    """Repeat the most recent observed DI value for seven days."""

    last_values = inputs[:, -1:]

    return np.repeat(
        last_values,
        HORIZON,
        axis=1,
    )


def moving_average_forecast(inputs):
    """Repeat the mean of the trailing 7 observed DI values for seven days."""

    means = inputs[:, -7:].mean(
        axis=1,
        keepdims=True,
    )

    return np.repeat(
        means,
        HORIZON,
        axis=1,
    )


def calculate_metrics(targets, predictions):
    errors = predictions - targets

    mae = np.mean(
        np.abs(errors),
        dtype=np.float64,
    )

    mse = np.mean(
        np.square(errors),
        dtype=np.float64,
    )

    rmse = np.sqrt(mse)

    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
    }


def load_test_event_map():
    metadata_path = (
        WINDOW_DIR
        / "metadata.json"
    )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    return metadata["test_event_map"]


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    methods = {
        "Last Value": last_value_forecast,
        "7-day Moving Average":
            moving_average_forecast,
    }

    results = []
    saved_arrays = {}

    print(
        "Evaluating forecasting baselines"
    )
    print(
        f"Window directory: {WINDOW_DIR}"
    )
    print()

    for split in (
        "train",
        "validation",
        "test",
    ):
        inputs, targets = load_split(
            split
        )

        print(
            f"{split}: "
            f"input={inputs.shape}, "
            f"target={targets.shape}"
        )

        saved_arrays[
            f"{split}_targets"
        ] = targets

        for method_name, forecast_fn in (
            methods.items()
        ):
            predictions = forecast_fn(
                inputs
            )

            metrics = calculate_metrics(
                targets,
                predictions,
            )

            results.append({
                "method": method_name,
                "split": split,
                "n_windows":
                    len(targets),
                **metrics,
            })

            key = (
                method_name
                .lower()
                .replace("-", "")
                .replace(" ", "_")
            )

            saved_arrays[
                f"{split}_{key}_predictions"
            ] = predictions.astype(
                np.float32
            )

    # Supplementary sensitivity analysis.
    # This does not remove or modify any source data.
    test_inputs, test_targets = (
        load_split("test")
    )

    event_map = load_test_event_map()

    if GEMINI_EVENT not in event_map:
        raise KeyError(
            f"{GEMINI_EVENT} is not present "
            "in the test event map."
        )

    event_range = event_map[
        GEMINI_EVENT
    ]

    event_start = int(
        event_range["start"]
    )

    event_end = int(
        event_range["end"]
    )

    keep_mask = np.ones(
        len(test_targets),
        dtype=bool,
    )

    keep_mask[
        event_start:event_end
    ] = False

    for method_name, forecast_fn in (
        methods.items()
    ):
        predictions = forecast_fn(
            test_inputs
        )

        metrics = calculate_metrics(
            test_targets[keep_mask],
            predictions[keep_mask],
        )

        results.append({
            "method": method_name,
            "split":
                "test_without_gemini",
            "n_windows":
                int(keep_mask.sum()),
            **metrics,
        })

    results_df = pd.DataFrame(
        results
    )

    results_path = (
        OUTPUT_DIR
        / "baseline_metrics.csv"
    )

    predictions_path = (
        OUTPUT_DIR
        / "baseline_predictions.npz"
    )

    information_path = (
        OUTPUT_DIR
        / "run_information.json"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    np.savez_compressed(
        predictions_path,
        **saved_arrays,
    )

    run_information = {
        "lookback": LOOKBACK,
        "horizon": HORIZON,
        "DI_channel": DI_CHANNEL,
        "source_configuration":
            "A_DI",
        "methods": list(
            methods.keys()
        ),
        "sensitivity_event":
            GEMINI_EVENT,
        "sensitivity_event_range": {
            "start": event_start,
            "end": event_end,
        },
        "preprocessing_modified":
            False,
    }

    with information_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            run_information,
            file,
            indent=2,
        )

    print()
    print(
        results_df.to_string(
            index=False
        )
    )
    print()
    print(
        f"Metrics saved to: {results_path}"
    )
    print(
        f"Predictions saved to: "
        f"{predictions_path}"
    )
    print()
    print(
        "Preprocessing was not modified."
    )


if __name__ == "__main__":
    main()
