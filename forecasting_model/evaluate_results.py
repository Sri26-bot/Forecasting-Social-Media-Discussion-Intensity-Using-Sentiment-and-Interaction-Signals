"""Final reproducible evaluation for the COMP8851 forecasting study."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTION_ROOT = (
    PROJECT_ROOT
    / "forecasting_model"
    / "outputs"
    / "main_experiment"
)

CAUSAL_ROOT = (
    PROJECT_ROOT
    / "forecasting_model"
    / "outputs"
    / "causal_sensitivity"
)

WINDOW_ROOT = (
    PROJECT_ROOT
    / "project_pipeline"
    / "output"
    / "windows"
)

EVENT_SUMMARY_FILE = (
    PROJECT_ROOT
    / "project_pipeline"
    / "output"
    / "event_summary.csv"
)

BASELINE_FILE = (
    PROJECT_ROOT
    / "baseline_models"
    / "outputs"
    / "baseline_metrics.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "final_evaluation"
)

CONFIGS = ["A", "B", "C", "D"]
SEEDS = [42, 43, 44, 45, 46]
GEMINI_EVENT = "gemini_2_5_release_2025"
N_BOOT = 10000
BOOTSTRAP_SEED = 2026
REQUIRED_PREDICTION_KEYS = (
    "validation_predictions",
    "validation_targets",
    "test_predictions",
    "test_targets",
)


def load_event_map():
    metadata_file = (
        WINDOW_ROOT
        / "A_DI"
        / "metadata.json"
    )

    with open(metadata_file) as f:
        metadata = json.load(f)

    return metadata["test_event_map"]


def load_predictions(configuration, seed):
    path = (
        PREDICTION_ROOT
        / configuration
        / f"seed_{seed}"
        / "predictions.npz"
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Prediction file not found: {path}"
        )

    with np.load(path, allow_pickle=False) as archive:
        missing = [
            key
            for key in REQUIRED_PREDICTION_KEYS
            if key not in archive
        ]

        if missing:
            raise KeyError(
                f"{path} is missing arrays: {missing}"
            )

        data = {
            key: archive[key].copy()
            for key in REQUIRED_PREDICTION_KEYS
        }

    for split in ("validation", "test"):
        pred = data[f"{split}_predictions"]
        true = data[f"{split}_targets"]

        if pred.ndim != 2 or true.ndim != 2:
            raise ValueError(
                f"{path}: {split} arrays must be 2D; "
                f"found predictions {pred.shape} and targets {true.shape}."
            )

        if pred.shape != true.shape:
            raise ValueError(
                f"{path}: {split} prediction/target shape mismatch: "
                f"{pred.shape} != {true.shape}."
            )

        if pred.shape[0] == 0 or pred.shape[1] == 0:
            raise ValueError(
                f"{path}: {split} arrays must not be empty."
            )

        if not np.isfinite(pred).all() or not np.isfinite(true).all():
            raise ValueError(
                f"{path}: {split} arrays contain non-finite values."
            )

    return data


def validate_event_map(event_map, n_test_windows):
    ranges = []

    for event, indexes in event_map.items():
        try:
            start = int(indexes["start"])
            end = int(indexes["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid test range for event {event!r}: {indexes!r}"
            ) from error

        if not 0 <= start < end <= n_test_windows:
            raise ValueError(
                f"Test range for event {event!r} is outside "
                f"0:{n_test_windows}: {start}:{end}."
            )

        ranges.append((start, end, event))

    ranges.sort()
    cursor = 0

    for start, end, event in ranges:
        if start != cursor:
            raise ValueError(
                "Test event ranges contain a gap or overlap before "
                f"event {event!r}: expected start {cursor}, found {start}."
            )
        cursor = end

    if cursor != n_test_windows:
        raise ValueError(
            "Test event ranges do not cover all prediction rows: "
            f"covered 0:{cursor}, expected 0:{n_test_windows}."
        )

    return {
        event: {
            "start": int(indexes["start"]),
            "end": int(indexes["end"]),
        }
        for event, indexes in event_map.items()
    }


def pooled_metrics():
    rows = []

    for cfg in CONFIGS:
        for seed in SEEDS:
            data = load_predictions(cfg, seed)

            for split in ["validation", "test"]:
                pred = data[f"{split}_predictions"]
                true = data[f"{split}_targets"]

                errors = pred - true

                rows.append({
                    "configuration": cfg,
                    "seed": seed,
                    "split": split,
                    "mae": float(np.mean(np.abs(errors))),
                    "mse": float(np.mean(errors ** 2)),
                })

    df = pd.DataFrame(rows)

    summary = (
        df.groupby(["configuration", "split"])
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
        )
        .reset_index()
    )

    return df, summary


def horizon_metrics():
    rows = []

    for cfg in CONFIGS:
        for seed in SEEDS:
            data = load_predictions(cfg, seed)

            for split in ["validation", "test"]:
                pred = data[f"{split}_predictions"]
                true = data[f"{split}_targets"]

                for day in range(pred.shape[1]):
                    errors = pred[:, day] - true[:, day]

                    rows.append({
                        "configuration": cfg,
                        "seed": seed,
                        "split": split,
                        "horizon_day": day + 1,
                        "mae": float(np.mean(np.abs(errors))),
                        "mse": float(np.mean(errors ** 2)),
                    })

    df = pd.DataFrame(rows)

    summary = (
        df.groupby(
            ["configuration", "split", "horizon_day"]
        )
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
        )
        .reset_index()
    )

    return df, summary


def event_metrics():
    event_map = load_event_map()

    event_info = pd.read_csv(EVENT_SUMMARY_FILE)

    event_to_category = dict(
        zip(
            event_info["event"],
            event_info["category"],
        )
    )

    window_errors = {}

    for cfg in CONFIGS:
        seed_errors = []

        for seed in SEEDS:
            data = load_predictions(cfg, seed)

            pred = data["test_predictions"]
            true = data["test_targets"]

            seed_errors.append(
                np.mean(
                    np.abs(pred - true),
                    axis=1,
                )
            )

        window_errors[cfg] = np.mean(
            seed_errors,
            axis=0,
        )

    n_test_windows = len(window_errors[CONFIGS[0]])
    event_map = validate_event_map(
        event_map,
        n_test_windows,
    )

    rows = []

    for event, indexes in event_map.items():
        start = indexes["start"]
        end = indexes["end"]

        row = {
            "event": event,
            "category": event_to_category.get(event),
            "n_test_windows": end - start,
        }

        for cfg in CONFIGS:
            row[cfg] = float(
                window_errors[cfg][start:end].mean()
            )

        rows.append(row)

    missing_categories = [
        row["event"]
        for row in rows
        if row["category"] is None
    ]

    if missing_categories:
        raise KeyError(
            "Events missing from event_summary.csv: "
            f"{missing_categories}"
        )

    return pd.DataFrame(rows)


def category_metrics(event_df):
    rows = []

    for category, group in event_df.groupby("category"):
        for cfg in CONFIGS:
            rows.append({
                "category": category,
                "configuration": cfg,
                "n_events": len(group),
                "mean_event_mae": group[cfg].mean(),
                "median_event_mae": group[cfg].median(),
            })

    return pd.DataFrame(rows)


def event_bootstrap(event_df):
    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    comparisons = [
        ("A", "B"),
        ("A", "C"),
        ("A", "D"),
        ("B", "C"),
    ]

    rows = []
    n_events = len(event_df)

    for a, b in comparisons:
        diff = (
            event_df[a].to_numpy()
            - event_df[b].to_numpy()
        )

        boot = np.empty(
            N_BOOT,
            dtype=float,
        )

        for i in range(N_BOOT):
            indexes = rng.integers(
                0,
                n_events,
                n_events,
            )

            boot[i] = diff[indexes].mean()

        lower, upper = np.percentile(
            boot,
            [2.5, 97.5],
        )

        rows.append({
            "comparison": f"{a}-{b}",
            "mean_difference": diff.mean(),
            "median_difference": np.median(diff),
            "ci_2_5": lower,
            "ci_97_5": upper,
            "wins_first_minus_second_positive":
                int((diff > 0).sum()),
            "n_events": n_events,
        })

    return pd.DataFrame(rows)


def gemini_sensitivity():
    event_map = load_event_map()

    reference = load_predictions(CONFIGS[0], SEEDS[0])
    n_test_windows = len(reference["test_targets"])
    event_map = validate_event_map(event_map, n_test_windows)

    if GEMINI_EVENT not in event_map:
        raise KeyError(
            f"{GEMINI_EVENT!r} is not present in the test event map."
        )

    gemini = event_map[GEMINI_EVENT]

    mask = np.ones(n_test_windows, dtype=bool)

    mask[
        gemini["start"]:
        gemini["end"]
    ] = False

    rows = []

    for cfg in CONFIGS:
        for seed in SEEDS:
            data = load_predictions(cfg, seed)

            pred = data["test_predictions"][mask]
            true = data["test_targets"][mask]

            errors = pred - true

            rows.append({
                "configuration": cfg,
                "seed": seed,
                "mae": float(
                    np.mean(np.abs(errors))
                ),
                "mse": float(
                    np.mean(errors ** 2)
                ),
            })

    df = pd.DataFrame(rows)

    summary = (
        df.groupby("configuration")
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
        )
        .reset_index()
    )

    return df, summary


def causal_sensitivity():
    path = CAUSAL_ROOT / "summary_metrics.csv"

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def baseline_metrics():
    return pd.read_csv(BASELINE_FILE)


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    seed_metrics, pooled = pooled_metrics()
    horizon_seed, horizon = horizon_metrics()
    events = event_metrics()
    categories = category_metrics(events)
    bootstrap = event_bootstrap(events)
    gemini_seed, gemini = gemini_sensitivity()
    causal = causal_sensitivity()
    baselines = baseline_metrics()

    seed_metrics.to_csv(
        OUTPUT_DIR / "pooled_seed_metrics.csv",
        index=False,
    )

    pooled.to_csv(
        OUTPUT_DIR / "pooled_summary.csv",
        index=False,
    )

    horizon_seed.to_csv(
        OUTPUT_DIR / "horizon_seed_metrics.csv",
        index=False,
    )

    horizon.to_csv(
        OUTPUT_DIR / "horizon_summary.csv",
        index=False,
    )

    events.to_csv(
        OUTPUT_DIR / "event_level_metrics.csv",
        index=False,
    )

    categories.to_csv(
        OUTPUT_DIR / "category_level_metrics.csv",
        index=False,
    )

    bootstrap.to_csv(
        OUTPUT_DIR / "event_bootstrap_ci.csv",
        index=False,
    )

    gemini_seed.to_csv(
        OUTPUT_DIR / "gemini_excluded_seed_metrics.csv",
        index=False,
    )

    gemini.to_csv(
        OUTPUT_DIR / "gemini_excluded_summary.csv",
        index=False,
    )

    baselines.to_csv(
        OUTPUT_DIR / "baseline_metrics.csv",
        index=False,
    )

    if not causal.empty:
        causal.to_csv(
            OUTPUT_DIR / "causal_sensitivity_summary.csv",
            index=False,
        )

    print("\n=== POOLED A/B/C/D SUMMARY ===")
    print(pooled.to_string(index=False))

    print("\n=== EVENT-LEVEL BOOTSTRAP CI ===")
    print(bootstrap.to_string(index=False))

    print("\n=== GEMINI-EXCLUDED SUMMARY ===")
    print(gemini.to_string(index=False))

    print("\nSaved final evaluation outputs to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
