"""Check for weekly periodicity using training data only."""

import numpy as np
import pandas as pd

from forecasting_model.config import PROJECT_ROOT


DATA_PATH = (
    PROJECT_ROOT
    / "project_pipeline"
    / "output"
    / "surge_1d_processed.csv"
)

SEQ_LEN = 14
PRED_LEN = 7


def autocorrelation(values: np.ndarray, lag: int) -> float | None:
    """Calculate correlation between a series and its lagged values."""

    if len(values) <= lag:
        return None

    earlier = values[:-lag]
    later = values[lag:]

    if np.std(earlier) == 0 or np.std(later) == 0:
        return None

    return float(np.corrcoef(earlier, later)[0, 1])


def event_has_test_window(length: int) -> bool:
    """Reproduce the existing test-window inclusion rule."""

    if length < SEQ_LEN + PRED_LEN:
        return False

    train_end = int(length * 0.7)
    val_end_strict = int(length * 0.8)

    if val_end_strict > length - PRED_LEN:
        val_end = max(train_end, length - PRED_LEN)
    else:
        val_end = val_end_strict

    number_of_windows = length - (SEQ_LEN + PRED_LEN) + 1
    starts = np.arange(number_of_windows)
    target_starts = starts + SEQ_LEN

    return bool(np.any(target_starts >= val_end))


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    correlations = {
        lag: []
        for lag in range(1, 8)
    }

    included_events = 0

    for _, event_df in df.groupby("event", sort=False):
        event_df = event_df.sort_values("day").reset_index(drop=True)

        length = len(event_df)

        if not event_has_test_window(length):
            continue

        included_events += 1

        # Use only the chronological training portion.
        train_end = int(length * 0.7)

        train_di = (
            event_df["DI_normalized"]
            .iloc[:train_end]
            .to_numpy(dtype=np.float64)
        )

        for lag in range(1, 8):
            correlation = autocorrelation(train_di, lag)

            if correlation is not None and np.isfinite(correlation):
                correlations[lag].append(correlation)

    print(f"Included events: {included_events}")
    print("\nTraining-only DI autocorrelation")

    for lag in range(1, 8):
        values = np.asarray(correlations[lag], dtype=np.float64)

        if len(values) == 0:
            print(f"Lag {lag}: no eligible events")
            continue

        print(
            f"Lag {lag}: "
            f"events={len(values)}, "
            f"mean={values.mean():.4f}, "
            f"median={np.median(values):.4f}"
        )


if __name__ == "__main__":
    main()