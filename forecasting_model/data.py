"""Load and validate the locked A/B/C/D forecasting windows."""

import numpy as np

from forecasting_model.config import (
    CONFIGURATIONS,
    DI_CHANNEL,
    HORIZON,
    LOOKBACK,
    SPLITS,
    TOTAL_WINDOW,
    window_path,
)


def load_windows(configuration: str, split: str) -> np.ndarray:
    """Load one window array and validate its contents."""

    configuration = configuration.upper()
    split = split.lower()

    path = window_path(configuration, split)
    windows = np.load(path, allow_pickle=False)

    expected_channels = CONFIGURATIONS[configuration]["num_channels"]

    if windows.ndim != 3:
        raise ValueError(
            f"{configuration} {split}: expected a 3D array, "
            f"but found shape {windows.shape}."
        )

    if windows.shape[1] != TOTAL_WINDOW:
        raise ValueError(
            f"{configuration} {split}: expected {TOTAL_WINDOW} days, "
            f"but found {windows.shape[1]}."
        )

    if windows.shape[2] != expected_channels:
        raise ValueError(
            f"{configuration} {split}: expected "
            f"{expected_channels} channels, but found "
            f"{windows.shape[2]}."
        )

    if not np.isfinite(windows).all():
        raise ValueError(
            f"{configuration} {split}: array contains "
            "NaN or infinite values."
        )

    return windows.astype(np.float32, copy=False)


def separate_inputs_targets(
    windows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Separate each 21-day window into:

    x: first 14 historical days, all available channels
    y: final 7 days, Discussion Intensity only
    """

    x = windows[:, :LOOKBACK, :]
    y = windows[:, LOOKBACK:, DI_CHANNEL]

    if x.shape[1] != LOOKBACK:
        raise ValueError(
            f"Expected {LOOKBACK} input days, found {x.shape[1]}."
        )

    if y.shape[1] != HORIZON:
        raise ValueError(
            f"Expected {HORIZON} target days, found {y.shape[1]}."
        )

    return x, y


def load_split(
    configuration: str,
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one configuration and return its inputs and DI targets."""

    windows = load_windows(configuration, split)
    return separate_inputs_targets(windows)


def validate_di_alignment(split: str) -> None:
    """
    Confirm that A/B/C/D contain identical DI windows.

    This ensures that the only experimental difference is the
    inclusion of sentiment and/or interaction channels.
    """

    reference_di = load_windows("A", split)[:, :, DI_CHANNEL]

    for configuration in ("B", "C", "D"):
        comparison_di = load_windows(
            configuration,
            split,
        )[:, :, DI_CHANNEL]

        if reference_di.shape != comparison_di.shape:
            raise ValueError(
                f"DI shape mismatch between A and "
                f"{configuration} for {split}."
            )

        if not np.allclose(
            reference_di,
            comparison_di,
            rtol=0.0,
            atol=1e-7,
        ):
            raise ValueError(
                f"DI values are not aligned between A and "
                f"{configuration} for {split}."
            )


def run_validation() -> None:
    """Validate and display all modelling arrays."""

    print("Validating forecasting arrays\n")

    for configuration in CONFIGURATIONS:
        for split in SPLITS:
            windows = load_windows(configuration, split)
            x, y = separate_inputs_targets(windows)

            print(
                f"{configuration} {split}: "
                f"windows={windows.shape}, "
                f"input={x.shape}, "
                f"target={y.shape}"
            )

    print("\nChecking DI alignment across A/B/C/D")

    for split in SPLITS:
        validate_di_alignment(split)
        print(f"{split}: DI alignment passed")

    print("\nAll data validation checks passed.")


if __name__ == "__main__":
    run_validation()