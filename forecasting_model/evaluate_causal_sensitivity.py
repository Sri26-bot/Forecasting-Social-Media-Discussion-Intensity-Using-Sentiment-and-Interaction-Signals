import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from forecasting_model.config import (
    BATCH_SIZE,
    LOOKBACK,
    HORIZON,
)
from forecasting_model.model import build_model
from forecasting_model.train import (
    evaluate_model,
    make_metric_rows,
)


MAIN_WINDOWS = None
CAUSAL_WINDOWS = None
MODEL_ROOT = None
OUTPUT_ROOT = None

SEEDS = [42, 43, 44, 45, 46]

CONFIG_FOLDERS = {
    "A": "A_DI",
    "B": "B_DI_SENTIMENT",
    "C": "C_DI_INTERACTION",
    "D": "D_DI_SENTIMENT_INTERACTION",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained models on causal-sensitivity inputs."
    )
    parser.add_argument(
        "--main-windows-dir",
        type=Path,
        default=REPO_ROOT / "project_pipeline" / "output" / "windows",
        help="Official window directory (default: project_pipeline/output/windows).",
    )
    parser.add_argument(
        "--causal-windows-dir",
        type=Path,
        default=(
            REPO_ROOT / "project_pipeline" / "output_causal" / "windows"
        ),
        help=(
            "Causal window directory (default: "
            "project_pipeline/output_causal/windows)."
        ),
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=REPO_ROOT / "forecasting_model" / "outputs" / "main_experiment",
        help=(
            "Trained model directory (default: "
            "forecasting_model/outputs/main_experiment)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            REPO_ROOT
            / "forecasting_model"
            / "outputs"
            / "causal_sensitivity"
        ),
        help=(
            "Evaluation output directory (default: "
            "forecasting_model/outputs/causal_sensitivity)."
        ),
    )
    return parser.parse_args()


def load_causal_x_original_y(configuration, split):
    folder = CONFIG_FOLDERS[configuration]

    causal_windows = np.load(
        CAUSAL_WINDOWS / folder / f"{split}_windows.npy"
    )

    main_windows = np.load(
        MAIN_WINDOWS / folder / f"{split}_windows.npy"
    )

    # Historical inputs come from causal forward-fill-only data.
    x = causal_windows[:, :LOOKBACK, :].astype(np.float32)

    # Forecast targets remain the original locked DI targets.
    y = main_windows[:, LOOKBACK:, 0].astype(np.float32)

    if x.ndim != 3:
        raise ValueError(
            f"Causal inputs must be 3D; found shape {x.shape}."
        )

    if y.ndim != 2:
        raise ValueError(
            f"DI targets must be 2D; found shape {y.shape}."
        )

    if x.shape[0] != y.shape[0]:
        raise ValueError(
            "Causal input and original target sample counts differ: "
            f"{x.shape[0]} != {y.shape[0]}."
        )

    if y.shape[1] != HORIZON:
        raise ValueError(
            f"Expected target horizon {HORIZON}; found {y.shape[1]}."
        )

    if not np.isfinite(x).all():
        raise ValueError("Causal inputs contain non-finite values.")

    if not np.isfinite(y).all():
        raise ValueError("Original DI targets contain non-finite values.")

    return x, y


def make_loader(x, y):
    dataset = TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(y),
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )


def main():
    global MAIN_WINDOWS, CAUSAL_WINDOWS, MODEL_ROOT, OUTPUT_ROOT

    args = parse_args()
    MAIN_WINDOWS = args.main_windows_dir.expanduser().resolve()
    CAUSAL_WINDOWS = args.causal_windows_dir.expanduser().resolve()
    MODEL_ROOT = args.model_root.expanduser().resolve()
    OUTPUT_ROOT = args.output_dir.expanduser().resolve()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    metric_rows = []

    for configuration in ["A", "B", "C", "D"]:
        for seed in SEEDS:

            print(
                f"Configuration {configuration}, "
                f"seed {seed}"
            )

            model = build_model(configuration).to(device)

            checkpoint = (
                MODEL_ROOT
                / configuration
                / f"seed_{seed}"
                / "best_model.pt"
            )

            state = torch.load(
                checkpoint,
                map_location=device,
                weights_only=True,
            )

            model.load_state_dict(state)

            prediction_data = {}

            for split in ["val", "test"]:
                x, y = load_causal_x_original_y(
                    configuration,
                    split,
                )

                loader = make_loader(x, y)

                predictions, targets, metrics = evaluate_model(
                    model,
                    loader,
                    device,
                )

                split_label = (
                    "validation"
                    if split == "val"
                    else "test"
                )

                metric_rows.extend(
                    make_metric_rows(
                        configuration,
                        seed,
                        split_label,
                        metrics,
                    )
                )

                prediction_data[
                    f"{split_label}_predictions"
                ] = predictions

                prediction_data[
                    f"{split_label}_targets"
                ] = targets

                print(
                    f"  {split_label}: "
                    f"MAE={metrics['overall_mae']:.6f}, "
                    f"MSE={metrics['overall_mse']:.6f}"
                )

            run_dir = (
                OUTPUT_ROOT
                / configuration
                / f"seed_{seed}"
            )
            run_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            np.savez_compressed(
                run_dir / "predictions.npz",
                **prediction_data,
            )

    metrics_df = pd.DataFrame(metric_rows)

    metrics_df.to_csv(
        OUTPUT_ROOT / "seed_metrics.csv",
        index=False,
    )

    overall = metrics_df[
        metrics_df["horizon_day"] == "overall"
    ]

    summary = (
        overall
        .groupby(["configuration", "split"])
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_ROOT / "summary_metrics.csv",
        index=False,
    )

    print("\n=== CAUSAL SENSITIVITY SUMMARY ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
