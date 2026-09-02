"""Train and evaluate the adapted PatchTSMixer forecasting model."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from forecasting_model.config import (
    BATCH_SIZE,
    CONFIGURATIONS,
    DROPOUT,
    D_MODEL,
    EARLY_STOPPING_PATIENCE,
    EXPANSION_FACTOR,
    GATED_ATTENTION,
    HORIZON,
    LEARNING_RATE,
    LOOKBACK,
    MAX_EPOCHS,
    MIN_IMPROVEMENT,
    NUM_MIXER_BLOCKS,
    OUTPUT_ROOT,
    PATCH_LENGTH,
    PATCH_STRIDE,
    SEEDS,
    WEIGHT_DECAY,
)
from forecasting_model.data import load_split
from forecasting_model.model import build_model


def set_seed(seed):
    """Make each experiment reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(
    configuration,
    split,
    batch_size,
    shuffle,
    seed,
):
    """Create one PyTorch data loader."""

    inputs, targets = load_split(
        configuration,
        split,
    )

    dataset = TensorDataset(
        torch.from_numpy(inputs),
        torch.from_numpy(targets),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )

    return loader, inputs.shape, targets.shape


def calculate_metrics(predictions, targets):
    """Calculate overall and day-wise MAE and MSE."""

    errors = predictions - targets

    overall_mae = float(
        np.mean(np.abs(errors))
    )

    overall_mse = float(
        np.mean(errors ** 2)
    )

    day_mae = np.mean(
        np.abs(errors),
        axis=0,
    )

    day_mse = np.mean(
        errors ** 2,
        axis=0,
    )

    return {
        "overall_mae": overall_mae,
        "overall_mse": overall_mse,
        "day_mae": day_mae,
        "day_mse": day_mse,
    }


def evaluate_model(
    model,
    loader,
    device,
):
    """Generate predictions without updating the model."""

    model.eval()

    prediction_parts = []
    target_parts = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            predictions = model(inputs)

            prediction_parts.append(
                predictions.cpu().numpy()
            )

            target_parts.append(
                targets.cpu().numpy()
            )

    predictions = np.concatenate(
        prediction_parts,
        axis=0,
    )

    targets = np.concatenate(
        target_parts,
        axis=0,
    )

    metrics = calculate_metrics(
        predictions,
        targets,
    )

    return predictions, targets, metrics


def make_metric_rows(
    configuration,
    seed,
    split,
    metrics,
):
    """Convert metrics into rows for a CSV file."""

    rows = [
        {
            "configuration": configuration,
            "seed": seed,
            "split": split,
            "horizon_day": "overall",
            "mae": metrics["overall_mae"],
            "mse": metrics["overall_mse"],
        }
    ]

    for day_index in range(HORIZON):
        rows.append({
            "configuration": configuration,
            "seed": seed,
            "split": split,
            "horizon_day": day_index + 1,
            "mae": float(
                metrics["day_mae"][day_index]
            ),
            "mse": float(
                metrics["day_mse"][day_index]
            ),
        })

    return rows


def train_one_run(
    configuration,
    seed,
    run_name,
    batch_size,
    learning_rate,
    weight_decay,
    max_epochs,
    patience,
    skip_test,
):
    """Train one configuration using one random seed."""

    set_seed(seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    run_dir = (
        OUTPUT_ROOT
        / run_name
        / configuration
        / f"seed_{seed}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        run_dir / "best_model.pt"
    )

    train_loader, train_input_shape, train_target_shape = (
        make_loader(
            configuration=configuration,
            split="train",
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
        )
    )

    val_loader, val_input_shape, val_target_shape = (
        make_loader(
            configuration=configuration,
            split="val",
            batch_size=batch_size,
            shuffle=False,
            seed=seed,
        )
    )

    model = build_model(
        configuration
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    loss_function = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_val_mse = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows = []

    print()
    print(
        f"Configuration {configuration}, "
        f"seed {seed}, device {device}"
    )

    print(
        f"Train input: {train_input_shape}, "
        f"target: {train_target_shape}"
    )

    print(
        f"Validation input: {val_input_shape}, "
        f"target: {val_target_shape}"
    )

    print(
        f"Trainable parameters: "
        f"{parameter_count:,}"
    )

    for epoch in range(
        1,
        max_epochs + 1,
    ):
        model.train()

        training_squared_error = 0.0
        training_element_count = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(inputs)

            loss = loss_function(
                predictions,
                targets,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            training_squared_error += (
                loss.item()
                * targets.numel()
            )

            training_element_count += (
                targets.numel()
            )

        train_mse = (
            training_squared_error
            / training_element_count
        )

        _, _, val_metrics = evaluate_model(
            model,
            val_loader,
            device,
        )

        val_mse = val_metrics[
            "overall_mse"
        ]

        val_mae = val_metrics[
            "overall_mae"
        ]

        history_rows.append({
            "epoch": epoch,
            "train_mse": train_mse,
            "val_mse": val_mse,
            "val_mae": val_mae,
        })

        print(
            f"Epoch {epoch:03d} | "
            f"train MSE={train_mse:.6f} | "
            f"val MSE={val_mse:.6f} | "
            f"val MAE={val_mae:.6f}"
        )

        if not np.isfinite(val_mse):
            raise RuntimeError(
                "Validation loss became non-finite."
            )

        improved = (
            val_mse
            < best_val_mse
            - MIN_IMPROVEMENT
        )

        if improved:
            best_val_mse = val_mse
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= patience
        ):
            print(
                "Early stopping at epoch "
                f"{epoch}."
            )
            break

    history = pd.DataFrame(
        history_rows
    )

    history.to_csv(
        run_dir / "training_history.csv",
        index=False,
    )

    best_state = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        best_state
    )

    val_predictions, val_targets, val_metrics = (
        evaluate_model(
            model,
            val_loader,
            device,
        )
    )

    metric_rows = make_metric_rows(
        configuration=configuration,
        seed=seed,
        split="validation",
        metrics=val_metrics,
    )

    prediction_data = {
        "validation_predictions":
            val_predictions,
        "validation_targets":
            val_targets,
    }

    test_input_shape = None
    test_target_shape = None

    if not skip_test:
        test_loader, test_input_shape, test_target_shape = (
            make_loader(
                configuration=configuration,
                split="test",
                batch_size=batch_size,
                shuffle=False,
                seed=seed,
            )
        )

        (
            test_predictions,
            test_targets,
            test_metrics,
        ) = evaluate_model(
            model,
            test_loader,
            device,
        )

        metric_rows.extend(
            make_metric_rows(
                configuration=configuration,
                seed=seed,
                split="test",
                metrics=test_metrics,
            )
        )

        prediction_data[
            "test_predictions"
        ] = test_predictions

        prediction_data[
            "test_targets"
        ] = test_targets

        print(
            f"Test MAE="
            f"{test_metrics['overall_mae']:.6f} | "
            f"Test MSE="
            f"{test_metrics['overall_mse']:.6f}"
        )

    np.savez_compressed(
        run_dir / "predictions.npz",
        **prediction_data,
    )

    run_metrics = pd.DataFrame(
        metric_rows
    )

    run_metrics.to_csv(
        run_dir / "metrics.csv",
        index=False,
    )

    run_information = {
        "model": "PatchTSMixerForPrediction",
        "configuration": configuration,
        "features": list(
            CONFIGURATIONS[
                configuration
            ]["features"]
        ),
        "seed": seed,
        "device": str(device),
        "lookback": LOOKBACK,
        "horizon": HORIZON,
        "patch_length": PATCH_LENGTH,
        "patch_stride": PATCH_STRIDE,
        "d_model": D_MODEL,
        "expansion_factor":
            EXPANSION_FACTOR,
        "num_mixer_blocks":
            NUM_MIXER_BLOCKS,
        "dropout": DROPOUT,
        "gated_attention":
            GATED_ATTENTION,
        "batch_size": batch_size,
        "learning_rate":
            learning_rate,
        "weight_decay":
            weight_decay,
        "maximum_epochs":
            max_epochs,
        "early_stopping_patience":
            patience,
        "selection_metric":
            "validation_mse",
        "best_epoch": best_epoch,
        "best_validation_mse":
            best_val_mse,
        "trainable_parameters":
            parameter_count,
        "train_input_shape":
            list(train_input_shape),
        "train_target_shape":
            list(train_target_shape),
        "validation_input_shape":
            list(val_input_shape),
        "validation_target_shape":
            list(val_target_shape),
        "test_input_shape":
            (
                list(test_input_shape)
                if test_input_shape
                is not None
                else None
            ),
        "test_target_shape":
            (
                list(test_target_shape)
                if test_target_shape
                is not None
                else None
            ),
        "test_evaluated":
            not skip_test,
    }

    with open(
        run_dir / "run_information.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            run_information,
            file,
            indent=2,
        )

    print(
        f"Best epoch: {best_epoch} | "
        f"Best validation MSE: "
        f"{best_val_mse:.6f}"
    )

    return metric_rows


def save_combined_results(
    metric_rows,
    run_name,
):
    """Save results across configurations and seeds."""

    experiment_dir = (
        OUTPUT_ROOT / run_name
    )

    metrics = pd.DataFrame(
        metric_rows
    )

    metrics.to_csv(
        experiment_dir
        / "all_metrics.csv",
        index=False,
    )

    overall = metrics[
        metrics["horizon_day"]
        == "overall"
    ].copy()

    if overall.empty:
        return

    summary = (
        overall
        .groupby(
            [
                "configuration",
                "split",
            ]
        )[["mae", "mse"]]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "configuration",
        "split",
        "mae_mean",
        "mae_std",
        "mse_mean",
        "mse_std",
    ]

    summary.to_csv(
        experiment_dir
        / "summary_metrics.csv",
        index=False,
    )


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Train PatchTSMixer for "
            "discussion-intensity forecasting."
        )
    )

    parser.add_argument(
        "--configuration",
        choices=[
            "A",
            "B",
            "C",
            "D",
            "all",
        ],
        default="A",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(SEEDS),
    )

    parser.add_argument(
        "--run-name",
        default="main_experiment",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=WEIGHT_DECAY,
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=MAX_EPOCHS,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE,
    )

    parser.add_argument(
        "--skip-test",
        action="store_true",
        help=(
            "Do not evaluate the test set. "
            "Use this for smoke tests."
        ),
    )

    return parser.parse_args()


def main():
    arguments = parse_arguments()

    if arguments.configuration == "all":
        configurations = [
            "A",
            "B",
            "C",
            "D",
        ]
    else:
        configurations = [
            arguments.configuration
        ]

    all_metric_rows = []

    for configuration in configurations:
        for seed in arguments.seeds:
            rows = train_one_run(
                configuration=
                    configuration,
                seed=seed,
                run_name=
                    arguments.run_name,
                batch_size=
                    arguments.batch_size,
                learning_rate=
                    arguments.learning_rate,
                weight_decay=
                    arguments.weight_decay,
                max_epochs=
                    arguments.max_epochs,
                patience=
                    arguments.patience,
                skip_test=
                    arguments.skip_test,
            )

            all_metric_rows.extend(
                rows
            )

    save_combined_results(
        metric_rows=all_metric_rows,
        run_name=arguments.run_name,
    )

    print()
    print(
        "Experiment completed successfully."
    )


if __name__ == "__main__":
     main()