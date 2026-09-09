import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = None
OUTPUT_DIR = None

SEQ_LEN = 14
PRED_LEN = 7


CONFIGS = {
    "A_DI": [
        "DI_normalized",
    ],
    "B_DI_SENTIMENT": [
        "DI_normalized",
        "sentiment_normalized",
    ],
    "C_DI_INTERACTION": [
        "DI_normalized",
        "interaction_ratio_normalized",
    ],
    "D_DI_SENTIMENT_INTERACTION": [
        "DI_normalized",
        "sentiment_normalized",
        "interaction_ratio_normalized",
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build model windows from the causal SURGE dataset."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=(
            REPO_ROOT
            / "project_pipeline"
            / "output_causal"
            / "surge_1d_processed.csv"
        ),
        help=(
            "Causal processed CSV (default: "
            "project_pipeline/output_causal/surge_1d_processed.csv)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            REPO_ROOT
            / "project_pipeline"
            / "output_causal"
            / "windows"
        ),
        help=(
            "Window output directory (default: "
            "project_pipeline/output_causal/windows)."
        ),
    )
    return parser.parse_args()


def make_windows(values, seq_len, pred_len):
    window_len = seq_len + pred_len

    if len(values) < window_len:
        return np.empty(
            (0, window_len, values.shape[1]),
            dtype=np.float32,
        )

    windows = []

    for start in range(
        len(values) - window_len + 1
    ):
        windows.append(
            values[
                start:start + window_len
            ]
        )

    return np.asarray(
        windows,
        dtype=np.float32,
    )


def get_split_boundaries(T):
    train_end = int(T * 0.7)
    val_end_strict = int(T * 0.8)

    if val_end_strict > T - PRED_LEN:
        val_end = max(
            train_end,
            T - PRED_LEN
        )
    else:
        val_end = val_end_strict

    return train_end, val_end


def split_windows(windows, train_end, val_end):
    if len(windows) == 0:
        return (
            windows,
            windows,
            windows,
        )

    y_starts = (
        np.arange(len(windows))
        + SEQ_LEN
    )

    y_ends = (
        y_starts
        + PRED_LEN
    )

    train_mask = (
        y_ends <= train_end
    )

    val_mask = (
        (y_starts >= train_end)
        & (y_ends <= val_end)
    )

    test_mask = (
        y_starts >= val_end
    )

    return (
        windows[train_mask],
        windows[val_mask],
        windows[test_mask],
    )


def main():
    global INPUT_FILE, OUTPUT_DIR

    args = parse_args()
    INPUT_FILE = args.input_file.expanduser().resolve()
    OUTPUT_DIR = args.output_dir.expanduser().resolve()

    df = pd.read_csv(INPUT_FILE)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_rows = []

    for config_name, features in CONFIGS.items():

        print(
            f"\nBuilding {config_name}"
        )

        train_all = []
        val_all = []
        test_all = []

        test_event_map = {}

        test_offset = 0
        included_events = []

        for event, event_df in df.groupby(
            "event",
            sort=False
        ):

            event_df = (
                event_df
                .sort_values("day")
                .reset_index(drop=True)
            )

            values = event_df[
                features
            ].to_numpy(
                dtype=np.float32
            )

            T = len(values)

            if T < (
                SEQ_LEN + PRED_LEN
            ):
                continue

            train_end, val_end = (
                get_split_boundaries(T)
            )

            windows = make_windows(
                values,
                SEQ_LEN,
                PRED_LEN,
            )

            train_w, val_w, test_w = (
                split_windows(
                    windows,
                    train_end,
                    val_end,
                )
            )

            # Match SURGE behaviour:
            # event must have at least
            # one test window.
            if len(test_w) == 0:
                continue

            if len(train_w) > 0:
                train_all.append(
                    train_w
                )

            if len(val_w) > 0:
                val_all.append(
                    val_w
                )

            test_all.append(
                test_w
            )

            included_events.append(
                event
            )

            test_event_map[event] = {
                "start": test_offset,
                "end":
                    test_offset
                    + len(test_w),
            }

            test_offset += len(
                test_w
            )

            summary_rows.append({
                "configuration":
                    config_name,
                "event":
                    event,
                "features":
                    "|".join(features),
                "T":
                    T,
                "train_end":
                    train_end,
                "val_end":
                    val_end,
                "train_windows":
                    len(train_w),
                "val_windows":
                    len(val_w),
                "test_windows":
                    len(test_w),
            })

        n_features = len(features)
        window_len = (
            SEQ_LEN + PRED_LEN
        )

        def combine(parts):
            if parts:
                return np.concatenate(
                    parts,
                    axis=0,
                )

            return np.empty(
                (
                    0,
                    window_len,
                    n_features,
                ),
                dtype=np.float32,
            )

        train_windows = combine(
            train_all
        )

        val_windows = combine(
            val_all
        )

        test_windows = combine(
            test_all
        )

        config_dir = (
            OUTPUT_DIR / config_name
        )

        config_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(
            config_dir /
            "train_windows.npy",
            train_windows,
        )

        np.save(
            config_dir /
            "val_windows.npy",
            val_windows,
        )

        np.save(
            config_dir /
            "test_windows.npy",
            test_windows,
        )

        metadata = {
            "configuration":
                config_name,
            "features":
                features,
            "seq_len":
                SEQ_LEN,
            "pred_len":
                PRED_LEN,
            "included_events":
                included_events,
            "test_event_map":
                test_event_map,
            "shapes": {
                "train":
                    list(
                        train_windows.shape
                    ),
                "validation":
                    list(
                        val_windows.shape
                    ),
                "test":
                    list(
                        test_windows.shape
                    ),
            },
        }

        with open(
            config_dir /
            "metadata.json",
            "w",
        ) as f:
            json.dump(
                metadata,
                f,
                indent=2,
            )

        print(
            "Events:",
            len(included_events)
        )

        print(
            "Train shape:",
            train_windows.shape
        )

        print(
            "Validation shape:",
            val_windows.shape
        )

        print(
            "Test shape:",
            test_windows.shape
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        OUTPUT_DIR /
        "window_summary.csv",
        index=False,
    )

    print(
        "\nDONE"
    )

    print(
        "Summary:",
        OUTPUT_DIR /
        "window_summary.csv"
    )


if __name__ == "__main__":
    main()
