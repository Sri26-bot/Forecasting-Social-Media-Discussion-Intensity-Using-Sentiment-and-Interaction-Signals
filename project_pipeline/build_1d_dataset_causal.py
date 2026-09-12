import argparse
import json
import os
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = None
SEQ_LEN = 14
PRED_LEN = 7


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the causally imputed SURGE 1D dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help=(
            "SURGE events directory containing event_metadata.json. "
            "Defaults to SURGE_DATA_DIR, data/events in this repository, "
            "or a sibling SURGE-official checkout."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "project_pipeline" / "output_causal",
        help="Output directory (default: project_pipeline/output_causal).",
    )
    return parser.parse_args()


def resolve_data_dir(explicit_data_dir=None):
    candidates = []

    if explicit_data_dir is not None:
        candidates.append(explicit_data_dir)

    env_data_dir = os.environ.get("SURGE_DATA_DIR")
    if env_data_dir:
        candidates.append(Path(env_data_dir))

    candidates.extend([
        REPO_ROOT / "data" / "events",
        REPO_ROOT.parent / "SURGE-official" / "data" / "events",
    ])

    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if (candidate / "event_metadata.json").is_file():
            return candidate

    checked = "\n  - ".join(str(path.expanduser()) for path in candidates)
    raise FileNotFoundError(
        "Could not locate the SURGE events directory. Checked:\n"
        f"  - {checked}\n"
        "Pass --data-dir or set SURGE_DATA_DIR."
    )


def fill_segment(values):
    values = list(values)

    first_value = next(
        (float(v) for v in values if pd.notna(v)),
        0.0
    )

    filled = []
    current = first_value

    for v in values:
        if pd.notna(v):
            current = float(v)
        filled.append(current)

    return np.array(filled, dtype=float)


def normalization_stats(values):
    train_end = int(len(values) * 0.7)

    train_values = fill_segment(values[:train_end])

    if len(train_values) == 0:
        return 0.0, 1.0

    mean = train_values.mean()
    std = train_values.std(ddof=0)

    if std == 0:
        std = 1.0

    return mean, std


def split_impute(values):
    values = np.asarray(values, dtype=float)

    T = len(values)

    train_end = int(T * 0.7)
    val_end_strict = int(T * 0.8)

    if val_end_strict > T - PRED_LEN:
        val_end = max(train_end, T - PRED_LEN)
    else:
        val_end = val_end_strict

    def impute_segment(seg, seed=None):
        seg = np.asarray(seg, dtype=float)

        if len(seg) == 0:
            return seg

        s = pd.Series(seg)

        # Causal sensitivity:
        # use only information available from the past.
        if seed is not None:
            s.iloc[0] = seed if pd.isna(s.iloc[0]) else s.iloc[0]

        s = s.ffill()

        # At the very beginning of training there may be no prior value.
        # Because this is the normalized series, 0 is the training-centred
        # neutral fallback and does not use a future observation.
        s = s.fillna(0.0)

        return s.to_numpy(dtype=float)

    train = impute_segment(values[:train_end])

    train_seed = (
        train[np.isfinite(train)][-1]
        if np.isfinite(train).any()
        else None
    )

    val = impute_segment(
        values[train_end:val_end],
        seed=train_seed
    )

    val_seed = (
        val[np.isfinite(val)][-1]
        if np.isfinite(val).any()
        else train_seed
    )

    test = impute_segment(
        values[val_end:],
        seed=val_seed
    )

    combined = np.concatenate([train, val, test])

    return combined, train_end, val_end


def build_event(event_meta):
    event = event_meta["name"]

    di_file = DATA_DIR / f"{event}_1D" / "comment_count.csv"
    sp_file = DATA_DIR / f"{event}_1D" / "sentiment_polarity.csv"
    edge_file = DATA_DIR / event / "edges.jsonl"

    if not (
        di_file.exists()
        and sp_file.exists()
        and edge_file.exists()
    ):
        return None

    # ----------------------------
    # Load DI
    # ----------------------------
    di = pd.read_csv(di_file)

    di["time"] = pd.to_datetime(di["time"])
    di["day"] = di["time"].dt.strftime("%Y-%m-%d")

    di = di.rename(columns={"count": "DI"})

    # ----------------------------
    # Load sentiment
    # ----------------------------
    sp = pd.read_csv(sp_file)

    sp["time"] = pd.to_datetime(sp["time"])
    sp["day"] = sp["time"].dt.strftime("%Y-%m-%d")

    sp = sp.rename(columns={"polarity": "sentiment"})

    # ----------------------------
    # Count interaction edges
    # ----------------------------
    edge_counts = Counter()

    with open(edge_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            edge = json.loads(line)

            src = edge.get("source_time")

            if src:
                edge_counts[src[:10]] += 1

    di["edge_count"] = (
        di["day"]
        .map(edge_counts)
        .fillna(0)
        .astype(int)
    )

    # ----------------------------
    # Interaction ratio
    # IMPORTANT:
    # Missing DI -> missing ratio
    # ----------------------------
    di["interaction_ratio"] = np.where(
        di["DI"].isna(),
        np.nan,
        np.where(
            di["DI"] > 0,
            di["edge_count"] / di["DI"],
            0.0
        )
    )

    # ----------------------------
    # Merge DI + SP + interaction
    # ----------------------------
    df = di[
        [
            "day",
            "DI",
            "edge_count",
            "interaction_ratio"
        ]
    ].merge(
        sp[["day", "sentiment"]],
        on="day",
        how="left"
    )

    df.insert(0, "event", event)
    df.insert(1, "category", event_meta["category"])

    # ----------------------------
    # Normalize using train-only
    # statistics
    # ----------------------------
    for col in [
        "DI",
        "sentiment",
        "interaction_ratio"
    ]:
        mean, std = normalization_stats(df[col].tolist())

        df[f"{col}_normalized"] = (
            df[col] - mean
        ) / std

    # ----------------------------
    # Split-aware imputation
    # ----------------------------
    split_info = None

    for col in [
        "DI_normalized",
        "sentiment_normalized",
        "interaction_ratio_normalized"
    ]:
        filled, train_end, val_end = split_impute(
            df[col].to_numpy()
        )

        df[col] = filled

        split_info = {
            "train_end": train_end,
            "val_end": val_end,
            "T": len(df)
        }

    return df, split_info


def main():
    global DATA_DIR

    args = parse_args()
    DATA_DIR = resolve_data_dir(args.data_dir)

    metadata_file = DATA_DIR / "event_metadata.json"

    with open(metadata_file, "r") as f:
        metadata = json.load(f)

    all_events = []
    summaries = []

    for event_meta in metadata["events"]:

        if "1D" not in event_meta.get(
            "available_granularities",
            []
        ):
            continue

        result = build_event(event_meta)

        if result is None:
            continue

        df, split_info = result

        all_events.append(df)

        summaries.append({
            "event": event_meta["name"],
            "category": event_meta["category"],
            "rows": len(df),
            "train_end": split_info["train_end"],
            "val_end": split_info["val_end"],
            "test_bins":
                len(df) - split_info["val_end"]
        })

    combined = pd.concat(
        all_events,
        ignore_index=True
    )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    combined.to_csv(
        output_dir / "surge_1d_processed.csv",
        index=False
    )

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        output_dir / "event_summary.csv",
        index=False
    )

    print("\nDONE")
    print("Events:", combined["event"].nunique())
    print("Rows:", len(combined))

    print("\nMissing normalized values:")
    print(
        combined[
            [
                "DI_normalized",
                "sentiment_normalized",
                "interaction_ratio_normalized"
            ]
        ].isna().sum()
    )

    print("\nDuplicate event-day rows:")
    print(
        combined.duplicated(
            ["event", "day"]
        ).any()
    )

    print("\nOutput:")
    print(output_dir / "surge_1d_processed.csv")


if __name__ == "__main__":
    main()
