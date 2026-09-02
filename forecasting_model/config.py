"""Fixed configuration for the PatchTSMixer forecasting experiment."""

from pathlib import Path


# ---------------------------------------------------------
# Repository paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

WINDOW_ROOT = (
    PROJECT_ROOT
    / "project_pipeline"
    / "output"
    / "windows"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "forecasting_model"
    / "outputs"
)


# ---------------------------------------------------------
# Locked forecasting design
# ---------------------------------------------------------

LOOKBACK = 14
HORIZON = 7
TOTAL_WINDOW = LOOKBACK + HORIZON

# DI is the first channel in every A/B/C/D configuration.
DI_CHANNEL = 0

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------
# Fixed PatchTSMixer architecture
# ---------------------------------------------------------

# Fourteen days are divided into seven two-day patches.
PATCH_LENGTH = 2
PATCH_STRIDE = 2

D_MODEL = 16
EXPANSION_FACTOR = 2
NUM_MIXER_BLOCKS = 2

DROPOUT = 0.10
GATED_ATTENTION = True

# Fixed training protocol
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

MAX_EPOCHS = 200
EARLY_STOPPING_PATIENCE = 20
MIN_IMPROVEMENT = 1e-6

SEEDS = (42, 43, 44, 45, 46)

# ---------------------------------------------------------
# A/B/C/D feature configurations
# ---------------------------------------------------------

CONFIGURATIONS = {
    "A": {
        "folder": "A_DI",
        "features": (
            "DI_normalized",
        ),
        "num_channels": 1,
    },
    "B": {
        "folder": "B_DI_SENTIMENT",
        "features": (
            "DI_normalized",
            "sentiment_normalized",
        ),
        "num_channels": 2,
    },
    "C": {
        "folder": "C_DI_INTERACTION",
        "features": (
            "DI_normalized",
            "interaction_ratio_normalized",
        ),
        "num_channels": 2,
    },
    "D": {
        "folder": "D_DI_SENTIMENT_INTERACTION",
        "features": (
            "DI_normalized",
            "sentiment_normalized",
            "interaction_ratio_normalized",
        ),
        "num_channels": 3,
    },
}


# ---------------------------------------------------------
# Path helper functions
# ---------------------------------------------------------

def window_path(configuration: str, split: str) -> Path:
    """Return the path to an existing forecasting-window array."""

    configuration = configuration.upper()
    split = split.lower()

    if configuration not in CONFIGURATIONS:
        raise ValueError(
            f"Unknown configuration: {configuration}. "
            f"Choose from {tuple(CONFIGURATIONS)}."
        )

    if split not in SPLITS:
        raise ValueError(
            f"Unknown split: {split}. "
            f"Choose from {SPLITS}."
        )

    folder = CONFIGURATIONS[configuration]["folder"]

    return (
        WINDOW_ROOT
        / folder
        / f"{split}_windows.npy"
    )


def metadata_path(configuration: str) -> Path:
    """Return the metadata path for one configuration."""

    configuration = configuration.upper()

    if configuration not in CONFIGURATIONS:
        raise ValueError(
            f"Unknown configuration: {configuration}. "
            f"Choose from {tuple(CONFIGURATIONS)}."
        )

    folder = CONFIGURATIONS[configuration]["folder"]

    return (
        WINDOW_ROOT
        / folder
        / "metadata.json"
    )