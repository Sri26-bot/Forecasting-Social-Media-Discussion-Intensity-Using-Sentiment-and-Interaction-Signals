from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    REPO_ROOT
    / "project_pipeline"
    / "output"
    / "windows"
    / "A_DI"
)

train = np.load(DATA_DIR / "train_windows.npy")
val = np.load(DATA_DIR / "val_windows.npy")
test = np.load(DATA_DIR / "test_windows.npy")

print("Complete window shapes")
print("Train:", train.shape)
print("Validation:", val.shape)
print("Test:", test.shape)

# The first 14 days are historical inputs.
X_train = train[:, :14, :]
X_val = val[:, :14, :]
X_test = test[:, :14, :]

# The final seven days of column 0 are future DI targets.
y_train = train[:, 14:, 0]
y_val = val[:, 14:, 0]
y_test = test[:, 14:, 0]

print("\nInput and target shapes")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("\nMissing values")
print("Train:", np.isnan(train).sum())
print("Validation:", np.isnan(val).sum())
print("Test:", np.isnan(test).sum())

# Verify that the locked pipeline has the expected structure.
assert train.shape == (1634, 21, 1)
assert val.shape == (184, 21, 1)
assert test.shape == (510, 21, 1)

assert X_train.shape == (1634, 14, 1)
assert y_train.shape == (1634, 7)

assert not np.isnan(train).any()
assert not np.isnan(val).any()
assert not np.isnan(test).any()

print("\nData validation passed.")