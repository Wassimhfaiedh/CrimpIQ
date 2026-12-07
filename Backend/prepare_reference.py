import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

# Load datasets
full = pd.read_csv(
    DATA_DIR / "full_dataset.csv",
    dtype={"CrimpID": str}
)

test = pd.read_csv(
    DATA_DIR / "test_dataset.csv",
    dtype={"CrimpID": str}
)

# Validate IDs
assert full["CrimpID"].is_unique
assert test["CrimpID"].is_unique
assert test["CrimpID"].isin(full["CrimpID"]).all()

# Extract training data
train = full[
    ~full["CrimpID"].isin(test["CrimpID"])
].copy()

# Save training dataset
train.to_csv(
    DATA_DIR / "train_dataset.csv",
    index=False
)

print("Full Dataset:", len(full))
print("Test Dataset:", len(test))
print("Training Dataset:", len(train))