import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).parent

df = pd.read_pickle(
    BASE_DIR / "crimp_force_curves_dataset.pkl"
)

X = np.stack(df["Force_curve_RoI"].values)
y = df["Main-label_encoded"].values

# Prepare CSV with real Crimp IDs
dataset = pd.DataFrame(
    X,
    columns=[f"f{i}" for i in range(500)]
)

dataset.insert(0, "CrimpID", df["CrimpID"].values)

# Ground truth for evaluation only
dataset["actual_class_id"] = y

# Original test split
_, test_idx = train_test_split(
    np.arange(len(df)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

output_dir = BASE_DIR.parent / "samples"
output_dir.mkdir(exist_ok=True)

# Complete dataset
dataset.to_csv(
    output_dir / "full_dataset.csv",
    index=False
)

# Test dataset
dataset.iloc[test_idx].to_csv(
    output_dir / "test_dataset.csv",
    index=False
)

print("Full Dataset:", dataset.shape)
print("Test Dataset:", dataset.iloc[test_idx].shape)