import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

# Load original test data
df = pd.read_csv(DATA_DIR / "test_dataset.csv")

features = [f"f{i}" for i in range(500)]

# Simulate sensor measurement drift (+30%)
df[features] = df[features] * 1.30

# Save modified dataset
df.to_csv(
    DATA_DIR / "drifted_dataset.csv",
    index=False
)

print("Drift simulation completed")
print("Samples:", len(df))