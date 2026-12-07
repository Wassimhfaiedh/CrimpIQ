import hashlib
import os
from pathlib import Path
from importlib import import_module

import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost

from mlflow import MlflowClient
from mlflow.models import infer_signature
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

BASE = Path(__file__).resolve().parent
DATA = BASE / "ct_data"

NEW_DATA = DATA / "new_data.csv"
STATE = DATA / "last_processed.txt"

MODEL_NAME = "CrimpingQualityModel"

# 1. Check for new data
if not NEW_DATA.exists():
    print("No new data. Retraining skipped.")
    raise SystemExit(0)

data_hash = hashlib.sha256(NEW_DATA.read_bytes()).hexdigest()

if STATE.exists() and STATE.read_text().strip() == data_hash:
    print("Data already processed.")
    raise SystemExit(0)

# 2. Load original data
data = np.load(DATA / "training_data.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_test = data["X_test"]
y_test = data["y_test"]

# 3. Load new labeled data
df_new = pd.read_csv(NEW_DATA)

features = [f"f{i}" for i in range(500)]

X_new = df_new[features].to_numpy(dtype=float)
y_new = df_new["actual_class_id"].to_numpy()

if not np.isfinite(X_new).all():
    raise ValueError("Invalid feature values.")

if not np.isin(y_new, [0, 1, 2]).all():
    raise ValueError("Invalid class labels.")

# Avoid exact duplicate signals
seen = {
    tuple(row)
    for row in np.vstack([X_train, X_test])
}

keep = []

for i, row in enumerate(X_new):
    key = tuple(row)
    if key not in seen:
        keep.append(i)
        seen.add(key)

if not keep:
    print("No genuinely new signals.")
    raise SystemExit(0)

# Combine old and new training data
X_updated = np.vstack([X_train, X_new[keep]])
y_updated = np.concatenate([y_train, y_new[keep]])

# 4. Connect to MLflow
uri = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

mlflow.set_tracking_uri(uri)
mlflow.set_registry_uri(uri)
mlflow.set_experiment("Crimping Continuous Training")

client = MlflowClient()

champion_version = client.get_model_version_by_alias(
    MODEL_NAME, "champion"
)

model_uri = f"models:/{MODEL_NAME}/{champion_version.version}"

metadata = mlflow.models.get_model_info(model_uri)

loader = metadata.flavors["python_function"]["loader_module"]

if loader not in {"mlflow.sklearn", "mlflow.xgboost"}:
    raise ValueError("Unsupported model loader.")

champion = import_module(loader).load_model(model_uri)

# 5. Train challenger
candidate = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    n_jobs=2
)

def evaluate(model):
    pred = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, pred),
        "f1_macro": f1_score(y_test, pred, average="macro"),
        "defect_recall": recall_score(
            y_test != 0, pred != 0, zero_division=0
        )
    }

with mlflow.start_run(run_name="Automated Retraining"):

    candidate.fit(X_updated, y_updated)

    old = evaluate(champion)
    new = evaluate(candidate)

    mlflow.log_params(candidate.get_params())
    mlflow.log_param("new_samples", len(keep))
    mlflow.log_param("dataset_hash", data_hash)
    mlflow.log_param("champion_version", champion_version.version)

    mlflow.log_metrics({
        **{f"champion_{k}": v for k, v in old.items()},
        **{f"candidate_{k}": v for k, v in new.items()}
    })

    info = mlflow.xgboost.log_model(
        candidate,
        name="retrained_model",
        signature=infer_signature(
            X_test, candidate.predict(X_test)
        )
    )

    # 6. Validation gate
    if (
        new["f1_macro"] > old["f1_macro"]
        and new["defect_recall"] >= old["defect_recall"]
    ):
        version = mlflow.register_model(
            info.model_uri, MODEL_NAME
        )

        client.set_registered_model_alias(
            MODEL_NAME,
            "challenger",
            version.version
        )

        print("New challenger registered:", version.version)

    else:
        print("Candidate rejected. Champion unchanged.")

    print("Champion:", old)
    print("Candidate:", new)

STATE.write_text(data_hash)