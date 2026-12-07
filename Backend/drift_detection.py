"""Compare each new batch against the original training features."""
from functools import lru_cache
from pathlib import Path
import math
import os
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

FEATURES = [f'f{i}' for i in range(500)]
DRIFT_THRESHOLD = 0.5
MIN_BATCH_ROWS = 100  # Prototype guard against very small samples.
REFERENCE_PATH = Path(os.getenv('DRIFT_REFERENCE_PATH', str(Path(__file__).parent / 'data/train_dataset.csv')))

@lru_cache(maxsize=1)
def load_reference():
    reference = pd.read_csv(REFERENCE_PATH)[FEATURES].astype(float)
    if len(reference) < MIN_BATCH_ROWS or not np.isfinite(reference.to_numpy()).all():
        raise ValueError('Invalid reference data')
    return reference


def extract_result(data):
    for metric in data['metrics']:
        if metric['metric_name'].startswith('DriftedColumnsCount'):
            value = metric['value']
            share = float(value['share'])
            count = int(value['count'])
            if not math.isfinite(share) or not 0 <= share <= 1 or not 0 <= count <= len(FEATURES):
                raise ValueError('Invalid drift result')
            return {'drift_detected': share >= DRIFT_THRESHOLD,
                    'drift_percentage': share * 100, 'drifted_features': count}
    raise RuntimeError('DriftedColumnsCount metric not found')


def detect_drift(signals):
    if len(signals) < MIN_BATCH_ROWS:
        return None
    current = pd.DataFrame(signals, columns=FEATURES, dtype=float)
    if not np.isfinite(current.to_numpy()).all():
        raise ValueError('Invalid current data')
    snapshot = Report([DataDriftPreset(drift_share=DRIFT_THRESHOLD)]).run(
        reference_data=load_reference(), current_data=current)
    return extract_result(snapshot.dict())
