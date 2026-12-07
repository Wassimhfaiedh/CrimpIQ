"""Evaluate the latest uploaded batch against available ground truth."""
import numpy as np


def evaluate_performance(actuals, predictions):
    if len(actuals) != len(predictions):
        raise ValueError("Ground truth and prediction lengths differ")
    pairs = [(int(a), int(p)) for a, p in zip(actuals, predictions) if a is not None]
    n = len(pairs)
    result = dict(status="evaluated" if n else "not_evaluated",
                  labeled_count=n, nok_support=0,
                  label_coverage_percent=100*n/len(actuals) if len(actuals) else None,
                  accuracy_percent=None, f1_macro_percent=None, nok_recall_percent=None)
    if not n:
        return result
    y, pred = np.asarray(pairs).T
    if not np.isin(y, [0, 1, 2]).all() or not np.isin(pred, [0, 1, 2]).all():
        raise ValueError("Unexpected class ID")
    result["accuracy_percent"] = float(100*np.mean(y == pred))
    # Require all three true classes for comparable macro F1.
    if all(np.any(y == c) for c in (0, 1, 2)):
        scores = []
        for c in (0, 1, 2):
            tp = int(np.sum((y == c) & (pred == c)))
            scores.append(2*tp/(int(np.sum(y == c)) + int(np.sum(pred == c))))
        result["f1_macro_percent"] = float(100*np.mean(scores))
    nok = y != 0
    result["nok_support"] = int(np.sum(nok))
    if result["nok_support"]:
        result["nok_recall_percent"] = float(100*np.mean(pred[nok] != 0))
    return result
