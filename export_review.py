"""Export aggregate threshold counts from locally trained models for the static demo."""
import json
from pathlib import Path

import joblib
import numpy as np

from train import load_data, split_data


def counts(scores, labels, threshold):
    levels = sorted({round(float(v), 6) for v in np.geomspace(.001, .999, 100)} | {threshold})
    rows = []
    for cutoff in levels:
        flagged = labels[scores >= cutoff]
        rows.append([cutoff, int(flagged.sum()), int(len(flagged) - flagged.sum())])
    return levels.index(threshold), rows


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    models = root / "models"
    metrics = json.loads((models / "metrics.json").read_text())
    if metrics.get("split") != "chronological 60/10/30":
        raise SystemExit("Run python train.py first to regenerate model files.")
    _, _, test = split_data(load_data())
    labels = test.Class.to_numpy()
    if len(labels) != 85443 or labels.sum() != 108:
        raise SystemExit("Unexpected dataset. Update the demo text before exporting.")
    features = test[joblib.load(models / "feature_cols.pkl")].copy()
    columns = ["Time", "Amount"]
    features[columns] = joblib.load(models / "scaler.pkl").transform(features[columns])
    scores = joblib.load(models / "model.pkl").predict_proba(features)[:, 1]
    idx, rows = counts(scores, labels, metrics["threshold_at_1pct_fpr"])
    (root / "docs" / "data.js").write_text(
        f"const baseline={idx}, results={json.dumps(rows)};\n")
