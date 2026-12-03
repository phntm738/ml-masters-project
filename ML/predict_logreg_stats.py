"""Предсказание метки суперкласса для ЭКГ-записи"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from train_logreg_stats import BASE_DIR, LEADS, TARGET_ORDER, features_from_record
from utils import load_record


def predict_record(ecg_id, model_path, records_dir):
    artifact = joblib.load(model_path)
    if artifact["target_order"] != TARGET_ORDER or artifact["leads"] != LEADS:
        raise ValueError("Несовместимый порядок меток или отведений")
    record = load_record(ecg_id, record_dir=str(records_dir))
    features = features_from_record(record)
    if list(features) != artifact["feature_names"]:
        raise ValueError("Набор или порядок признаков отличается от обучения")
    X = pd.DataFrame([features], index=[ecg_id])
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Признаки содержат NaN или Inf")
    probabilities = artifact["pipeline"].predict_proba(X)[0]
    return pd.DataFrame(
        {
            "class": artifact["target_order"],
            "probability": probabilities,
            "prediction": (probabilities >= artifact["threshold"]).astype(int),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ecg_id", type=int)
    parser.add_argument(
        "--model", type=Path, default=BASE_DIR / "models" / "logreg_stats_v1.joblib"
    )
    parser.add_argument("--records-dir", type=Path, default=BASE_DIR / "records")
    args = parser.parse_args()
    print(
        predict_record(args.ecg_id, args.model, args.records_dir).to_string(index=False)
    )


if __name__ == "__main__":
    main()
