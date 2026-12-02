import hashlib
import json
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from datavase_shortcuts import DatasetType, read_database
from metrics import calculate_metrics
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from utils import load_record

BASE_DIR = Path(__file__).resolve().parent
RECORDS_DIR = BASE_DIR / "records"

TARGET_ORDER = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = [
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]


def extract_features(signal, fs):
    """15 статистических признаков для каждого отведения."""
    features = {}

    for column, lead in enumerate(LEADS):
        x = np.asarray(signal[:, column], dtype=np.float64)

        mean = np.mean(x)
        median = np.median(x)
        std = np.std(x, ddof=0)

        p05, q25, q75, p95 = np.percentile(x, [5, 25, 75, 95])
        speed = np.diff(x) * fs

        if std > 0:
            z = (x - mean) / std
            skewness = np.mean(z**3)
            excess_kurtosis = np.mean(z**4) - 3
        else:
            skewness = 0.0
            excess_kurtosis = 0.0

        lead_features = {
            "mean": mean,
            "median": median,
            "rms": np.sqrt(np.mean(x**2)),
            "min": np.min(x),
            "max": np.max(x),
            "std": std,
            "iqr": q75 - q25,
            "mad": np.median(np.abs(x - median)),
            "p05": p05,
            "p95": p95,
            "skewness": skewness,
            "excess_kurtosis": excess_kurtosis,
            "speed_mean_abs": np.mean(np.abs(speed)),
            "speed_rms": np.sqrt(np.mean(speed**2)),
            "speed_max_abs": np.max(np.abs(speed)),
        }

        for name, value in lead_features.items():
            features[f"{lead}_{name}"] = value

    return features


def features_from_record(record):
    """Валидация характеристик сигнала."""
    signal = record.p_signal
    if signal is None or signal.shape != (1000, 12):
        raise ValueError("ожидался сигнал формы (1000, 12)")
    if record.fs != 100:
        raise ValueError(f"неожиданная частота: {record.fs}")
    if list(record.sig_name) != LEADS:
        raise ValueError("неожиданный набор или порядок отведений")
    if list(record.units) != ["mV"] * 12:
        raise ValueError("ожидались единицы mV")
    if not np.isfinite(signal).all():
        raise ValueError("сигнал содержит NaN или Inf")
    return extract_features(signal, record.fs)


def prepare_features(split):
    """Загрузка меток, проверка сигналов и извлечение признаков."""
    df = read_database(DatasetType(split), db_dir=str(BASE_DIR / "databases"))

    if df.empty or not df["ecg_id"].is_unique:
        raise ValueError(f"{split}: пустая таблица или повторяющиеся ecg_id")

    valid_targets = df["target"].apply(
        lambda t: (
            isinstance(t, (list, np.ndarray))
            and len(t) == 5
            and all(value in (0, 1) for value in t)
            and sum(t) > 0
        )
    )
    if not valid_targets.all():
        raise ValueError(f"{split}: некорректные целевые векторы")

    rows = []

    for number, ecg_id in enumerate(df["ecg_id"], start=1):
        ecg_id = int(ecg_id)

        try:
            record = load_record(
                ecg_id,
                record_dir=str(RECORDS_DIR),
            )
            rows.append(features_from_record(record))

        except Exception as error:
            raise RuntimeError(f"{split}, ecg_id={ecg_id}: {error}") from error

        if number % 1000 == 0 or number == len(df):
            print(f"{split}: обработано {number}/{len(df)}", flush=True)

    X = pd.DataFrame(rows, index=df["ecg_id"].to_numpy())
    X.index.name = "ecg_id"
    Y = np.asarray(df["target"].tolist(), dtype=int)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(f"{split}: признаки содержат NaN или Inf")

    return X, Y


def main():
    X_train, Y_train = prepare_features("train")
    X_val, Y_val = prepare_features("val")

    if not X_train.columns.equals(X_val.columns):
        raise ValueError("Наборы признаков train и val различаются")
    if not X_train.index.intersection(X_val.index).empty:
        raise ValueError("Общие ecg_id в train и val")

    for name, Y in (("train", Y_train), ("val", Y_val)):
        if any(np.unique(Y[:, k]).size != 2 for k in range(5)):
            raise ValueError(f"{name}: не для всех меток есть оба класса")

    print("\nРазмер обучающей таблицы:", X_train.shape)
    print("Размер валидационной таблицы:", X_val.shape)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                OneVsRestClassifier(
                    LogisticRegression(
                        C=1.0,
                        class_weight=None,
                        solver="lbfgs",
                        max_iter=3000,
                    )
                ),
            ),
        ]
    )

    print("\nОбучение логистической регрессии...", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X_train, Y_train)

    probabilities = model.predict_proba(X_val)
    predictions = (probabilities >= 0.5).astype(int)

    # Общие метрики.
    metrics = calculate_metrics(
        y_true=Y_val,
        y_score=probabilities,
    )

    print("\nМетрики на валидационной выборке:")
    for key in ("macro_auroc", "macro_f1", "micro_f1"):
        print(f"{key}: {metrics[key]:.4f}")

    macro_ap = average_precision_score(Y_val, probabilities, average="macro")
    print(f"macro_ap: {macro_ap:.4f}")

    precision, recall, f1, support = precision_recall_fscore_support(
        Y_val,
        predictions,
        average=None,
        zero_division=0,
    )

    per_class = pd.DataFrame(
        {
            "class": TARGET_ORDER,
            "support": support,
            "ROC_AUC": [
                roc_auc_score(Y_val[:, k], probabilities[:, k]) for k in range(5)
            ],
            "AP": [
                average_precision_score(Y_val[:, k], probabilities[:, k])
                for k in range(5)
            ],
            "precision": precision,
            "recall": recall,
            "F1": f1,
        }
    )

    print("\nРезультаты по суперклассам:")
    print(per_class.round(4).to_string(index=False))

    # Сохранение обученного скейлера и классификатора.
    output = BASE_DIR / "results" / "logreg_stats_v1"
    output.mkdir(parents=True, exist_ok=True)
    models = BASE_DIR / "models"
    models.mkdir(exist_ok=True)
    metadata = {
        "target_order": TARGET_ORDER,
        "feature_names": X_train.columns.tolist(),
        "leads": LEADS,
        "sampling_rate": 100,
        "signal_shape": [1000, 12],
        "signal_units": "mV",
        "threshold": 0.5,
        "C": 1.0,
        "class_weight": None,
        "solver": "lbfgs",
        "max_iter": 3000,
        "train_records": len(X_train),
        "val_records": len(X_val),
        "versions": {
            name: version(name)
            for name in ("numpy", "pandas", "scikit-learn", "joblib", "wfdb")
        },
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "database_sha256": {
            split: hashlib.sha256(
                (BASE_DIR / "databases" / f"database_{split}.csv").read_bytes()
            ).hexdigest()
            for split in ("train", "val")
        },
    }
    model_path = models / "logreg_stats_v1.joblib"
    joblib.dump({"pipeline": model, **metadata}, model_path)
    restored = joblib.load(model_path)
    np.testing.assert_allclose(
        restored["pipeline"].predict_proba(X_val),
        probabilities,
        rtol=1e-12,
        atol=1e-12,
    )
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "validation_metrics.json").write_text(
        json.dumps({**metrics, "macro_ap": float(macro_ap)}, indent=2),
        encoding="utf-8",
    )
    per_class.to_csv(output / "validation_per_class.csv", index=False)
    print(f"\nМодель сохранена: {model_path}")
    print(f"Метрики и параметры: {output}")


if __name__ == "__main__":
    main()
