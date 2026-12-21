"""Feature extraction matching the team's training scripts and notebooks."""

import numpy as np
import pywt

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
TARGET_ORDER = ["NORM", "MI", "STTC", "CD", "HYP"]


def rf_features(signal):
    # Training loader converts signals to float32 before this transformation.
    records = signal.astype(np.float32)[None, ...]
    coeffs = pywt.wavedec(records, wavelet="db4", level=4, mode="symmetric", axis=1)
    features = []
    for band in coeffs:
        features.extend(
            [
                np.mean(np.abs(band), axis=1),
                np.std(band, axis=1),
                np.sqrt(np.mean(band**2, axis=1)),
                np.sum(band**2, axis=1),
            ]
        )
    return np.concatenate(features, axis=1).astype(np.float32)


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


def dwt_transform(
    records: np.ndarray,
    normalize: bool = True,
    drop_a: bool = True,
    wavelet="db4",
    level=5,
    mode="periodization",
) -> np.ndarray:
    records = np.asarray(records, dtype=np.float64)
    if records.ndim != 3:
        raise ValueError(f"Expected (n, time, leads); got shape {records.shape}")
    records = np.nan_to_num(records, nan=0.0, posinf=0.0, neginf=0.0)

    if normalize:
        mu = records.mean(axis=1, keepdims=True)
        sd = records.std(axis=1, keepdims=True) + 1e-9
        records = (records - mu) / sd

    coeffs = pywt.wavedec(records, wavelet=wavelet, level=level, mode=mode, axis=1)

    parts = []
    start = 1 if drop_a else 0
    for d in coeffs[start:]:
        energy = np.sum(d**2, axis=1)
        std = np.std(d, axis=1)
        max_abs = np.max(np.abs(d), axis=1)
        mean_abs = np.mean(np.abs(d), axis=1)
        rms = np.sqrt(np.mean(d**2, axis=1))

        parts.append(np.stack([energy, std, max_abs, mean_abs, rms], axis=2))

    features = np.concatenate(parts, axis=2)

    return features.reshape(len(records), -1).astype(np.float32)
