import numpy as np
import pywt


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
