"""Training-only resampling of imputed mixed-type records."""

import random
from typing import Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTENC

from src.data_prep import FoldPreprocessor, SEED

METHODS = ("Original", "ROS", "SMOTENC", "CTGAN")


def resample(
    method: str, x: pd.DataFrame, y: np.ndarray, prep: FoldPreprocessor,
    ctgan_epochs: int = 300,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Return resampled data, labels and added synthetic rows (not ROS copies)."""
    counts = np.bincount(y, minlength=2)
    if counts[1] == 0 or counts[1] > counts[0]:
        raise ValueError(f"Azınlık sınıfı 1 olarak bekleniyor; sınıf sayıları: {counts}")
    needed = int(counts[0] - counts[1])
    empty = x.iloc[:0].copy()
    if method == "Original" or needed == 0:
        return x.copy(), y.copy(), empty
    if method == "ROS":
        xr, yr = RandomOverSampler(random_state=SEED).fit_resample(x, y)
        return xr.reset_index(drop=True), np.asarray(yr), empty
    if method == "SMOTENC":
        if counts[1] < 6:
            raise ValueError("SMOTENC k_neighbors=5 için en az 6 azınlık kaydı gerekir.")
        sampler = SMOTENC(categorical_features=prep.categorical_indices(x), k_neighbors=5, random_state=SEED)
        xr, yr = sampler.fit_resample(x, y)
        xr = xr.reset_index(drop=True)
        return xr, np.asarray(yr), xr.iloc[len(x):].reset_index(drop=True)
    if method != "CTGAN":
        raise ValueError(f"Bilinmeyen dengeleme yöntemi: {method}")

    # CTGAN conditions probabilistically: filter the requested class explicitly.
    from ctgan import CTGAN
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    training = x.copy()
    training["__target__"] = pd.Series(y).astype(str).to_numpy()
    gan = CTGAN(epochs=ctgan_epochs, cuda=False, verbose=False)
    gan.fit(training, discrete_columns=prep.mixed_categorical + ["__target__"])
    accepted = []
    remaining = needed
    for _ in range(50):
        batch = gan.sample(max(remaining * 2, 500), condition_column="__target__", condition_value="1")
        batch = batch.loc[batch["__target__"].astype(str) == "1", x.columns]
        if not batch.empty:
            accepted.append(batch.iloc[:remaining])
            remaining -= min(remaining, len(batch))
        if remaining == 0:
            break
    if remaining:
        raise RuntimeError(f"CTGAN yeterli y=1 kaydı üretemedi; eksik: {remaining}")
    synthetic = pd.concat(accepted, ignore_index=True)
    for col in prep.numeric:
        synthetic[col] = pd.to_numeric(synthetic[col], errors="raise")
    for col in prep.mixed_categorical:
        synthetic[col] = synthetic[col].astype(str)
    xr = pd.concat([x, synthetic], ignore_index=True)
    yr = np.concatenate([y, np.ones(needed, dtype=int)])
    return xr, yr, synthetic
