"""Descriptive synthetic-data fidelity, plausibility and nearest-record audit."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_prep import NUMERIC

# Broad screening limits, not diagnostic reference intervals.
LIMITS = {"age": (0, 120), "TSH": (0, 100), "T3": (0, 10),
          "TT4": (0, 400), "T4U": (0, 3), "FTI": (0, 400)}
NEAR_COPY_RMS = 0.05


def audit(real: pd.DataFrame, minority: pd.DataFrame, synthetic: pd.DataFrame,
          context: Dict) -> Tuple[list, list, list]:
    """Compare minority fidelity; calculate DCR against all real training records."""
    ks_rows, summary_rows, distance_rows = [], [], []
    numeric = [col for col in NUMERIC if col in synthetic and col in minority]
    for col in numeric:
        real_values = pd.to_numeric(minority[col], errors="raise").dropna()
        syn_values = pd.to_numeric(synthetic[col], errors="raise").dropna()
        if len(real_values) and len(syn_values):
            stat = ks_2samp(real_values, syn_values)
            ks_rows.append({**context, "feature": col, "real_n": len(real_values),
                            "synthetic_n": len(syn_values), "ks_statistic": stat.statistic,
                            "p_value": stat.pvalue})
    if numeric:
        left = minority[numeric].corr()
        right = synthetic[numeric].corr()
        difference = (left - right).abs().to_numpy()
        upper = difference[np.triu_indices(len(numeric), k=1)]
        valid = upper[np.isfinite(upper)]
        corr_diff = float(valid.mean()) if len(valid) else np.nan
    else:
        corr_diff = np.nan
    summary_rows.append({**context, "measure": "mean_absolute_correlation_difference", "value": corr_diff})
    for col, (low, high) in LIMITS.items():
        if col in synthetic:
            values = synthetic[col]
            observed = values.notna()
            invalid = observed & ((values < low) | (values > high))
            summary_rows.append({**context, "measure": f"invalid_range_{col}_fraction_all",
                                 "value": float(invalid.mean())})
            summary_rows.append({**context, "measure": f"observed_{col}_fraction",
                                 "value": float(observed.mean())})
    if {"sex", "pregnant"}.issubset(synthetic.columns):
        invalid = (synthetic["sex"] == "M") & (synthetic["pregnant"] == "t")
        summary_rows.append({**context, "measure": "male_pregnant_fraction_all", "value": float(invalid.mean())})
    for col in ("TSH", "T3", "TT4", "T4U", "FTI", "TBG"):
        flag = col + "_measured"
        if flag in synthetic:
            values = synthetic[col] if col in synthetic else pd.Series(np.nan, index=synthetic.index)
            invalid = ((synthetic[flag] == "f") & values.notna()) | ((synthetic[flag] == "t") & values.isna())
            summary_rows.append({**context, "measure": f"inconsistent_{col}_measurement_fraction_all",
                                 "value": float(invalid.mean())})

    cols = [col for col in real if col in synthetic and real[col].notna().any()]
    num = [col for col in cols if col in NUMERIC]
    cat = [col for col in cols if col not in NUMERIC]
    # Explicit indicators retain missingness distinctions even for fully observed training columns.
    def with_indicators(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[cols].copy()
        for col in cols:
            out["missing__" + col] = out[col].isna().astype(float)
        for col in cat:
            out[col] = out[col].fillna("__MISSING__").astype(str)
        return out

    indicators = ["missing__" + col for col in cols]
    transformer = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), num),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), cat),
        ("missing", "passthrough", indicators),
    ], sparse_threshold=0)
    real_transformed = transformer.fit_transform(with_indicators(real))
    syn_transformed = transformer.transform(with_indicators(synthetic))
    nearest = NearestNeighbors(n_neighbors=1, n_jobs=1).fit(real_transformed)
    distances = nearest.kneighbors(syn_transformed, return_distance=True)[0][:, 0]
    distances = distances / np.sqrt(real_transformed.shape[1])
    for measure, value in {
        "dcr_min": distances.min(), "dcr_median": np.median(distances),
        "dcr_exact_copy_fraction": np.mean(distances <= 1e-12),
        "dcr_near_copy_fraction": np.mean(distances <= NEAR_COPY_RMS),
        "dcr_near_copy_threshold": NEAR_COPY_RMS,
    }.items():
        summary_rows.append({**context, "measure": measure, "value": float(value)})
    distance_rows.extend({**context, "synthetic_index": i, "dcr": float(value)}
                         for i, value in enumerate(distances))
    return ks_rows, summary_rows, distance_rows
