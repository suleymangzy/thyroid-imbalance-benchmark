"""Dataset loading and training-only preprocessing."""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
NUMERIC = ["age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG"]
FEATURES = [
    "age", "sex", "on_thyroxine", "query_on_thyroxine",
    "on_antithyroid_medication", "sick", "pregnant", "thyroid_surgery",
    "I131_treatment", "query_hypothyroid", "query_hyperthyroid", "lithium",
    "goitre", "tumor", "hypopituitary", "psych", "TSH_measured", "TSH",
    "T3_measured", "T3", "TT4_measured", "TT4", "T4U_measured", "T4U",
    "FTI_measured", "FTI", "TBG_measured", "TBG", "referral_source",
]
LABELS = {
    "negative": 0, "compensated hypothyroid": 1,
    "primary hypothyroid": 1, "secondary hypothyroid": 1,
}


def load_dataset(path: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Yerel veri dosyası bulunamadı: {path}")
    frame = pd.read_csv(path, header=None, na_values="?", dtype=str)
    if frame.shape[1] != len(FEATURES) + 1:
        raise ValueError(f"{path}: 30 sütun bekleniyordu, {frame.shape[1]} bulundu.")
    frame.columns = FEATURES + ["target"]
    labels = frame.pop("target").str.replace(r"\.\|\d+\s*$", "", regex=True).str.strip()
    invalid = labels.isna() | ~labels.isin(LABELS)
    if invalid.any():
        raise ValueError(f"{path}: tanınmayan hedef etiketleri: {labels[invalid].unique()}")
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame, labels.map(LABELS).to_numpy(dtype=int)


def save_dataset_summary(datasets: Dict[str, Tuple[pd.DataFrame, np.ndarray]], path: Path) -> None:
    rows = []
    for name, (x, y) in datasets.items():
        rows.extend([
            {"dataset": name, "measure": "record_count", "feature": "", "value": len(y)},
            {"dataset": name, "measure": "class_count", "feature": "0", "value": int((y == 0).sum())},
            {"dataset": name, "measure": "class_count", "feature": "1", "value": int((y == 1).sum())},
            {"dataset": name, "measure": "class_ratio", "feature": "0", "value": float((y == 0).mean())},
            {"dataset": name, "measure": "class_ratio", "feature": "1", "value": float((y == 1).mean())},
        ])
        rows.extend({"dataset": name, "measure": "missing_fraction", "feature": col, "value": float(x[col].isna().mean())} for col in x.columns)
    pd.DataFrame(rows).to_csv(path, index=False)


class FoldPreprocessor:
    """Impute before mixed-type sampling; fit final encoding on real training data."""

    def fit(self, x: pd.DataFrame) -> "FoldPreprocessor":
        self.columns = [col for col in x if x[col].notna().any()]
        self.numeric = [col for col in self.columns if col in NUMERIC]
        self.categorical = [col for col in self.columns if col not in NUMERIC]
        self.missing_columns = [col for col in self.columns if x[col].isna().any()]
        self.indicators = [f"missing__{col}" for col in self.missing_columns]
        self.medians = x[self.numeric].median()
        self.modes = {col: str(x[col].mode().iloc[0]) for col in self.categorical}
        prepared = self.prepare(x)
        self.mixed_categorical = self.categorical + self.indicators
        self.encoder = ColumnTransformer([
            ("numeric", StandardScaler(), self.numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), self.mixed_categorical),
        ], sparse_threshold=0)
        self.encoder.fit(prepared)
        return self

    def prepare(self, x: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=x.index)
        for col in self.numeric:
            result[col] = x[col].fillna(self.medians[col]).astype(float)
        for col in self.categorical:
            result[col] = x[col].fillna(self.modes[col]).astype(str)
        for col, indicator in zip(self.missing_columns, self.indicators):
            result[indicator] = x[col].isna().map({True: "1", False: "0"})
        return result.reset_index(drop=True)

    def restore(self, prepared: pd.DataFrame) -> pd.DataFrame:
        result = prepared[self.numeric + self.categorical].copy()
        for col, indicator in zip(self.missing_columns, self.indicators):
            result.loc[prepared[indicator].astype(str) == "1", col] = np.nan
        for col in self.numeric:
            result[col] = pd.to_numeric(result[col], errors="raise")
        return result

    def transform_prepared(self, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.encoder.transform(x), dtype=float)

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        return self.transform_prepared(self.prepare(x))

    def categorical_indices(self, prepared: pd.DataFrame) -> List[int]:
        return [prepared.columns.get_loc(col) for col in self.mixed_categorical]
