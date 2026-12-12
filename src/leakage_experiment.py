"""Deliberately leaked oversampling experiment using development data only."""

from typing import List
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split

from src.data_prep import FoldPreprocessor, SEED, load_dataset
from src.evaluation import metrics
from src.models import make_model


def run_leakage_experiment(x: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Compare train-only ROS with ROS-before-split; never touch official test data."""
    ids = np.arange(len(y))
    train_ids, valid_ids = train_test_split(ids, test_size=0.25, stratify=y, random_state=SEED)
    rows: List[dict] = []
    for scenario in ("clean_train_only_ros", "leaked_ros_before_split"):
        if scenario == "clean_train_only_ros":
            tr, va = train_ids, valid_ids
            duplicated_ids, _ = RandomOverSampler(random_state=SEED).fit_resample(tr.reshape(-1, 1), y[tr])
            tr = duplicated_ids.ravel()
            # Fit on original unique training rows, not their ROS-weighted duplicates.
            prep = FoldPreprocessor().fit(x.iloc[train_ids])
        else:
            oversampled, labels = RandomOverSampler(random_state=SEED).fit_resample(ids.reshape(-1, 1), y)
            tr, va = train_test_split(oversampled.ravel(), test_size=0.25, stratify=labels, random_state=SEED)
            prep = FoldPreprocessor().fit(x.iloc[tr])
        model = make_model("LogisticRegression", {"C": 1.0})
        model.fit(prep.transform(x.iloc[tr]), y[tr])
        scores = metrics(y[va], model.predict_proba(prep.transform(x.iloc[va]))[:, 1], 0.5)
        rows.append({"scenario": scenario, "train_rows": len(tr), "validation_rows": len(va),
                     "shared_source_records": len(set(tr).intersection(va)),
                     "pr_auc": scores["pr_auc"], "roc_auc": scores["roc_auc"],
                     "note": "development-only; test data not used"})
    difference = {key: rows[1][key] - rows[0][key] for key in ("pr_auc", "roc_auc")}
    rows.append({"scenario": "leaked_minus_clean", **difference,
                 "note": "validation distribution also changes; not a pure duplicate-only effect"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    try:
        features, target = load_dataset(root / "data" / "allhypo.data")
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    if len(target) != 2800:
        raise SystemExit(f"Geliştirme verisinde 2800 kayıt bekleniyor, {len(target)} bulundu.")
    destination = root / "results" / "tables" / "leakage_comparison.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    run_leakage_experiment(features, target).to_csv(destination, index=False)
    print(f"Sonuç kaydedildi: {destination}")
