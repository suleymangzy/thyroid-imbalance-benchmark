"""Small model grids and deterministic estimators."""

from typing import Dict, List

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.data_prep import SEED

MODELS = ("LogisticRegression", "RandomForest", "XGBoost", "MLP")
GRIDS = {
    "LogisticRegression": {"C": [0.1, 1.0, 10.0]},
    "RandomForest": {"max_depth": [None, 8], "min_samples_leaf": [1, 3]},
    "XGBoost": {"max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
    "MLP": {"hidden_layer_sizes": [(32,), (64,)], "alpha": [0.0001, 0.01]},
}


def parameter_grid(name: str, quick: bool = False) -> List[Dict]:
    grid = list(ParameterGrid(GRIDS[name]))
    return grid[:1] if quick else grid


def make_model(name: str, params: Dict):
    if name == "LogisticRegression":
        return LogisticRegression(penalty="l2", max_iter=2000, random_state=SEED, **params)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1, **params)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=200, objective="binary:logistic", eval_metric="logloss",
                             random_state=SEED, n_jobs=1, tree_method="hist", **params)
    if name == "MLP":
        return MLPClassifier(max_iter=500, random_state=SEED, early_stopping=False, **params)
    raise ValueError(f"Bilinmeyen model: {name}")
