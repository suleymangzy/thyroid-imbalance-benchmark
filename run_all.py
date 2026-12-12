"""Run the allhypo resampling experiment; use --quick only for a smoke run."""

import os
import subprocess
import sys

# Hash randomization is initialized before imports; restart once if necessary.
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "42":
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = "42"
    raise SystemExit(subprocess.call([sys.executable] + sys.argv, env=environment))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import hashlib
import itertools
import json
import platform
import random
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data_prep import FoldPreprocessor, SEED, load_dataset, save_dataset_summary
from src.evaluation import bootstrap_metrics, metrics, paired_bootstrap_p, select_threshold, stratified_indices
from src.figures import save_figures
from src.leakage_experiment import run_leakage_experiment
from src.models import MODELS, make_model, parameter_grid
from src.resampling import METHODS, resample
from src.synthetic_audit import audit

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"


def environment_info(quick: bool) -> dict:
    distributions = sorted(
        ({"name": d.metadata["Name"], "version": d.version} for d in metadata.distributions()
         if d.metadata["Name"]), key=lambda item: (item["name"].lower(), item["version"]),
    )
    return {
        "python": sys.version, "python_executable": sys.executable, "os": platform.platform(),
        "machine": platform.machine(), "cpu": platform.processor(), "cpu_count": os.cpu_count(),
        "seed": SEED, "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "quick": quick, "cv_folds": 2 if quick else 5,
        "bootstrap_replicates": 100 if quick else 1000,
        "ctgan_epochs": 2 if quick else 300, "thread_count": 1,
        "libraries": distributions,
    }


def audit_rows(prep, real, y, synthetic, context, ks_rows, audit_summaries, dcr_rows):
    if synthetic.empty:
        return
    decoded = prep.restore(synthetic)
    ks, summary, dcr = audit(real, real.iloc[np.flatnonzero(y == 1)], decoded, context)
    ks_rows.extend(ks)
    audit_summaries.extend(summary)
    dcr_rows.extend(dcr)


def main(quick: bool) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    data_paths = [ROOT / "data" / "allhypo.data", ROOT / "data" / "allhypo.test"]
    for path in data_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Yerel veri dosyası bulunamadı: {path}")
    for directory in (TABLES, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    environment = environment_info(quick)
    environment["data_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in data_paths
    }
    (ROOT / "results" / "environment_info.json").write_text(
        json.dumps(environment, indent=2, ensure_ascii=False), encoding="utf-8")
    x, y = load_dataset(ROOT / "data" / "allhypo.data")
    if len(y) != 2800:
        raise ValueError(f"Geliştirme verisinde 2800 kayıt bekleniyor, {len(y)} bulundu.")
    folds = 2 if quick else 5
    bootstrap_count = 100 if quick else 1000
    epochs = 2 if quick else 300
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    grids = {model: parameter_grid(model, quick) for model in MODELS}
    # Each candidate stores the predictions of the models fitted on its individual folds.
    oof = {(model, method, i): np.full(len(y), np.nan)
           for method in METHODS for model in MODELS for i in range(len(grids[model]))}
    fold_scores = {key: [] for key in oof}
    added_counts = {method: [] for method in METHODS}
    ks_rows, audit_summaries, dcr_rows = [], [], []

    for fold, (train, validation) in enumerate(cv.split(x, y), start=1):
        print(f"CV fold {fold}/{folds}", flush=True)
        x_train, y_train = x.iloc[train].reset_index(drop=True), y[train]
        prep = FoldPreprocessor().fit(x_train)
        prepared = prep.prepare(x_train)
        validation_matrix = prep.transform(x.iloc[validation])
        for method in METHODS:
            print(f"  {method}", flush=True)
            sampled, labels, synthetic = resample(method, prepared, y_train, prep, epochs)
            added_counts[method].append((len(sampled) - len(prepared), len(synthetic)))
            audit_rows(prep, x_train, y_train, synthetic, {"scope": "cv", "fold": fold, "method": method},
                       ks_rows, audit_summaries, dcr_rows)
            training_matrix = prep.transform_prepared(sampled)
            for model in MODELS:
                for i, params in enumerate(grids[model]):
                    estimator = make_model(model, params)
                    estimator.fit(training_matrix, labels)
                    probabilities = estimator.predict_proba(validation_matrix)[:, 1]
                    key = (model, method, i)
                    oof[key][validation] = probabilities
                    fold_scores[key].append(metrics(y[validation], probabilities, 0.5))

    # Hyperparameters and thresholds are finalized before loading independent test data.
    selections = {}
    tuning_rows, candidate_fold_rows, validation_rows, oof_rows = [], [], [], []
    cv_indices = stratified_indices(y, bootstrap_count)
    for method in METHODS:
        for model in MODELS:
            ranked = []
            for i, params in enumerate(grids[model]):
                key = (model, method, i)
                scores = fold_scores[key]
                rank = tuple(float(np.mean([score[name] for score in scores]))
                             for name in ("pr_auc", "recall", "f1"))
                tuning_rows.append({"model": model, "method": method, "candidate": i,
                                    "parameters": json.dumps(params), "mean_fold_pr_auc": rank[0],
                                    "mean_fold_recall_at_0_5": rank[1], "mean_fold_f1_at_0_5": rank[2]})
                candidate_fold_rows.extend({"model": model, "method": method, "candidate": i,
                                            "fold": fold, **score}
                                           for fold, score in enumerate(scores, start=1))
                ranked.append((rank, -i, i))
            best = max(ranked)[2]
            probabilities = oof[(model, method, best)]
            if not np.isfinite(probabilities).all():
                raise RuntimeError(f"Eksik OOF tahmini: {model}, {method}")
            threshold = select_threshold(y, probabilities)
            vals = metrics(y, probabilities, threshold)
            default = metrics(y, probabilities, 0.5)
            ci, _ = bootstrap_metrics(y, probabilities, threshold, cv_indices)
            added = float(np.mean([item[0] for item in added_counts[method]]))
            synthetic_count = float(np.mean([item[1] for item in added_counts[method]]))
            row = {"model": model, "method": method, "parameters": json.dumps(grids[model][best]),
                   "threshold": threshold, "mean_added_records": added, "mean_synthetic_records": synthetic_count,
                   **vals, **{f"{name}_at_0_5": value for name, value in default.items()},
                   **{f"{name}_ci_{side}": bound for name, bounds in ci.items()
                      for side, bound in zip(("low", "high"), bounds)}}
            validation_rows.append(row)
            selections[(model, method)] = {"params": grids[model][best], "threshold": threshold}
            oof_rows.extend({"record_index": index, "model": model, "method": method,
                             "target": int(y[index]), "probability": float(probability)}
                            for index, probability in enumerate(probabilities))

    validation = pd.DataFrame(validation_rows)
    # Cross-method tie breaks use recall/F1 at the OOF-selected threshold.
    ranking = validation.sort_values(["pr_auc", "recall", "f1", "mean_synthetic_records", "model", "method"],
                                     ascending=[False, False, False, True, True, True], kind="stable")
    selected_by_method = {method: ranking[ranking["method"] == method].iloc[0]["model"] for method in METHODS}
    overall = ranking.iloc[0]
    pd.DataFrame(tuning_rows).to_csv(TABLES / "hyperparameter_search.csv", index=False)
    pd.DataFrame(candidate_fold_rows).to_csv(TABLES / "candidate_fold_metrics.csv", index=False)
    validation.to_csv(TABLES / "validation_metrics.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(TABLES / "oof_predictions.csv", index=False)
    (TABLES / "model_selection.json").write_text(json.dumps({
        "overall": {"model": overall["model"], "method": overall["method"],
                    "parameters": json.loads(overall["parameters"]), "threshold": overall["threshold"]},
        "best_model_by_method": selected_by_method,
        "selection_note": "OOF AP; ties: OOF recall, F1, fewer synthetic records",
    }, indent=2), encoding="utf-8")
    run_leakage_experiment(x, y).to_csv(TABLES / "leakage_comparison.csv", index=False)

    print("Selections locked; evaluating held-out test data.", flush=True)
    x_test, y_test = load_dataset(ROOT / "data" / "allhypo.test")
    if len(y_test) != 972:
        raise ValueError(f"Bağımsız test verisinde 972 kayıt bekleniyor, {len(y_test)} bulundu.")
    save_dataset_summary({"development": (x, y), "test": (x_test, y_test)}, TABLES / "dataset_summary.csv")
    prep = FoldPreprocessor().fit(x)
    prepared = prep.prepare(x)
    test_matrix = prep.transform(x_test)
    test_indices = stratified_indices(y_test, bootstrap_count)
    test_rows, test_prediction_rows, bootstrap_ap, predictions = [], [], {}, {}
    for method in METHODS:
        print(f"Final training: {method}", flush=True)
        sampled, labels, synthetic = resample(method, prepared, y, prep, epochs)
        audit_rows(prep, x, y, synthetic, {"scope": "full_train", "fold": 0, "method": method},
                   ks_rows, audit_summaries, dcr_rows)
        matrix = prep.transform_prepared(sampled)
        for model in MODELS:
            selected = selections[(model, method)]
            estimator = make_model(model, selected["params"])
            estimator.fit(matrix, labels)
            probabilities = estimator.predict_proba(test_matrix)[:, 1]
            predictions[(model, method)] = probabilities
            threshold = selected["threshold"]
            values = metrics(y_test, probabilities, threshold)
            default = metrics(y_test, probabilities, 0.5)
            ci, bootstrap_ap[(model, method)] = bootstrap_metrics(y_test, probabilities, threshold, test_indices)
            test_rows.append({"model": model, "method": method, "parameters": json.dumps(selected["params"]),
                              "threshold": threshold, "added_records": len(sampled) - len(prepared),
                              "synthetic_records": len(synthetic), **values,
                              **{f"{name}_at_0_5": value for name, value in default.items()},
                              **{f"{name}_ci_{side}": bound for name, bounds in ci.items()
                                 for side, bound in zip(("low", "high"), bounds)}})
            test_prediction_rows.extend({"record_index": index, "model": model, "method": method,
                                         "target": int(y_test[index]), "probability": float(probability)}
                                        for index, probability in enumerate(probabilities))
    pd.DataFrame(test_rows).to_csv(TABLES / "test_metrics.csv", index=False)
    pd.DataFrame(test_prediction_rows).to_csv(TABLES / "test_predictions.csv", index=False)
    comparisons = []
    test_frame = pd.DataFrame(test_rows).set_index(["model", "method"])
    for model in MODELS:
        model_rows = []
        for first, second in itertools.combinations(METHODS, 2):
            differences = bootstrap_ap[(model, first)] - bootstrap_ap[(model, second)]
            lower, upper = np.percentile(differences, [2.5, 97.5])
            model_rows.append({"model": model, "method_a": first, "method_b": second,
                               "pr_auc_difference": test_frame.loc[(model, first), "pr_auc"] - test_frame.loc[(model, second), "pr_auc"],
                               "difference_ci_low": lower, "difference_ci_high": upper,
                               "p_value": paired_bootstrap_p(bootstrap_ap[(model, first)], bootstrap_ap[(model, second)])})
        # Holm adjustment across the six within-model comparisons.
        order = sorted(range(len(model_rows)), key=lambda index: model_rows[index]["p_value"])
        previous = 0.0
        for rank, index in enumerate(order):
            previous = max(previous, min(1.0, (len(order) - rank) * model_rows[index]["p_value"]))
            model_rows[index]["p_holm_within_model"] = previous
        comparisons.extend(model_rows)
    pd.DataFrame(comparisons).to_csv(TABLES / "paired_bootstrap_comparisons.csv", index=False)
    pd.DataFrame(ks_rows).to_csv(TABLES / "synthetic_ks.csv", index=False)
    pd.DataFrame(audit_summaries).to_csv(TABLES / "synthetic_audit_summary.csv", index=False)
    pd.DataFrame(dcr_rows).to_csv(TABLES / "synthetic_dcr.csv", index=False)
    save_figures(TABLES, FIGURES, y_test, predictions, selected_by_method, overall["model"])
    print(f"Results written to {ROOT / 'results'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="2 folds, one candidate, 2 CTGAN epochs, 100 bootstraps")
    args = parser.parse_args()
    try:
        main(args.quick)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    except Exception as exc:
        print(f"Deney başarısız: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1) from exc
