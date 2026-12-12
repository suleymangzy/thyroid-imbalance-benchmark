"""Publication-oriented visualizations from actual experiment outputs."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from src.models import MODELS
from src.resampling import METHODS

COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")


def save_figures(tables: Path, figures: Path, y_test: np.ndarray,
                 predictions: dict, selected_by_method: dict, overall_model: str) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 120, "savefig.dpi": 300})
    cv = pd.read_csv(tables / "validation_metrics.csv")
    test = pd.read_csv(tables / "test_metrics.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    positions = np.arange(len(MODELS))
    for ax, frame, title in zip(axes, (cv, test), ("Development OOF", "Independent test")):
        for i, method in enumerate(METHODS):
            part = frame.set_index(["model", "method"])
            y = np.array([part.loc[(model, method), "pr_auc"] for model in MODELS])
            lo = np.array([part.loc[(model, method), "pr_auc_ci_low"] for model in MODELS])
            hi = np.array([part.loc[(model, method), "pr_auc_ci_high"] for model in MODELS])
            # Percentile CI need not contain the observed statistic.
            ax.bar(positions + (i - 1.5) * 0.2, y, 0.2, color=COLORS[i], label=method)
            for x_pos, lower, upper in zip(positions + (i - 1.5) * 0.2, lo, hi):
                ax.plot([x_pos, x_pos], [lower, upper], color="black", linewidth=0.8)
                ax.plot([x_pos - 0.025, x_pos + 0.025], [lower, lower], color="black", linewidth=0.8)
                ax.plot([x_pos - 0.025, x_pos + 0.025], [upper, upper], color="black", linewidth=0.8)
        ax.set_ylabel("Average precision")
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
    axes[-1].set_xticks(positions, MODELS)
    axes[0].legend(ncol=4, frameon=False, loc="upper center")
    fig.savefig(figures / "pr_auc_comparison.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for method, color in zip(METHODS, COLORS):
        model = selected_by_method[method]
        prob = predictions[(model, method)]
        precision, recall, _ = precision_recall_curve(y_test, prob)
        axes[0].plot(recall, precision, color=color, label=f"{method}: {model}")
        observed, predicted = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
        axes[1].plot(predicted, observed, marker="o", markersize=3, color=color, label=method)
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Independent test precision–recall")
    axes[1].plot([0, 1], [0, 1], "--", color="0.5")
    axes[1].set(xlabel="Mean predicted probability", ylabel="Observed fraction",
                title="Independent test calibration")
    axes[0].legend(fontsize=7, frameon=False)
    fig.savefig(figures / "pr_and_calibration.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    part = test[test["model"] == overall_model].set_index("method")
    for i, method in enumerate(METHODS):
        ax.scatter(part.loc[method, "recall"], part.loc[method, "precision"],
                   color=COLORS[i], label=method, s=45)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.02), ylim=(0, 1.02),
           title=f"Locked OOF thresholds: {overall_model}")
    ax.legend(frameon=False)
    fig.savefig(figures / "recall_precision_tradeoff.png")
    plt.close(fig)

    distances = pd.read_csv(tables / "synthetic_dcr.csv")
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for method, color in (("SMOTENC", COLORS[2]), ("CTGAN", COLORS[3])):
        values = distances.loc[(distances["method"] == method) & (distances["scope"] == "full_train"), "dcr"]
        if not values.empty:
            ax.hist(values, bins=40, density=True, histtype="step", linewidth=1.5, color=color, label=method)
    ax.set(xlabel="Nearest-record distance (encoded RMS)", ylabel="Density",
           title="Synthetic-to-training DCR")
    ax.legend(frameon=False)
    fig.savefig(figures / "synthetic_dcr.png")
    plt.close(fig)
