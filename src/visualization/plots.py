import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("Set2")


def _save_or_return(fig, save_path: str | None = None):
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Figure saved to %s", save_path)
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray | list[np.ndarray],
    labels: str | list[str] | None = None,
    save_path: str | None = None,
):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")

    if isinstance(y_scores, list):
        if labels is None:
            labels = [f"Model {i+1}" for i in range(len(y_scores))]
        for scores, label in zip(y_scores, labels or [], strict=False):
            fpr, tpr, _ = roc_curve(y_true, scores)
            auc_val = np.trapz(tpr, fpr)
            ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {auc_val:.4f})")
    else:
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        auc_val = np.trapz(tpr, fpr)
        label = labels if isinstance(labels, str) else "Model"
        ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {auc_val:.4f})")

    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_calibration_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray | list[np.ndarray],
    labels: str | list[str] | None = None,
    n_bins: int = 10,
    save_path: str | None = None,
):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly Calibrated")

    if isinstance(y_scores, list):
        if labels is None:
            labels = [f"Model {i+1}" for i in range(len(y_scores))]
        for scores, label in zip(y_scores, labels or [], strict=False):
            _plot_single_calibration(ax, y_true, scores, n_bins, label)
    else:
        label = labels if isinstance(labels, str) else "Model"
        _plot_single_calibration(ax, y_true, y_scores, n_bins, label)

    ax.set_xlabel("Mean Predicted Probability", fontsize=12)
    ax.set_ylabel("Observed Default Rate", fontsize=12)
    ax.set_title("Calibration Curve (Reliability Diagram)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def _plot_single_calibration(ax, y_true, y_score, n_bins, label):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    observed = np.zeros(n_bins)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_score >= bins[i]) & (y_score <= bins[i + 1])
        else:
            mask = (y_score >= bins[i]) & (y_score < bins[i + 1])
        if mask.sum() > 0:
            observed[i] = y_true[mask].mean()
    ax.plot(bin_centers, observed, "o-", lw=2, label=label, markersize=6)


def plot_ks_chart(
    y_true: np.ndarray,
    y_score: np.ndarray,
    save_path: str | None = None,
):
    fig, ax = plt.subplots(figsize=(8, 6))
    order = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[order]
    total_pos = y_true_sorted.sum()
    total_neg = (1 - y_true_sorted).sum()
    cum_pos = np.cumsum(y_true_sorted) / total_pos if total_pos > 0 else np.zeros_like(y_true_sorted)
    cum_neg = np.cumsum(1 - y_true_sorted) / total_neg if total_neg > 0 else np.zeros_like(y_true_sorted)
    ks = np.max(np.abs(cum_pos - cum_neg))
    ks_idx = np.argmax(np.abs(cum_pos - cum_neg))
    pct_pop = np.arange(1, len(y_true_sorted) + 1) / len(y_true_sorted)

    ax.plot(pct_pop, cum_pos, lw=2, label="Cumulative Defaults (Positive)")
    ax.plot(pct_pop, cum_neg, lw=2, label="Cumulative Non-Defaults (Negative)")
    ax.axvline(x=pct_pop[ks_idx], color="gray", linestyle="--", alpha=0.7)
    ax.axhline(y=cum_pos[ks_idx], color="gray", linestyle="--", alpha=0.7)
    ax.axhline(y=cum_neg[ks_idx], color="gray", linestyle="--", alpha=0.7)
    ax.annotate(
        f"KS = {ks:.4f}",
        xy=(pct_pop[ks_idx], (cum_pos[ks_idx] + cum_neg[ks_idx]) / 2),
        fontsize=12,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"),
    )

    ax.set_xlabel("Population Percentile", fontsize=12)
    ax.set_ylabel("Cumulative Share", fontsize=12)
    ax.set_title("Kolmogorov-Smirnov (KS) Chart", fontsize=14, fontweight="bold")
    ax.legend(loc="center right", fontsize=10)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_psi_chart(
    expected: np.ndarray,
    actual: np.ndarray,
    labels: str | list[str] | None = None,
    save_path: str | None = None,
):
    n_bins = 10
    fig, ax = plt.subplots(figsize=(10, 6))
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    if max_val - min_val < 1e-12:
        max_val = min_val + 1.0
    bins = np.linspace(min_val, max_val, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    expected_counts, _ = np.histogram(expected, bins=bins)
    actual_counts, _ = np.histogram(actual, bins=bins)
    expected_pct = expected_counts / len(expected) * 100
    actual_pct = actual_counts / len(actual) * 100

    x = np.arange(n_bins)
    width = 0.35
    ax.bar(x - width / 2, expected_pct, width, label="Expected (Test)", alpha=0.8)
    ax.bar(x + width / 2, actual_pct, width, label="Actual (OOT)", alpha=0.8)

    psi_val = _compute_psi(expected_pct / 100, actual_pct / 100)
    label_text = labels if isinstance(labels, str) else f"PSI = {psi_val:.4f}"
    ax.set_title(
        f"Population Stability Index (PSI) — {label_text}" if not isinstance(labels, str) else f"Population Stability Index — {label_text}",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Score Bin", fontsize=12)
    ax.set_ylabel("Proportion (%)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{bin_centers[i]:.2f}" for i in range(n_bins)], rotation=45)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def _compute_psi(expected_pct: np.ndarray, actual_pct: np.ndarray) -> float:
    expected_pct = np.clip(expected_pct, 1e-6, None)
    actual_pct = np.clip(actual_pct, 1e-6, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def plot_feature_importance(
    importance_df: pd.DataFrame,
    title: str = "Feature Importance",
    save_path: str | None = None,
):
    fig, ax = plt.subplots(figsize=(10, max(6, len(importance_df) * 0.3 + 2)))

    feat_cols = [c for c in ["feature", "name", "Feature", "Name"] if c in importance_df.columns]
    imp_cols = [c for c in ["importance", "value", "Importance", "Value"] if c in importance_df.columns]
    if not feat_cols or not imp_cols:
        logger.warning("No feature/importance columns found; skipping plot")
        return None
    feat_col = feat_cols[0]
    imp_col = imp_cols[0]

    plot_df = importance_df.sort_values(imp_col, ascending=True).tail(20)
    ax.barh(plot_df[feat_col], plot_df[imp_col])
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_shap_summary(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    feature_names: list[str] | None = None,
    save_path: str | None = None,
):
    if feature_names is None:
        feature_names = list(X.columns)
    fig, ax = plt.subplots(figsize=(12, max(6, len(feature_names) * 0.35 + 2)))
    n_features = len(feature_names)
    n_top = min(n_features, 20)
    top_indices = np.argsort(np.abs(shap_values).mean(axis=0))[-n_top:][::-1]
    top_names = [feature_names[i] for i in top_indices]

    for idx, feat_idx in enumerate(top_indices):
        vals = shap_values[:, feat_idx]
        x_vals = X.iloc[:, feat_idx].values
        color_val = (x_vals - x_vals.mean()) / x_vals.std() if x_vals.std() > 0 else np.zeros_like(x_vals)
        ax.scatter(
            vals,
            np.full_like(vals, idx),
            c=color_val,
            cmap="RdBu",
            alpha=0.5,
            s=12,
            edgecolors="none",
        )

    ax.set_yticks(range(n_top))
    ax.set_yticklabels(top_names, fontsize=10)
    ax.axvline(x=0, color="gray", linestyle="-", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("SHAP Value (Impact on Model Output)", fontsize=12)
    ax.set_title("SHAP Summary Plot", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_lgd_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str | None = None,
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_t) | np.isnan(y_p))
    y_t, y_p = y_t[mask], y_p[mask]

    axes[0].hist(y_t, bins=50, alpha=0.6, label="Actual", color="steelblue", edgecolor="white")
    axes[0].hist(y_p, bins=50, alpha=0.6, label="Predicted", color="coral", edgecolor="white")
    axes[0].set_xlabel("LGD Rate", fontsize=12)
    axes[0].set_ylabel("Frequency", fontsize=12)
    axes[0].set_title("LGD Distribution: Actual vs Predicted", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10)

    axes[1].scatter(y_p, y_t, alpha=0.3, s=10, c="steelblue", edgecolors="none")
    axes[1].plot([0, 1], [0, 1], "r--", lw=1, label="Perfect Fit")
    axes[1].set_xlabel("Predicted LGD", fontsize=12)
    axes[1].set_ylabel("Actual LGD", fontsize=12)
    axes[1].set_title("LGD Predicted vs Actual", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].set_xlim([-0.02, 1.02])
    axes[1].set_ylim([-0.02, 1.02])
    axes[1].xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_ecl_summary(
    ecl_results: dict,
    save_path: str | None = None,
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    stage_labels = ["Stage 1\n(12-month)", "Stage 2\n(Lifetime)", "Stage 3\n(Default)"]
    stage_keys = ["stage1_ecl", "stage2_ecl", "stage3_ecl"]
    stage_values = [ecl_results.get(k, 0) for k in stage_keys]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]

    axes[0].bar(stage_labels, stage_values, color=colors, edgecolor="white", linewidth=1.5)
    axes[0].set_ylabel("ECL Amount", fontsize=12)
    axes[0].set_title("ECL by Stage", fontsize=14, fontweight="bold")
    for i, v in enumerate(stage_values):
        axes[0].text(i, v + max(stage_values) * 0.01, f"{v:,.0f}", ha="center", fontsize=10, fontweight="bold")

    total_ecl = ecl_results.get("total_ecl", ecl_results.get("total", sum(stage_values)))
    scenario_keys = [k for k in ecl_results if k.startswith("ecl_") and k not in ("ecl_stage1", "ecl_stage2", "ecl_stage3")]
    if not scenario_keys:
        scenario_keys = [k for k in ecl_results if k not in stage_keys and k != "total_ecl" and k != "total"]
    scenario_values = [ecl_results.get(k, 0) for k in scenario_keys]
    if scenario_values:
        axes[1].bar(scenario_keys, scenario_values, color="steelblue", edgecolor="white")
        axes[1].set_ylabel("ECL Amount", fontsize=12)
        axes[1].set_title("ECL by Scenario", fontsize=14, fontweight="bold")
        axes[1].tick_params(axis="x", rotation=45)
        for i, v in enumerate(scenario_values):
            axes[1].text(i, v + max(scenario_values) * 0.01, f"{v:,.0f}", ha="center", fontsize=9, fontweight="bold")
    else:
        axes[1].text(0.5, 0.5, "No scenario breakdown available", ha="center", va="center", transform=axes[1].transAxes, fontsize=12)
        axes[1].set_title("ECL by Scenario", fontsize=14, fontweight="bold")

    fig.suptitle(f"Total ECL: {total_ecl:,.2f}", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_staging_pie(
    stage_counts: dict | pd.Series,
    save_path: str | None = None,
):
    fig, ax = plt.subplots(figsize=(8, 8))
    if isinstance(stage_counts, pd.Series):
        labels = [f"Stage {i}" if str(i).isdigit() else str(i) for i in stage_counts.index]
        values = stage_counts.values
    else:
        labels = list(stage_counts.keys())
        values = list(stage_counts.values())

    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors[:len(labels)],
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 12},
    )
    for autotext in autotexts:
        autotext.set_fontweight("bold")
        autotext.set_color("white")

    ax.set_title("Staging Composition", fontsize=14, fontweight="bold", pad=20)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_ecl_movement(
    movement_df: pd.DataFrame,
    save_path: str | None = None,
):
    fig, ax = plt.subplots(figsize=(12, 6))
    required = {"from_stage", "to_stage", "ecl_change"}
    if not required.issubset(movement_df.columns):
        has_from = "from_stage" in movement_df.columns
        has_to = "to_stage" in movement_df.columns
        has_val = any(c in movement_df.columns for c in ["ecl_change", "value", "amount", "ecl_movement"])
        if not (has_from and has_to and has_val):
            alt = movement_df.copy()
            if "from" in alt.columns and "to" in alt.columns:
                alt.columns = ["from_stage" if c == "from" else "to_stage" if c == "to" else c for c in alt.columns]
            val_col = next((c for c in ["ecl_change", "value", "amount", "ecl_movement"] if c in alt.columns), None)
            if val_col and "from_stage" in alt.columns and "to_stage" in alt.columns:
                movement_df = alt.rename(columns={val_col: "ecl_change"})

    pivot = movement_df.pivot_table(
        index="from_stage", columns="to_stage", values="ecl_change", aggfunc="sum", fill_value=0
    )
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="RdBu_r", center=0, ax=ax, linewidths=1, cbar_kws={"label": "ECL Movement"})
    ax.set_xlabel("To Stage", fontsize=12)
    ax.set_ylabel("From Stage", fontsize=12)
    ax.set_title("ECL Movement / Transition Bridge", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save_or_return(fig, save_path)
