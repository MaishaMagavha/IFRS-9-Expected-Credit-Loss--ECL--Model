import logging

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import (
    confusion_matrix as sk_confusion_matrix,
)
from sklearn.metrics import (
    mean_absolute_error as sk_mean_absolute_error,
)
from sklearn.metrics import (
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_t, y_s = _validate_binary_input(y_true, y_score)
    score = roc_auc_score(y_t, y_s)
    logger.debug("ROC AUC: %.4f", score)
    return score


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_t, y_s = _validate_binary_input(y_true, y_score)
    positive = y_s[y_t == 1]
    negative = y_s[y_t == 0]
    if len(positive) == 0 or len(negative) == 0:
        logger.warning("KS: only one class present, returning 0")
        return 0.0
    stat, _ = ks_2samp(positive, negative)
    logger.debug("KS statistic: %.4f", stat)
    return stat


def gini_coefficient(y_true: np.ndarray, y_score: np.ndarray) -> float:
    auc_val = roc_auc(y_true, y_score)
    gini = 2.0 * auc_val - 1.0
    logger.debug("Gini coefficient: %.4f", gini)
    return gini


def precision_recall_f1(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_t, y_s = _validate_binary_input(y_true, y_score)
    y_pred = (y_s >= threshold).astype(int)
    prec = precision_score(y_t, y_pred, zero_division=0)
    rec = recall_score(y_t, y_pred, zero_division=0)
    if prec + rec == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * prec * rec / (prec + rec)
    result = {"precision": prec, "recall": rec, "f1": f1}
    logger.debug("Precision/Recall/F1 @ %.2f: %.4f / %.4f / %.4f", threshold, prec, rec, f1)
    return result


def confusion_matrix(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> dict[str, int]:
    y_t, y_s = _validate_binary_input(y_true, y_score)
    y_pred = (y_s >= threshold).astype(int)
    tn, fp, fn, tp = sk_confusion_matrix(y_t, y_pred).ravel()
    result = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    logger.debug("Confusion matrix @ %.2f: TN=%d FP=%d FN=%d TP=%d", threshold, tn, fp, fn, tp)
    return result


def calibration_curve(
    y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10
) -> dict[str, np.ndarray]:
    y_t, y_s = _validate_binary_input(y_true, y_score)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0
    observed = np.zeros(n_bins)
    predicted = np.zeros(n_bins)
    counts = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (y_s >= bins[i]) & (y_s < bins[i + 1])
        if i == n_bins - 1:
            mask = (y_s >= bins[i]) & (y_s <= bins[i + 1])
        count = mask.sum()
        counts[i] = count
        if count > 0:
            predicted[i] = y_s[mask].mean()
            observed[i] = y_t[mask].mean()
        else:
            predicted[i] = bin_centers[i]
            observed[i] = 0.0

    result = {
        "bin_centers": bin_centers,
        "observed": observed,
        "predicted": predicted,
        "counts": counts,
    }
    logger.debug("Calibration curve computed with %d bins", n_bins)
    return result


def brier_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_t, y_s = _validate_binary_input(y_true, y_score)
    score = np.mean((y_s - y_t) ** 2)
    logger.debug("Brier score: %.6f", score)
    return score


def population_stability_index(
    expected: np.ndarray, actual: np.ndarray, n_bins: int = 10
) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("Expected and actual arrays must not be empty")
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    if max_val - min_val < 1e-12:
        return 0.0
    bins = np.linspace(min_val, max_val, n_bins + 1)
    expected_counts, _ = np.histogram(expected, bins=bins)
    actual_counts, _ = np.histogram(actual, bins=bins)
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)
    expected_pct = np.clip(expected_pct, 1e-6, None)
    actual_pct = np.clip(actual_pct, 1e-6, None)
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    logger.debug("PSI: %.4f", psi)
    return psi


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_t) | np.isnan(y_p))
    if mask.sum() == 0:
        raise ValueError("No valid pairs after removing NaN values")
    mae = sk_mean_absolute_error(y_t[mask], y_p[mask])
    logger.debug("MAE: %.4f", mae)
    return mae


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_t) | np.isnan(y_p))
    if mask.sum() == 0:
        raise ValueError("No valid pairs after removing NaN values")
    r2 = r2_score(y_t[mask], y_p[mask])
    logger.debug("R²: %.4f", r2)
    return r2


def all_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    model_type: str = "classifier",
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, float | dict | np.ndarray]:
    metrics: dict[str, float | dict | np.ndarray] = {}

    if model_type == "classifier":
        metrics["roc_auc"] = roc_auc(y_true, y_score)
        metrics["gini"] = gini_coefficient(y_true, y_score)
        metrics["ks"] = ks_statistic(y_true, y_score)
        metrics["brier_score"] = brier_score(y_true, y_score)
        metrics["precision_recall_f1"] = precision_recall_f1(y_true, y_score, threshold)
        metrics["confusion_matrix"] = confusion_matrix(y_true, y_score, threshold)
        calibration = calibration_curve(y_true, y_score, n_bins)
        for k, v in calibration.items():
            if isinstance(v, np.ndarray):
                metrics[f"calibration_{k}"] = v
            else:
                metrics[f"calibration_{k}"] = v
    elif model_type == "regression":
        metrics["mae"] = mean_absolute_error(y_true, y_score)
        metrics["r_squared"] = r_squared(y_true, y_score)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    logger.info("Computed all metrics for model_type=%s", model_type)
    return metrics


def metrics_summary(metrics_dict: dict) -> str:
    lines: list[str] = []
    for key, value in metrics_dict.items():
        if isinstance(value, dict):
            sub = ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in value.items())
            lines.append(f"  {key}: {{{sub}}}")
        elif isinstance(value, np.floating | float):
            lines.append(f"  {key}: {value:.6f}")
        elif isinstance(value, np.ndarray):
            arr_str = f"array(shape={value.shape})"
            lines.append(f"  {key}: {arr_str}")
        else:
            lines.append(f"  {key}: {value}")
    return "\n".join(lines)


def _validate_binary_input(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_t = np.asarray(y_true, dtype=float)
    y_s = np.asarray(y_score, dtype=float)
    if y_t.shape != y_s.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_score {y_s.shape}")
    if len(y_t) == 0:
        raise ValueError("Empty input arrays")
    mask = ~(np.isnan(y_t) | np.isnan(y_s))
    y_t = y_t[mask]
    y_s = y_s[mask]
    if len(np.unique(y_t)) < 2:
        logger.warning("Only one class present in y_true")
    return y_t, y_s
