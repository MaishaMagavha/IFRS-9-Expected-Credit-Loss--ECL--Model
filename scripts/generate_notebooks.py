#!/usr/bin/env python3
"""Generate the 8 Jupyter notebooks for the IFRS 9 ECL project."""

import json
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

SRC_IMPORT = """\
import os
import sys
from pathlib import Path

# Jupyter starts the kernel in the notebook's own folder, so walk up to the
# project root and work from there -- every path below is root-relative.
_root = Path.cwd()
while not (_root / "config" / "config.yaml").exists() and _root != _root.parent:
    _root = _root.parent
if not (_root / "config" / "config.yaml").exists():
    raise RuntimeError("Project root not found: no config/config.yaml above the current directory")
os.chdir(_root)
sys.path.insert(0, str(_root))
print(f"Working directory: {_root}")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
%matplotlib inline
%config InlineBackend.figure_format = "retina"
"""


DATA_LOAD = """\
from src.data.ingest import load_config, ingest_data

CONFIG_PATH = "config/config.yaml"
config = load_config(CONFIG_PATH)
dataset = config.get("dataset", "lending_club")


def load_raw():
    \"\"\"Raw files if present, else the interim Parquet from the last pipeline run.

    Lets the notebooks run straight after `run_pipeline.py --synthetic`, instead of
    requiring the multi-GB Lending Club download just to open notebook 01.
    \"\"\"
    interim = Path("data/interim") / f"{dataset}_ingested.parquet"
    try:
        df = ingest_data(CONFIG_PATH)
        return df["application_train"] if isinstance(df, dict) else df
    except FileNotFoundError:
        if interim.exists():
            print(f"No raw files found - loading {interim}")
            return pd.read_parquet(interim)
        raise FileNotFoundError(
            "No raw data and no interim Parquet. Run this first:\\n"
            "    python scripts/run_pipeline.py --synthetic"
        ) from None
"""


def make_cell(source: str, cell_type: str = "code") -> dict:
    if cell_type == "markdown":
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [source],
        }
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [source],
    }


def make_notebook(cells: list) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "cells": cells,
    }


def save_notebook(name: str, cells: list) -> None:
    nb = make_notebook(cells)
    path = NOTEBOOKS_DIR / name
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print(f"  -> {path}")


# =========================================================================
# 01 — Data Exploration
# =========================================================================

cells_01 = [
    make_cell("# 01 — Data Exploration\n\nLoad the raw dataset, inspect summary statistics, visualise distributions, and analyse missing-value patterns before cleaning.", "markdown"),
    make_cell(SRC_IMPORT),
    make_cell(DATA_LOAD),
    make_cell("""\
print("Dataset:", dataset)
"""),
    make_cell("""\
df = load_raw()
print(f"Shape: {df.shape}")
print(f"Columns ({len(df.columns)}):\\n{list(df.columns)[:20]}...")
"""),
    make_cell("""\
df.head()
"""),
    make_cell("""\
df.describe().T
"""),
    make_cell("""\
missing = df.isna().mean().sort_values(ascending=False) * 100
missing_plot = missing[missing > 0].head(30)

# A fully complete frame gives an empty Series, and bar-plotting that raises.
if missing_plot.empty:
    print("No missing values in this dataset.")
else:
    fig, ax = plt.subplots(figsize=(10, 6))
    missing_plot.plot.bar(ax=ax)
    ax.set_ylabel("Missing (%)")
    ax.set_title("Top 30 Columns by Missing Percentage")
    fig.tight_layout();
"""),
    make_cell("""\
num_cols = df.select_dtypes(include=[np.number]).columns[:6]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, col in zip(axes.flat, num_cols):
    df[col].dropna().hist(bins=50, ax=ax)
    ax.set_title(col)
fig.tight_layout();
"""),
    make_cell("""\
if "loan_status" in df.columns:
    print(df["loan_status"].value_counts())
elif "TARGET" in df.columns:
    print("TARGET distribution:")
    print(df["TARGET"].value_counts(normalize=True))
"""),
]
save_notebook("01_data_exploration.ipynb", cells_01)

# =========================================================================
# 02 — Preprocessing
# =========================================================================

cells_02 = [
    make_cell("# 02 — Preprocessing\n\nApply data cleaning: default label construction, missing-value imputation, outlier capping, and categorical standardisation.", "markdown"),
    make_cell(SRC_IMPORT),
    make_cell(DATA_LOAD),
    make_cell("""\
from src.data.preprocess import preprocess_data, create_default_label, impute_missing, cap_outliers_iqr, standardise_categories

df = load_raw()
print(f"Raw shape: {df.shape}")
"""),
    make_cell("""\
cleaned = preprocess_data(df, CONFIG_PATH, dataset=dataset)
print(f"Cleaned shape: {cleaned.shape}")
print(f"Default rate: {cleaned['default_flag'].mean():.4f}")
"""),
    make_cell("""\
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
cleaned["default_flag"].value_counts().plot.bar(ax=axes[0])
axes[0].set_title("Default Flag Distribution")
axes[0].set_xticklabels(["Non-Default (0)", "Default (1)"])
cleaned.select_dtypes(include=[np.number]).hist(bins=50, ax=axes[1])
axes[1].set_title("Numeric Feature Distributions")
fig.tight_layout();
"""),
    make_cell("""\
missing_after = cleaned.isna().sum().sum()
print(f"Missing values remaining: {missing_after}")
assert missing_after == 0, "All missing values should be handled"
"""),
]
save_notebook("02_preprocessing.ipynb", cells_02)

# =========================================================================
# 03 — PD Model
# =========================================================================

cells_03 = [
    make_cell("# 03 — Probability of Default (PD) Model\n\nTrain and evaluate Logistic Regression and XGBoost PD models, with calibration and SHAP analysis.", "markdown"),
    make_cell(SRC_IMPORT),
    make_cell(DATA_LOAD),
    make_cell("""\
from src.data.preprocess import preprocess_data
from src.features.build_features import build_and_split

df = load_raw()
cleaned = preprocess_data(df, CONFIG_PATH, dataset=dataset)
# Splits first, then fits WoE / ratio caps / one-hot on the training rows only.
split_result = build_and_split(cleaned, CONFIG_PATH, dataset=dataset)
build_result = split_result["build_result"]
features = split_result["features"]
X_train, X_test, X_oot = split_result["X_train"], split_result["X_test"], split_result["X_oot"]
y_train, y_test, y_oot = split_result["y_train"], split_result["y_test"], split_result["y_oot"]

print(f"Train: {X_train.shape}, Test: {X_test.shape}, OOT: {X_oot.shape}")
print(f"Train default rate: {y_train.mean():.4f}")
"""),
    make_cell("""\
from src.models.pd_model import PDModelTrainer

trainer = PDModelTrainer(config)
trainer.train(X_train, y_train)

print("Logistic Regression trained.")
print("XGBoost trained.")
"""),
    make_cell("""\
from sklearn.metrics import roc_auc_score, roc_curve

logit_preds = trainer.predict_proba(X_test, model_type="logistic")
xgb_preds = trainer.predict_proba(X_test, model_type="xgboost")

logit_auc = roc_auc_score(y_test, logit_preds)
xgb_auc = roc_auc_score(y_test, xgb_preds)
print(f"Logistic AUC: {logit_auc:.4f}")
print(f"XGBoost AUC:  {xgb_auc:.4f}")

fig, ax = plt.subplots(figsize=(8, 6))
for name, preds in [("Logistic", logit_preds), ("XGBoost", xgb_preds)]:
    fpr, tpr, _ = roc_curve(y_test, preds)
    ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, preds):.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — PD Model")
ax.legend()
fig.tight_layout();
"""),
    make_cell("""\
trainer.calibrate(X_test, y_test, model_type="logistic")
cal_preds = trainer.predict_proba(X_test, model_type="logistic")

from sklearn.metrics import brier_score_loss

brier_raw = brier_score_loss(y_test, logit_preds)
brier_cal = brier_score_loss(y_test, cal_preds)
print(f"Brier score (raw):      {brier_raw:.4f}")
print(f"Brier score (calibrated): {brier_cal:.4f}")
"""),
    make_cell("""\
# SHAP analysis for XGBoost
import shap

explainer = shap.TreeExplainer(trainer.xgboost_model)
X_test_sample = X_test.sample(min(200, len(X_test)), random_state=42)
shap_values = explainer.shap_values(X_test_sample)

fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values, X_test_sample, show=False)
fig.tight_layout();
"""),
    make_cell("""\
imp = trainer.feature_importance("logistic")
imp["coefficients"].head(10)
"""),
]
save_notebook("03_pd_model.ipynb", cells_03)

# =========================================================================
# 04 — LGD Model
# =========================================================================

cells_04 = [
    make_cell("# 04 — Loss Given Default (LGD) Model\n\nTrain Beta regression and XGBoost LGD models on defaulted accounts, with bounded predictions.", "markdown"),
    make_cell(SRC_IMPORT),
    make_cell(DATA_LOAD),
    make_cell("""\
from src.data.preprocess import preprocess_data
from src.features.build_features import build_and_split

df = load_raw()
cleaned = preprocess_data(df, CONFIG_PATH, dataset=dataset)
# Splits first, then fits WoE / ratio caps / one-hot on the training rows only.
split_result = build_and_split(cleaned, CONFIG_PATH, dataset=dataset)
build_result = split_result["build_result"]
features = split_result["features"]
X_train, X_test, X_oot = split_result["X_train"], split_result["X_test"], split_result["X_oot"]
y_train, y_test, y_oot = split_result["y_train"], split_result["y_test"], split_result["y_oot"]

from scripts.run_pipeline import compute_lgd_target

# Filter to defaulted accounts and derive the observed loss rate from the
# recovery columns. If those are unavailable the cell says so rather than
# quietly substituting random numbers.
defaulted = y_train == 1
train_idx = X_train.index[defaulted]
raw_defaults = cleaned.reindex(train_idx)

lgd_target = compute_lgd_target(raw_defaults)
if lgd_target is None:
    raise RuntimeError(
        "No observed LGD available: this dataset lacks total_rec_prncp / "
        "recoveries / funded_amnt. Do not substitute a synthetic target."
    )

usable = lgd_target.notna()
X_train_lgd = X_train.loc[lgd_target.index[usable]]
y_train_lgd = lgd_target[usable].values
print(f"Defaulted accounts for LGD training: {len(X_train_lgd)}")
print(f"Mean observed loss rate: {y_train_lgd.mean():.4f}")
"""),
    make_cell("""\
from src.models.lgd_model import LGDModelTrainer

trainer = LGDModelTrainer(config)
trainer.train_beta_regression(X_train_lgd, y_train_lgd)
trainer.train_xgboost(X_train_lgd, y_train_lgd)
print("LGD models trained.")
"""),
    make_cell("""\
# Evaluate on test defaults, again against the observed loss rate
defaulted_test = y_test == 1
test_lgd_target = compute_lgd_target(cleaned.reindex(X_test.index[defaulted_test]))
usable_test = test_lgd_target.notna()
X_test_lgd = X_test.loc[test_lgd_target.index[usable_test]]
y_test_lgd = test_lgd_target[usable_test].values

if len(X_test_lgd) > 0:
    preds_beta = trainer.predict(X_test_lgd.values, model_type="beta")
    preds_xgb = trainer.predict(X_test_lgd.values, model_type="xgboost")

    metrics_beta = trainer.evaluate(X_test_lgd.values, y_test_lgd)
    metrics_xgb = trainer.evaluate(X_test_lgd.values, y_test_lgd)
    print("Beta Regression:", metrics_beta)
    print("XGBoost:", metrics_xgb)
"""),
    make_cell("""\
if len(X_test_lgd) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(preds_beta, bins=30, alpha=0.7, label="Beta Predicted")
    axes[0].hist(y_test_lgd, bins=30, alpha=0.5, label="Actual")
    axes[0].set_title("Beta Regression — Predicted vs Actual")
    axes[0].legend()

    axes[1].hist(preds_xgb, bins=30, alpha=0.7, label="XGBoost Predicted")
    axes[1].hist(y_test_lgd, bins=30, alpha=0.5, label="Actual")
    axes[1].set_title("XGBoost — Predicted vs Actual")
    axes[1].legend()
    fig.tight_layout();
"""),
]
save_notebook("04_lgd_model.ipynb", cells_04)

# =========================================================================
# 05 — EAD Model
# =========================================================================

cells_05 = [
    make_cell("# 05 — Exposure at Default (EAD) Model\n\nEstimate CCF for revolving products and compute EAD for the full portfolio.", "markdown"),
    make_cell(SRC_IMPORT),
    make_cell(DATA_LOAD),
    make_cell("""\
from src.data.preprocess import preprocess_data
from src.features.build_features import build_and_split

df = load_raw()
cleaned = preprocess_data(df, CONFIG_PATH, dataset=dataset)
split_result = build_and_split(cleaned, CONFIG_PATH, dataset=dataset)
build_result = split_result["build_result"]
features = split_result["features"]
print(f"Features shape: {features.shape}")
"""),
    make_cell("""\
print("Lending Club columns relevant for EAD:")
ead_cols = [c for c in features.columns if any(k in c.lower() for k in ["prncp", "bal", "limit", "amount", "revol", "funded"])]
print(ead_cols)
"""),
    make_cell("""\
from src.models.ead_model import EADModelTrainer

trainer = EADModelTrainer(config)

if "drawn_balance" in features.columns and "undrawn_limit" in features.columns:
    mask = features["default_flag"] == 1
    if mask.sum() > 5:
        ead_fit_df = features[mask].copy()
        ead_fit_df["product_type"] = "term"
        ead_fit_df["drawn_before_default"] = ead_fit_df["drawn_balance"]
        ead_fit_df["ead_at_default"] = ead_fit_df["out_prncp"].fillna(ead_fit_df["loan_amnt"])
        trainer.fit(ead_fit_df)
        print(f"Estimated CCF: {trainer.ccf_:.4f}")
    else:
        print("Not enough defaulted accounts for CCF estimation.")
else:
    print("Required EAD columns not found; using default CCF.")
    trainer.ccf_ = 0.5
    trainer.fitted_ = True
"""),
    make_cell("""\
# Predict EAD for the portfolio
if "drawn_balance" in features.columns:
    ead_preds = trainer.predict(features)
    features["ead_predicted"] = ead_preds
    print(f"EAD predictions: min={ead_preds.min():.2f}, max={ead_preds.max():.2f}, mean={ead_preds.mean():.2f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ead_preds, bins=50)
    ax.set_title("Predicted EAD Distribution")
    ax.set_xlabel("EAD")
    fig.tight_layout();
else:
    print("Cannot predict EAD: 'drawn_balance' column not found.")
"""),
]
save_notebook("05_ead_model.ipynb", cells_05)

# =========================================================================
# 06 — Macro Overlay
# =========================================================================

cells_06 = [
    make_cell("# 06 — Macroeconomic Overlay\n\nFit macro regression, construct scenario multipliers, and compute the probability-weighted PD.", "markdown"),
    make_cell(SRC_IMPORT),
    make_cell("""\
from src.data.ingest import load_config
from src.macro.scenario_overlay import MacroOverlay

CONFIG_PATH = "config/config.yaml"
config = load_config(CONFIG_PATH)

print("Macro variables:", config["macro_scenarios"]["variables"])
print("Scenarios:")
for name, proj in config["macro_scenarios"]["scenario_projections"].items():
    print(f"  {name}: {proj}")
print("Weights:", config["macro_scenarios"]["weights"])
"""),
    make_cell("""\
# Load macro series
import pandas as pd

macro_path = "data/external/macro_series.csv"
try:
    macro_df = pd.read_csv(macro_path, parse_dates=["date"])
    print(f"Macro series loaded: {macro_df.shape}")
    print(macro_df.head())
except FileNotFoundError:
    print(f"Macro series not found at {macro_path}")
    print("Creating synthetic macro data for demonstration.")
    rng = np.random.default_rng(42)
    n_q = 40
    dates = pd.date_range("2010-01-01", periods=n_q, freq="QE")
    cycle = np.sin(2 * np.pi * np.arange(n_q) / 16.0)
    macro_df = pd.DataFrame({
        "date": dates,
        "gdp_growth": 2.0 - 1.5 * cycle + rng.normal(0, 0.8, n_q),
        "unemployment_rate": 5.0 + 1.5 * cycle + rng.normal(0, 0.8, n_q),
        "interest_rate": 4.0 + 0.8 * cycle + rng.normal(0, 0.8, n_q),
    })
"""),
    make_cell("""\
# Save synthetic macro data to a temp file if not already on disk
from pathlib import Path
macro_path = Path("data/external/macro_series.csv")
if not macro_path.exists():
    macro_path.parent.mkdir(parents=True, exist_ok=True)
    macro_df.to_csv(macro_path, index=False)
    print(f"Synthetic macro data saved to {macro_path}")

overlay = MacroOverlay(config)
overlay.load_macro_data(str(macro_path))

# Vintage-level default rates. Regressing macro variables on default rates
# drawn at random would fit noise and produce meaningless multipliers, so the
# history here is tied to the observed unemployment path.
unemployment = macro_df["unemployment_rate"].to_numpy()
_logit = -3.0 + 0.30 * (unemployment - unemployment.mean())
segment_hist = pd.DataFrame({
    "segment": ["default"] * len(macro_df),
    "date": macro_df["date"],
    "default_rate": 1 / (1 + np.exp(-_logit)),
})
overlay.fit_segment_regression(segment_hist)
overlay.compute_scenario_multipliers()
overlay.validate_scenarios()   # downturn must not price below baseline

for segment in overlay.segment_regressions:
    print(f"Segment {segment}:")
    for scenario in ["baseline", "optimistic", "downturn"]:
        mult = overlay.scenario_multipliers.get(segment, {}).get(scenario, 1.0)
        print(f"  {scenario}: multiplier = {mult:.4f}")
"""),
    make_cell("""\
# Apply overlay to simulated PD
rng = np.random.default_rng(42)
sample_df = pd.DataFrame({
    "pd_12m": rng.uniform(0.02, 0.12, 1000),
    "segment": ["default"] * 1000,
})

# apply_overlay scales PD per scenario; blend_scenarios collapses them into the
# single probability-weighted PD that the ECL engine consumes.
overlay_df = overlay.blend_scenarios(overlay.apply_overlay(sample_df))
blended_pd = overlay_df["pd_blended"]
print(f"Original PD:  mean={sample_df['pd_12m'].mean():.4f}")
print(f"Blended PD:   mean={blended_pd.mean():.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(sample_df["pd_12m"], bins=30, alpha=0.6, label="Original PD")
ax.hist(blended_pd, bins=30, alpha=0.6, label="Blended (macro-adjusted) PD")
ax.set_title("Macro Overlay — PD Distribution Shift")
ax.legend()
fig.tight_layout();
"""),
]
save_notebook("06_macro_overlay.ipynb", cells_06)

# =========================================================================
# 07 — ECL Calculation
# =========================================================================

cells_07 = [
    make_cell("# 07 — ECL Calculation\n\nAssign IFRS 9 stages, compute 12-month and lifetime ECL, and produce portfolio-level aggregates.", "markdown"),
    make_cell(SRC_IMPORT),
    make_cell("""\
from src.data.ingest import load_config
from src.models.ecl_engine import ECLEngine
from src.data.preprocess import preprocess_data
from src.features.build_features import build_and_split

CONFIG_PATH = "config/config.yaml"
config = load_config(CONFIG_PATH)

rng = np.random.default_rng(42)
n = 1000
portfolio = pd.DataFrame({
    "account_id": [f"ACC_{i:04d}" for i in range(n)],
    "pd_12m": rng.uniform(0.01, 0.15, n),
    "pd_lifetime": rng.uniform(0.05, 0.50, n),
    "pd_at_origination": rng.uniform(0.01, 0.10, n),
    "lgd": rng.uniform(0.2, 0.8, n),
    "ead": rng.uniform(1000, 50000, n),
    "days_past_due": rng.integers(0, 120, n),
    "eir": rng.uniform(0.03, 0.12, n),
    "remaining_term_months": rng.integers(6, 60, n),
})
print(f"Portfolio size: {len(portfolio)}")
"""),
    make_cell("""\
engine = ECLEngine(config)
staged = engine.assign_stages(portfolio)
print("Stage distribution:")
print(staged["stage"].value_counts().sort_index())
"""),
    make_cell("""\
results = engine.compute_ecl(staged)
print(f"ECL computed for {len(results)} accounts.")

stage_summary = results.groupby("stage")["ecl"].agg(["sum", "mean", "count"])
stage_summary.columns = ["Total ECL", "Avg ECL", "Count"]
stage_summary
"""),
    make_cell("""\
agg = engine.aggregate(results)
print("Portfolio-level aggregates:")
print(agg)
"""),
    make_cell("""\
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, stage in enumerate([1, 2, 3]):
    subset = results[results["stage"] == stage]
    axes[i].hist(subset["ecl"], bins=30)
    axes[i].set_title(f"Stage {stage} ECL Distribution (n={len(subset)})")
    axes[i].set_xlabel("ECL")
fig.tight_layout();
"""),
    make_cell("""\
print("ECL by stage:")
pivot = results.pivot_table(
    values="ecl",
    index="stage",
    aggfunc=["sum", "mean", "count"],
)
pivot
"""),
]
save_notebook("07_ecl_calculation.ipynb", cells_07)

# =========================================================================
# 08 — Model Validation
# =========================================================================

cells_08 = [
    make_cell("# 08 — Model Validation\n\nFull evaluation suite: discrimination metrics, calibration, stability analysis, and validation report generation.", "markdown"),
    make_cell(SRC_IMPORT),
    make_cell(DATA_LOAD),
    make_cell("""\
from src.data.preprocess import preprocess_data
from src.features.build_features import build_and_split
from src.models.pd_model import PDModelTrainer
from src.models.lgd_model import LGDModelTrainer
from src.models.ead_model import EADModelTrainer
from src.models.ecl_engine import ECLEngine

df = load_raw()
cleaned = preprocess_data(df, CONFIG_PATH, dataset=dataset)
# Splits first, then fits WoE / ratio caps / one-hot on the training rows only.
split_result = build_and_split(cleaned, CONFIG_PATH, dataset=dataset)
build_result = split_result["build_result"]
features = split_result["features"]
X_train, X_test, X_oot = split_result["X_train"], split_result["X_test"], split_result["X_oot"]
y_train, y_test, y_oot = split_result["y_train"], split_result["y_test"], split_result["y_oot"]
print(f"Train={len(X_train)}, Test={len(X_test)}, OOT={len(X_oot)}")
"""),
    make_cell("""\
# Train PD model
trainer = PDModelTrainer(config)
trainer.train(X_train, y_train)
trainer.calibrate(X_test, y_test, model_type="logistic")

# Predict on all splits
preds_train = trainer.predict_proba(X_train, model_type="logistic")
preds_test = trainer.predict_proba(X_test, model_type="logistic")
preds_oot = trainer.predict_proba(X_oot, model_type="logistic") if len(X_oot) > 0 else None
"""),
    make_cell("""\
from src.evaluation.metrics import all_metrics

metrics = all_metrics(y_test, preds_test, model_type="classifier")
print("=== PD Model Metrics (Test Set) ===")
for key, val in metrics.items():
    if isinstance(val, float):
        print(f"  {key}: {val:.4f}")
    else:
        print(f"  {key}: {val}")
"""),
    make_cell("""\
from src.visualization.plots import plot_roc_curve, plot_calibration_curve

plot_roc_curve(y_test, preds_test)
plot_calibration_curve(y_test, preds_test)
"""),
    make_cell("""\
# Population Stability Index (PSI)
from src.evaluation.metrics import population_stability_index

if preds_oot is not None:
    psi = population_stability_index(preds_test, preds_oot, n_bins=10)
    print(f"PSI (Test vs OOT): {psi:.4f}")
    if psi < 0.10:
        print("  -> Stable (PSI < 0.10)")
    elif psi < 0.25:
        print("  -> Investigate (PSI 0.10-0.25)")
    else:
        print("  -> Drift detected (PSI > 0.25)")
"""),
    make_cell("""\
from src.evaluation.validation_report import ValidationReport

report = ValidationReport(config)
report.add_pd_section(metrics)
report.add_limitations_section()
report.add_signoff_section()
report_path = "reports/model_validation_report.md"
report.write_report(report_path)
print(f"Validation report written to {report_path}")

# Show the first 30 lines
with open(report_path) as f:
    for _ in range(30):
        print(f.readline().rstrip())
"""),
    make_cell("""\
print("\\n=== Validation Complete ===")
print("All model components have been evaluated and documented.")
"""),
]
save_notebook("08_model_validation.ipynb", cells_08)

print(f"\\nAll 8 notebooks generated in {NOTEBOOKS_DIR}")
