#!/usr/bin/env python3
"""End-to-end IFRS 9 ECL pipeline runner."""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.ingest import ingest_data, load_config
from src.data.preprocess import preprocess_data
from src.evaluation.metrics import all_metrics, gini_coefficient, ks_statistic, roc_auc
from src.evaluation.validation_report import ValidationReport
from src.features.build_features import build_and_split
from src.macro.scenario_overlay import MacroOverlay
from src.models.ead_model import EADModelTrainer
from src.models.ecl_engine import ECLEngine
from src.models.lgd_model import LGDModelTrainer
from src.models.pd_model import PDModelTrainer
from src.visualization.plots import (
    plot_calibration_curve,
    plot_ecl_summary,
    plot_ks_chart,
    plot_lgd_distribution,
    plot_roc_curve,
    plot_staging_pie,
)

logger = logging.getLogger("pipeline")


STAGE_NAMES = {
    1: "Data ingestion",
    2: "Preprocessing",
    3: "Feature engineering & split",
    4: "PD model training",
    5: "LGD model training",
    6: "EAD model training",
    7: "Macroeconomic overlay",
    8: "ECL calculation",
    9: "Evaluation & report",
}

#: Fraction of the training split held out purely for probability calibration.
#: Calibrating on the test set and then reporting on it would make the
#: calibration metrics self-fulfilling.
CALIBRATION_FRACTION = 0.20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the IFRS 9 ECL pipeline end-to-end.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file (default: config/config.yaml).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help='Dataset to use: "lending_club" or "home_credit". Overrides config.',
    )
    parser.add_argument(
        "--skip-stages",
        type=str,
        nargs="*",
        default=None,
        help="Space-separated list of stage numbers to skip (e.g. --skip-stages 5 6).",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable DEBUG-level logging.",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress INFO-level logging.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data for testing (no real data files needed).",
    )
    return parser.parse_args(argv)


def setup_logging(verbose: bool = False, quiet: bool = False) -> None:
    level = logging.WARNING if quiet else (logging.DEBUG if verbose else logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


def log_stage(stage_num: int, message: str = "") -> None:
    sep = "=" * 60
    name = STAGE_NAMES.get(stage_num, f"Stage {stage_num}")
    logger.info("\n%s\nStage %d: %s  %s\n%s", sep, stage_num, name, message, sep)


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

GRADE_BASE_LOGIT = {"A": -3.2, "B": -2.8, "C": -2.4, "D": -2.0, "E": -1.6, "F": -1.2, "G": -0.8}


def generate_synthetic_macro(dates: pd.Series, rng: np.random.Generator) -> pd.DataFrame:
    """Build a monthly macro series with a plausible business cycle.

    Unemployment drives the cycle; GDP growth moves against it and the policy
    rate lags it.  The synthetic default generator reads unemployment back out,
    so the macro regression in stage 7 has a real signal to recover.
    """
    months = pd.date_range(dates.min(), dates.max(), freq="MS")
    t = np.arange(len(months))
    cycle = np.sin(2 * np.pi * t / 36.0)
    unemployment = 5.0 + 1.6 * cycle + rng.normal(0, 0.12, len(months))
    gdp_growth = 2.2 - 1.5 * cycle + rng.normal(0, 0.18, len(months))
    interest_rate = 4.2 + 0.9 * np.roll(cycle, 3) + rng.normal(0, 0.10, len(months))
    return pd.DataFrame({
        "date": months,
        "gdp_growth": gdp_growth,
        "unemployment_rate": unemployment,
        "interest_rate": interest_rate,
    })


def generate_synthetic_data(
    n_samples: int = 10000,
    n_vintages: int = 48,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a Lending-Club-shaped frame plus the matching macro series.

    Unlike a purely random frame, ``loan_status`` here is drawn from a latent
    risk score built out of the features, and that score also responds to the
    macro cycle.  Without that, every downstream metric is noise around 0.5 and
    the smoke test cannot tell a working pipeline from a broken one.
    """
    rng = np.random.default_rng(42)

    issue_d = pd.to_datetime(
        rng.choice(pd.date_range("2015-01-01", periods=n_vintages, freq="MS"), size=n_samples)
    )
    issue_d = pd.Series(issue_d).sort_values().reset_index(drop=True)

    macro = generate_synthetic_macro(issue_d, rng)
    unemployment_by_month = macro.set_index("date")["unemployment_rate"]
    loan_unemployment = issue_d.dt.to_period("M").dt.to_timestamp().map(unemployment_by_month)

    grade = rng.choice(
        list("ABCDEFG"), size=n_samples, p=[0.18, 0.25, 0.22, 0.17, 0.10, 0.05, 0.03]
    )
    loan_amnt = rng.lognormal(mean=9.5, sigma=0.5, size=n_samples).round(2)
    annual_inc = rng.lognormal(mean=10.5, sigma=0.6, size=n_samples).round(2)
    dti = rng.uniform(0, 40, size=n_samples)
    revol_util = rng.uniform(0, 1, size=n_samples)
    delinq_2yrs = rng.poisson(0.3, size=n_samples)
    term_months = rng.choice([36, 60], size=n_samples, p=[0.72, 0.28])
    int_rate = np.clip(
        0.06 + 0.025 * pd.Series(grade).map({g: i for i, g in enumerate("ABCDEFG")}).values
        + rng.normal(0, 0.01, n_samples),
        0.05, 0.31,
    )

    # Latent default propensity: grade dominates, with genuine contributions
    # from leverage, utilisation, delinquency history, income and the cycle.
    logit = (
        pd.Series(grade).map(GRADE_BASE_LOGIT).values
        + 0.030 * (dti - 20.0)
        + 1.10 * (revol_util - 0.5)
        + 0.28 * delinq_2yrs
        - 0.45 * np.log(annual_inc / 50000.0)
        + 0.30 * (loan_unemployment.values - 5.0)
        + rng.normal(0, 0.45, n_samples)
    )
    p_default = 1.0 / (1.0 + np.exp(-logit))
    defaulted = rng.random(n_samples) < p_default

    # A slice of still-open loans, so the unmapped-label path stays exercised.
    still_open = rng.random(n_samples) < 0.05
    loan_status = np.where(defaulted, "Charged Off", "Fully Paid")
    loan_status = np.where(still_open, "Current", loan_status)

    # Recovery behaviour on charged-off loans, so LGD has a real target.
    principal_repaid_frac = np.where(defaulted, rng.beta(2.0, 3.0, n_samples), 1.0)
    total_rec_prncp = (loan_amnt * principal_repaid_frac).round(2)
    recoveries = np.where(defaulted, loan_amnt * rng.beta(1.2, 9.0, n_samples), 0.0).round(2)
    collection_recovery_fee = (recoveries * 0.12).round(2)

    df = pd.DataFrame({
        "loan_amnt": loan_amnt,
        "funded_amnt": loan_amnt,
        "term": [f"{m} months" for m in term_months],
        "int_rate": int_rate,
        "installment": (loan_amnt * (1 + int_rate) / term_months).round(2),
        "grade": grade,
        "annual_inc": annual_inc,
        "dti": dti,
        "delinq_2yrs": delinq_2yrs,
        "open_acc": rng.poisson(8, size=n_samples),
        "revol_bal": rng.lognormal(mean=8, sigma=1, size=n_samples).round(2),
        "revol_util": revol_util,
        "total_acc": rng.poisson(15, size=n_samples),
        "mort_acc": rng.poisson(1, size=n_samples).clip(0, 10),
        "pub_rec_bankruptcies": rng.poisson(0.1, size=n_samples).clip(0, 5),
        "earliest_cr_line": pd.Timestamp("2000-01-01"),
        "issue_d": issue_d,
        "loan_status": loan_status,
        "out_prncp": np.where(defaulted, loan_amnt * (1 - principal_repaid_frac), 0.0).round(2),
        "total_pymnt": (total_rec_prncp + loan_amnt * int_rate).round(2),
        "total_rec_prncp": total_rec_prncp,
        "recoveries": recoveries,
        "collection_recovery_fee": collection_recovery_fee,
        "last_pymnt_d": pd.Timestamp("2023-01-01"),
        "last_pymnt_amnt": rng.uniform(0, 2000, size=n_samples).round(2),
    })

    logger.info(
        "Synthetic data: %d rows, %d vintages, realised default rate %.4f",
        len(df), n_vintages, defaulted.mean(),
    )
    return df, macro


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------

def parse_term_months(term: pd.Series, default: int = 36) -> pd.Series:
    """Extract the integer month count from a Lending Club ``term`` string.

    Preprocessing lower-cases and underscores these ("36_months"), so the digits
    are pulled out rather than matched against a fixed vocabulary.
    """
    months = pd.to_numeric(
        term.astype(str).str.extract(r"(\d+)", expand=False), errors="coerce"
    )
    return months.fillna(default).astype(int)


def compute_lgd_target(raw: pd.DataFrame) -> pd.Series | None:
    """Observed loss rate on defaulted loans, or None if the data cannot support it.

    LGD = 1 - (principal repaid + recoveries - collection costs) / funded amount,
    clipped to [0, 1].  Returns None when the recovery columns are absent, so the
    caller can degrade honestly instead of inventing a target.
    """
    exposure_col = "funded_amnt" if "funded_amnt" in raw.columns else "loan_amnt"
    required = ["total_rec_prncp", "recoveries", exposure_col]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        logger.warning("Cannot derive an observed LGD target; missing columns: %s", missing)
        return None

    fees = raw["collection_recovery_fee"] if "collection_recovery_fee" in raw.columns else 0.0
    recovered = raw["total_rec_prncp"] + raw["recoveries"] - fees
    exposure = raw[exposure_col].replace(0, np.nan)
    lgd = (1.0 - recovered / exposure).clip(0.0, 1.0)

    if lgd.notna().sum() == 0:
        logger.warning("Observed LGD target is entirely null; falling back")
        return None
    return lgd


def derive_origination_pd(grades: pd.Series, train_pd: pd.Series, train_grades: pd.Series) -> pd.Series:
    """Per-grade average training PD, used as the origination-date benchmark.

    SICR is a *relative* test — has this account's risk deteriorated since it was
    written? Comparing against a flat constant makes every account trip or none
    of them, so the benchmark is the grade's own average PD.
    """
    by_grade = train_pd.groupby(train_grades).mean()
    overall = float(train_pd.mean())
    return grades.map(by_grade).fillna(overall)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    setup_logging(verbose=args.verbose, quiet=args.quiet)

    config_path = args.config
    skip_stages: set[str] = set(args.skip_stages or [])
    dataset_override = args.dataset

    start_time = time.perf_counter()

    try:
        config = load_config(config_path)
        dataset = dataset_override or config.get("dataset", "lending_club")
        logger.info("Pipeline started -- dataset=%s, config=%s", dataset, config_path)

        paths = config["paths"]
        raw_dir = Path(paths["data_raw"])
        interim_dir = Path(paths["data_interim"])
        processed_dir = Path(paths["data_processed"])
        external_dir = Path(paths["data_external"])
        model_dir = Path(paths["model_dir"])
        report_dir = Path(paths["report_dir"])
        figure_dir = Path(paths["figure_dir"])

        for d in [raw_dir, interim_dir, processed_dir, external_dir,
                  model_dir, report_dir, figure_dir]:
            d.mkdir(parents=True, exist_ok=True)

        import joblib

        macro_path = external_dir / "macro_series.csv"
        limitations: list[str] = []

        # Stage 1 -- Ingest data
        if "1" not in skip_stages:
            log_stage(1)
            if args.synthetic:
                raw_data, synthetic_macro = generate_synthetic_data()
                raw_data.to_parquet(interim_dir / "lending_club_ingested.parquet", index=False)
                if not macro_path.exists():
                    synthetic_macro.to_csv(macro_path, index=False)
                    logger.info("Synthetic macro series written to %s", macro_path)
            else:
                raw_data = ingest_data(config_path, dataset=dataset)
        else:
            logger.info("Stage 1 skipped. Loading from interim.")
            raw_data = pd.read_parquet(interim_dir / f"{dataset}_ingested.parquet")

        # Stage 2 -- Preprocess
        if "2" not in skip_stages:
            log_stage(2)
            cleaned = preprocess_data(raw_data, config_path, dataset=dataset)
            # Preprocessing drops rows, leaving a gappy index. Reset it here so
            # the frame round-trips through Parquet unchanged -- stage 8 looks
            # account attributes back up by index, and --skip-stages would
            # otherwise realign against a different one.
            cleaned = cleaned.reset_index(drop=True)
            cleaned.to_parquet(interim_dir / f"{dataset}_clean.parquet", index=False)
        else:
            logger.info("Stage 2 skipped. Loading cleaned data.")
            cleaned = pd.read_parquet(interim_dir / f"{dataset}_clean.parquet")

        # Stage 3 -- Feature engineering & split
        #
        # Split first, then fit. Fitting WoE bins or the one-hot vocabulary on
        # the full frame would let test/OOT labels leak into the training
        # representation and quietly inflate every metric below.
        if "3" not in skip_stages:
            log_stage(3)
            split_result = build_and_split(cleaned, config_path, dataset=dataset)
            features = split_result["features"]
            features.to_parquet(processed_dir / f"{dataset}_features.parquet", index=False)
            joblib.dump(split_result, processed_dir / f"{dataset}_split.pkl")
            joblib.dump(split_result["build_result"], processed_dir / f"{dataset}_build_result.pkl")
        else:
            logger.info("Stage 3 skipped. Loading features and split.")
            split_result = joblib.load(processed_dir / f"{dataset}_split.pkl")
            features = split_result["features"]

        X_train = split_result["X_train"]
        X_test = split_result["X_test"]
        X_oot = split_result["X_oot"]
        y_train = split_result["y_train"]
        y_test = split_result["y_test"]
        y_oot = split_result["y_oot"]

        logger.info(
            "Data split: Train=%d, Test=%d, OOT=%d",
            len(X_train), len(X_test), len(X_oot),
        )

        # Hold a calibration slice out of the *tail* of train, so calibration,
        # model selection and reporting each see different rows.
        n_cal = int(len(X_train) * CALIBRATION_FRACTION)
        if n_cal >= 50:
            X_fit, y_fit = X_train.iloc[:-n_cal], y_train[:-n_cal]
            X_cal, y_cal = X_train.iloc[-n_cal:], y_train[-n_cal:]
        else:
            logger.warning(
                "Training split too small for a separate calibration set (%d rows); "
                "calibrating on the training data itself",
                len(X_train),
            )
            X_fit, y_fit = X_train, y_train
            X_cal, y_cal = X_train, y_train
            limitations.append(
                "PD calibration reused the training rows because the split was too "
                "small to hold out a dedicated calibration sample."
            )
        logger.info("Fit=%d, Calibration=%d", len(X_fit), len(X_cal))

        # Stage 4 -- PD model training
        pd_model = PDModelTrainer(config.get("pd_model", {}))
        if "4" not in skip_stages:
            log_stage(4)
            pd_model.train(X_fit, y_fit, X_val=X_cal, y_val=y_cal)
            pd_model.calibrate(X_cal, y_cal, model_type="logistic")
            pd_model.calibrate(X_cal, y_cal, model_type="xgboost")
            pd_model.save(str(model_dir / "pd"))
        else:
            logger.info("Stage 4 skipped. Loading PD model from disk.")
            pd_model.load(str(model_dir / "pd"))

        # Stage 5 -- LGD model training
        lgd_model = LGDModelTrainer(config.get("lgd_model", {}))
        lgd_metrics: dict[str, float] | None = None
        lgd_target_is_observed = False
        if "5" not in skip_stages:
            log_stage(5)
            defaulted_mask = y_train == 1
            n_defaults = int(defaulted_mask.sum())
            if n_defaults > 10:
                train_idx = X_train.index[defaulted_mask]
                raw_defaults = cleaned.loc[cleaned.index.intersection(train_idx)]
                lgd_target = compute_lgd_target(raw_defaults)

                if lgd_target is not None:
                    usable = lgd_target.notna()
                    X_train_lgd = X_train.loc[lgd_target.index[usable]].values
                    y_train_lgd = lgd_target[usable].values
                    lgd_target_is_observed = True
                    logger.info(
                        "LGD target derived from observed recoveries on %d defaults "
                        "(mean loss rate %.4f)",
                        len(y_train_lgd), float(np.mean(y_train_lgd)),
                    )
                else:
                    rng = np.random.default_rng(42)
                    X_train_lgd = X_train[defaulted_mask].values
                    y_train_lgd = rng.beta(2, 5, size=n_defaults)
                    logger.warning(
                        "NO OBSERVED LGD DATA -- falling back to a Beta(2,5) placeholder "
                        "target. LGD output is NOT a model result and must not be relied on."
                    )
                    limitations.append(
                        "**LGD target is synthetic.** The recovery columns required to "
                        "derive an observed loss rate were unavailable, so the LGD model "
                        "was fitted against Beta(2,5) draws. LGD figures in this report "
                        "carry no information about actual recovery behaviour."
                    )

                if len(y_train_lgd) > 10:
                    lgd_model.train(X_train_lgd, y_train_lgd)
                    lgd_model.save(str(model_dir / "lgd"))
                    evaluation = lgd_model.evaluate(X_train_lgd, y_train_lgd)
                    lgd_metrics = evaluation.get("beta") or evaluation.get("xgboost")
                    plot_lgd_distribution(
                        y_train_lgd,
                        lgd_model.predict(X_train_lgd, model_type="beta"),
                        save_path=str(figure_dir / "lgd_distribution.png"),
                    )
            else:
                logger.warning("Only %d defaults in train; skipping LGD fit", n_defaults)
        else:
            logger.info("Stage 5 skipped. Loading LGD model from disk.")
            if (model_dir / "lgd_beta.pkl").exists():
                lgd_model.load(str(model_dir / "lgd"))

        # Stage 6 -- EAD model training
        ead_path = model_dir / "ead.pkl"
        ead_model = EADModelTrainer(config.get("ead_model", {}))
        if "6" not in skip_stages:
            log_stage(6)
            ead_df = features[features["default_flag"] == 1].copy()
            ead_fit_cols = ["product_type", "drawn_before_default", "undrawn_limit", "ead_at_default"]
            if len(ead_df) > 5 and all(c in ead_df.columns for c in ead_fit_cols):
                ead_model.fit(ead_df)
            else:
                # Lending Club is entirely term lending: no undrawn commitment
                # exists, so EAD collapses to the outstanding balance and the
                # CCF is never actually applied.
                logger.info(
                    "No revolving facilities in this dataset; EAD reduces to the "
                    "outstanding balance (CCF is inert)."
                )
                ead_model.ccf_ = 0.0
                ead_model.fitted_ = True
            ead_model.save(str(ead_path))
        else:
            logger.info("Stage 6 skipped. Loading EAD model from disk.")
            if ead_path.exists():
                ead_model = EADModelTrainer.load(str(ead_path))
            else:
                logger.warning("No saved EAD model at %s; EAD will be unfitted", ead_path)

        # Stage 7 -- Macroeconomic overlay
        macro = MacroOverlay(config)
        macro_ready = False
        overlay_path = model_dir / "macro_overlay.pkl"
        if "7" not in skip_stages:
            log_stage(7)
            if macro_path.exists():
                macro.load_macro_data(str(macro_path))

                # Vintage-level default rates: one observation per month against
                # three macro regressors. Regressing on per-grade aggregates
                # instead would give ~7 points and an unidentified model.
                vintage_col = config.get("split", {}).get("vintage_column", "issue_d")
                history = (
                    features.assign(
                        date=pd.to_datetime(features[vintage_col]).dt.to_period("M").dt.to_timestamp()
                    )
                    .groupby("date", as_index=False)
                    .agg(default_rate=("default_flag", "mean"), n=("default_flag", "size"))
                )
                history = history[history["n"] >= 20]
                logger.info("Macro regression on %d vintage observations", len(history))

                if len(history) >= 12:
                    macro.fit_segment_regression(history)
                    macro.compute_scenario_multipliers()
                    try:
                        macro.validate_scenarios()
                        macro_ready = True
                    except ValueError as exc:
                        logger.warning("Scenario validation failed (%s); overlay not applied", exc)
                        limitations.append(
                            f"Macroeconomic overlay was fitted but failed validation ({exc}), "
                            "so ECL is reported on unadjusted PD."
                        )
                    macro.save(str(overlay_path))
                else:
                    logger.warning(
                        "Only %d usable vintage observations (need >= 12); overlay skipped",
                        len(history),
                    )
                    limitations.append(
                        "Macroeconomic overlay was skipped: too few vintage observations "
                        "to identify the macro regression. ECL uses unadjusted PD."
                    )
            else:
                logger.warning(
                    "MACRO SERIES MISSING at %s -- stage 7 produced nothing and ECL will "
                    "use unadjusted PD. IFRS 9 requires a forward-looking component; see "
                    "docs/methodology_notes.md for the expected column contract.",
                    macro_path,
                )
                limitations.append(
                    "**No forward-looking adjustment.** `data/external/macro_series.csv` "
                    "was absent, so no macroeconomic overlay was applied and the reported "
                    "ECL reflects through-the-cycle PD only."
                )
        else:
            logger.info("Stage 7 skipped. Loading macro overlay from disk.")
            if overlay_path.exists():
                macro = MacroOverlay(config).load(str(overlay_path))
                macro_ready = bool(macro.scenario_multipliers)

        # Stage 8 -- ECL calculation
        ecl_engine = ECLEngine(config)
        ecl_summary: dict[str, float] = {}
        staging_summary = None
        if "8" not in skip_stages:
            log_stage(8)

            pd_test_preds = pd_model.predict_proba(X_test, model_type="logistic")
            pd_train_preds = pd_model.predict_proba(X_train, model_type="logistic")

            # Account-level attributes that are not model features. The index is
            # preserved end-to-end, so raw rows line up with scored rows.
            raw_test = cleaned.reindex(X_test.index)

            scored = pd.DataFrame(index=X_test.index)
            scored["account_id"] = [f"ACC_{i}" for i in X_test.index]
            scored["pd_12m"] = pd_test_preds

            # --- LGD ---
            lgd_preds = np.full(len(X_test), 0.45)
            if lgd_model.beta_model is not None:
                try:
                    lgd_preds = lgd_model.predict(X_test.values, model_type="beta")
                except Exception as exc:
                    logger.warning("LGD prediction failed (%s); using flat 0.45", exc)
            scored["lgd"] = lgd_preds

            # --- EAD ---
            if "out_prncp" in raw_test.columns:
                exposure = raw_test["out_prncp"].where(raw_test["out_prncp"] > 0)
            else:
                exposure = pd.Series(np.nan, index=X_test.index)
            fallback_exposure = (
                raw_test["loan_amnt"] if "loan_amnt" in raw_test.columns else pd.Series(10000.0, index=X_test.index)
            )
            exposure = exposure.fillna(fallback_exposure).fillna(10000.0)

            ead_input = pd.DataFrame({
                "product_type": "term",
                "outstanding_balance": exposure,
                "drawn_balance": exposure,
                "undrawn_limit": 0.0,
                "original_limit": fallback_exposure.fillna(exposure),
            }, index=X_test.index)
            if ead_model.fitted_:
                try:
                    scored["ead"] = ead_model.predict(ead_input).values
                except Exception as exc:
                    logger.warning("EAD prediction failed (%s); using exposure directly", exc)
                    scored["ead"] = exposure.values
            else:
                scored["ead"] = exposure.values

            # --- Staging inputs, derived rather than assumed ---
            if "term" in raw_test.columns:
                scored["remaining_term_months"] = parse_term_months(raw_test["term"]).values
            else:
                scored["remaining_term_months"] = 36
            if "int_rate" in raw_test.columns:
                scored["eir"] = raw_test["int_rate"].fillna(0.05).clip(0.0, 1.0).values
            else:
                scored["eir"] = 0.05

            grades_test = (
                raw_test["grade"] if "grade" in raw_test.columns
                else pd.Series("unknown", index=X_test.index)
            )
            raw_train = cleaned.reindex(X_train.index)
            grades_train = (
                raw_train["grade"] if "grade" in raw_train.columns
                else pd.Series("unknown", index=X_train.index)
            )
            scored["pd_at_origination"] = derive_origination_pd(
                grades_test,
                pd.Series(pd_train_preds, index=X_train.index),
                grades_train,
            ).values
            scored["grade"] = grades_test.values

            # Lending Club has no delinquency-bucket field, so Stage 3 is driven
            # by the realised default flag rather than by days past due.
            scored["days_past_due"] = 0
            scored["default_flag"] = np.asarray(y_test).astype(int)
            limitations.append(
                "Days-past-due is unavailable in this dataset, so Stage 3 is assigned "
                "from the realised default flag and the 30/90-DPD staging triggers are "
                "not exercised."
            )
            limitations.append(
                "**Stage 2 is structurally sparse.** Every feature here is observed at "
                "origination, so the model's current PD is by construction close to its "
                "origination-date PD and there is no behavioural deterioration to detect. "
                "SICR is tested against each account's grade-average PD, which captures "
                "relative-to-peer risk only. A production portfolio would supply "
                "post-origination behavioural data (delinquency buckets, utilisation "
                "trend, refreshed bureau scores) and Stage 2 would be materially larger."
            )

            # --- Forward-looking overlay ---
            if macro_ready:
                # No segment column on `scored`, so the single "default"
                # segment regression fitted in stage 7 is applied portfolio-wide.
                scored = macro.apply_overlay(scored)
                scored = macro.blend_scenarios(scored)
                unadjusted_mean = float(scored["pd_12m"].mean())
                scored["pd_12m_unadjusted"] = scored["pd_12m"]
                scored["pd_12m"] = scored["pd_blended"].clip(0.0, 1.0)
                logger.info(
                    "Macro overlay applied: mean PD %.4f -> %.4f",
                    unadjusted_mean, float(scored["pd_12m"].mean()),
                )
            else:
                logger.warning("Macro overlay unavailable; ECL computed on unadjusted PD")

            staged = ecl_engine.assign_stages(scored)
            ecl_results = ecl_engine.compute_ecl(staged)
            ecl_results.to_parquet(processed_dir / "ecl_results.parquet", index=False)

            staging_summary = ecl_engine.aggregate(ecl_results)
            stage_ecl = ecl_results.groupby("stage")["ecl"].sum()
            stage_counts = ecl_results["stage"].value_counts().sort_index()
            ecl_summary = {
                "total_ecl": float(ecl_results["ecl"].sum()),
                "stage1_ecl": float(stage_ecl.get(1, 0.0)),
                "stage2_ecl": float(stage_ecl.get(2, 0.0)),
                "stage3_ecl": float(stage_ecl.get(3, 0.0)),
            }
            logger.info(
                "Stage distribution: %s | total ECL %.2f",
                stage_counts.to_dict(), ecl_summary["total_ecl"],
            )
            plot_ecl_summary(ecl_summary, str(figure_dir / "ecl_summary.png"))
            plot_staging_pie(
                stage_counts.to_dict(), save_path=str(figure_dir / "staging_pie.png")
            )
        else:
            logger.info("Stage 8 skipped. Loading ECL results.")
            ecl_results = pd.read_parquet(processed_dir / "ecl_results.parquet")

        # Stage 9 -- Evaluation & report
        if "9" not in skip_stages:
            log_stage(9)

            pd_test_preds = pd_model.predict_proba(X_test, model_type="logistic")
            test_metrics = all_metrics(y_test, pd_test_preds, model_type="classifier")

            oot_metrics: dict[str, float] = {}
            if len(X_oot) > 0 and y_oot is not None and len(np.unique(y_oot)) > 1:
                pd_oot_preds = pd_model.predict_proba(X_oot, model_type="logistic")
                oot_metrics = {
                    "roc_auc": roc_auc(y_oot, pd_oot_preds),
                    "ks": ks_statistic(y_oot, pd_oot_preds),
                    "gini": gini_coefficient(y_oot, pd_oot_preds),
                }
                logger.info(
                    "OOT performance: AUC=%.4f, KS=%.4f, Gini=%.4f",
                    oot_metrics["roc_auc"], oot_metrics["ks"], oot_metrics["gini"],
                )
            else:
                logger.warning("OOT split unusable; no out-of-time stability check")

            report = ValidationReport(config)
            report.add_section(
                "Executive Summary",
                f"Pipeline executed successfully on dataset '{dataset}'. "
                f"Total ECL across {len(ecl_results):,} scored accounts is "
                f"{ecl_summary.get('total_ecl', 0):,.2f}.",
            )
            report.add_pd_section(test_metrics)
            if lgd_metrics:
                if not lgd_target_is_observed:
                    report.add_section(
                        "LGD Data Warning",
                        "> **The LGD model below was fitted against a synthetic target.** "
                        "Treat every LGD figure as a placeholder.",
                    )
                report.add_lgd_section(lgd_metrics, distribution_plot="figures/lgd_distribution.png")
            report.add_ead_section({"ccf_mean": float(ead_model.ccf_)} if ead_model.fitted_ else {})
            if ecl_summary:
                report.add_ecl_section(ecl_summary, staging_summary=staging_summary)
            if macro.scenario_multipliers:
                report.add_macro_section(macro.scenario_multipliers)
            if oot_metrics:
                report.check_oot_stability(
                    {k: test_metrics[k] for k in ("roc_auc", "ks", "gini") if k in test_metrics},
                    oot_metrics,
                )
            report.add_limitations_section(extra=limitations)
            report.add_signoff_section()
            report.write_report(str(report_dir / "model_validation_report.md"))
            report.write_metrics_json(str(report_dir / "metrics.json"))

            plot_roc_curve(y_test, pd_test_preds, save_path=str(figure_dir / "roc_curve.png"))
            plot_calibration_curve(
                y_test, pd_test_preds, save_path=str(figure_dir / "calibration_curve.png")
            )
            plot_ks_chart(y_test, pd_test_preds, save_path=str(figure_dir / "ks_chart.png"))

        elapsed = time.perf_counter() - start_time
        logger.info("Pipeline finished successfully in %.1f seconds.", elapsed)
        return 0

    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
