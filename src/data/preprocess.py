"""Data cleaning and preprocessing.

Handles missing-value imputation, outlier capping, duplicate removal,
categorical label standardisation, and binary default-label construction
for both Lending Club and Home Credit datasets.
"""

import logging

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _num_cols(df: pd.DataFrame) -> list[str]:
    return list(df.select_dtypes(include=[np.number]).columns)


def _cat_cols(df: pd.DataFrame) -> list[str]:
    return list(df.select_dtypes(include=["object", "category", "string"]).columns)


# ---------------------------------------------------------------------------
# Missing-value handling
# ---------------------------------------------------------------------------

def impute_missing(
    df: pd.DataFrame,
    max_null_fraction: float = 0.5,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode",
) -> pd.DataFrame:
    """Impute missing values and drop columns exceeding *max_null_fraction*.

    Returns a **copy** of *df* with imputed values.  Columns whose null
    fraction exceeds *max_null_fraction* are dropped.
    """
    df = df.copy()

    # ---- drop high-nullity columns ------------------------------------------
    null_frac = df.isna().mean()
    high_null_cols = null_frac[null_frac > max_null_fraction].index.tolist()
    if high_null_cols:
        logger.warning(
            "Dropping %d columns with null fraction > %.0f%%: %s",
            len(high_null_cols),
            max_null_fraction * 100,
            high_null_cols,
        )
        df.drop(columns=high_null_cols, inplace=True)

    # ---- numeric imputation -------------------------------------------------
    num_col_names = _num_cols(df)
    for col in num_col_names:
        n_miss = df[col].isna().sum()
        if n_miss == 0:
            continue
        if numeric_strategy == "median":
            fill_val = df[col].median()
        elif numeric_strategy == "mean":
            fill_val = df[col].mean()
        else:
            raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}")
        df[col] = df[col].fillna(fill_val)
        logger.debug("Imputed '%s' (%d missing) with %s=%s", col, n_miss, numeric_strategy, fill_val)

    # ---- categorical imputation ---------------------------------------------
    cat_col_names = _cat_cols(df)
    for col in cat_col_names:
        n_miss = df[col].isna().sum()
        if n_miss == 0:
            continue
        if categorical_strategy == "mode":
            mode_vals = df[col].mode()
            fill_val = mode_vals.iloc[0] if not mode_vals.empty else "MISSING"
        else:
            fill_val = categorical_strategy
        df[col] = df[col].fillna(fill_val)
        logger.debug("Imputed '%s' (%d missing) with mode='%s'", col, n_miss, fill_val)

    return df


# ---------------------------------------------------------------------------
# Outlier capping (IQR method)
# ---------------------------------------------------------------------------

def cap_outliers_iqr(
    df: pd.DataFrame,
    multiplier: float = 3.0,
    skip_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Cap univariate outliers using the IQR method.

    Values below ``Q1 - multiplier * IQR`` are set to that lower bound;
    values above ``Q3 + multiplier * IQR`` are set to that upper bound.
    Operates on numeric columns only.
    """
    df = df.copy()
    skip_cols = set(skip_cols or [])
    num_col_names = [c for c in _num_cols(df) if c not in skip_cols]

    for col in num_col_names:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr

        n_lower = (df[col] < lower).sum()
        n_upper = (df[col] > upper).sum()

        df[col] = df[col].clip(lower=lower, upper=upper)

        if n_lower + n_upper > 0:
            logger.debug(
                "Capped '%s' — %d lower, %d upper (bounds: [%.4f, %.4f])",
                col,
                n_lower,
                n_upper,
                lower,
                upper,
            )

    return df


# ---------------------------------------------------------------------------
# Duplicate removal
# ---------------------------------------------------------------------------

def remove_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: str = "first",
) -> pd.DataFrame:
    """Remove duplicate rows.

    Logs how many duplicate rows were found.
    """
    before = len(df)
    df = df.drop_duplicates(subset=subset, keep=keep)
    after = len(df)
    n_dup = before - after
    if n_dup > 0:
        logger.info("Removed %d duplicate rows (%s → %s)", n_dup, f"{before:,}", f"{after:,}")
    return df


# ---------------------------------------------------------------------------
# Categorical label standardisation
# ---------------------------------------------------------------------------

def standardise_categories(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Normalise categorical string columns: strip whitespace, title-case.

    Operates on all object columns unless a subset is provided.
    """
    df = df.copy()
    cols = columns or _cat_cols(df)
    for col in cols:
        if df[col].dtype == object or isinstance(df[col].dtype, pd.StringDtype):
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .str.replace(r"\s+", "_", regex=True)
            )
    return df


# ---------------------------------------------------------------------------
# Default label construction
# ---------------------------------------------------------------------------

def _create_default_label_lending_club(
    df: pd.DataFrame, config: dict
) -> pd.DataFrame:
    """Map ``loan_status`` to a binary default flag.

    Uses the *default_values* / *non_default_values* lists from config.
    Any status not in either list is set to NaN so the row can be excluded
    from supervised training.
    """
    dl_config = config["preprocessing"]["default_label"]["lending_club"]
    default_vals = set(dl_config["default_values"])
    non_default_vals = set(dl_config["non_default_values"])

    df = df.copy()
    col = "loan_status"

    # standardise labels first
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    default_vals_norm = {v.lower().replace(" ", "_") for v in default_vals}
    non_default_vals_norm = {v.lower().replace(" ", "_") for v in non_default_vals}

    conditions = [
        df[col].isin(default_vals_norm),
        df[col].isin(non_default_vals_norm),
    ]
    choices = [1, 0]

    df["default_flag"] = np.select(conditions, choices, default=np.nan)
    n_mapped = df["default_flag"].notna().sum()
    n_unmapped = df["default_flag"].isna().sum()
    logger.info(
        "Binary default label created: %d mapped (%d default, %d non-default), %d unmapped",
        n_mapped,
        int((df["default_flag"] == 1).sum()),
        int((df["default_flag"] == 0).sum()),
        n_unmapped,
    )
    return df


def _create_default_label_home_credit(
    df: pd.DataFrame, config: dict
) -> pd.DataFrame:
    """Use the existing ``TARGET`` column as the default flag."""
    dl_config = config["preprocessing"]["default_label"]["home_credit"]
    target_col = dl_config["target_column"]

    df = df.copy()
    if target_col not in df.columns:
        raise KeyError(f"Expected target column '{target_col}' not found in DataFrame")

    df["default_flag"] = df[target_col].map(
        {dl_config["default_value"]: 1, dl_config["non_default_value"]: 0}
    )
    n_mapped = df["default_flag"].notna().sum()
    logger.info(
        "Binary default label created from '%s': %d mapped",
        target_col,
        n_mapped,
    )
    return df


def create_default_label(
    df: pd.DataFrame, config: dict, dataset: str = "lending_club"
) -> pd.DataFrame:
    """Factory that dispatches to the dataset-specific label builder."""
    if dataset == "lending_club":
        return _create_default_label_lending_club(df, config)
    elif dataset == "home_credit":
        return _create_default_label_home_credit(df, config)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


# ---------------------------------------------------------------------------
# Main preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess_data(
    df: pd.DataFrame,
    config_path: str,
    dataset: str | None = None,
    skip_cols_outlier: list[str] | None = None,
) -> pd.DataFrame:
    """Run the full preprocessing pipeline on a raw (ingested) DataFrame.

    Steps
    -----
    1. Remove duplicate rows.
    2. Standardise categorical string labels.
    3. Impute missing values (drop columns with > *max_null_fraction* nulls).
    4. Cap outliers (IQR method).
    5. Create binary default label.

    Parameters
    ----------
    df : pd.DataFrame
        Ingestion-stage DataFrame (e.g. output of ``ingest_data``).
    config_path : str
        Path to the project YAML configuration.
    dataset : str or None
        Dataset variant; falls back to config's ``dataset`` key.
    skip_cols_outlier : list of str, optional
        Column names to skip during outlier capping (e.g. binary flags).

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with a ``default_flag`` column added.
    """
    if skip_cols_outlier is None:
        skip_cols_outlier = ["default_flag"]

    config = _load_config(config_path)
    if dataset is None:
        dataset = config.get("dataset", "lending_club")

    pp_config = config["preprocessing"]

    logger.info("Starting preprocessing pipeline for dataset='%s'", dataset)
    logger.info("Input shape: %s", df.shape)

    # 1. Duplicates
    df = remove_duplicates(df)

    # 2. Standardise categories
    df = standardise_categories(df)

    # 3. Missing-value imputation
    df = impute_missing(
        df,
        max_null_fraction=pp_config["max_null_fraction"],
    )

    # 4. Outlier capping
    if pp_config.get("outlier_method") == "iqr":
        df = cap_outliers_iqr(
            df,
            multiplier=pp_config["outlier_multiplier"],
            skip_cols=skip_cols_outlier,
        )
    else:
        logger.warning("Unknown outlier_method '%s'; skipping capping", pp_config.get("outlier_method"))

    # 5. Default label
    df = create_default_label(df, config, dataset=dataset)

    # Drop rows with unmapped default_flag (cannot be used for supervised learning)
    before = len(df)
    df = df.dropna(subset=["default_flag"])
    n_dropped = before - len(df)
    if n_dropped > 0:
        logger.info("Dropped %d rows with unmapped default_flag", n_dropped)

    logger.info("Preprocessing complete. Output shape: %s", df.shape)
    return df
