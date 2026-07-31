"""Feature engineering building blocks for the IFRS 9 ECL model.

Provides
--------
- WoEBinner        : supervised Weight-of-Evidence binning with monotonic
                     constraint and IV reporting.
- RatioBuilder     : domain-ratio feature constructor.
- CategoricalEncoder: one-hot (XGBoost) and WOE (logistic) wrappers.
- MissingIndicator : appends binary missing flags.
- VintageSplitter  : time-based train / test / out-of-time splitting.
- build_features   : end-to-end pipeline that chains the above.
- build_and_split  : splits first, then fits the pipeline on train only.

Every transformer here is fit/transform aware.  ``build_features`` fits when
called without *transformers* and transforms only when handed the dict a
previous call returned, which is what keeps test and out-of-time rows from
influencing bin edges, ratio caps, or the one-hot vocabulary.
"""

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


# ============================================================================
# Columns that must never enter the feature matrix
# ============================================================================

#: Identifiers, dates and the raw label.  These are dropped from feature
#: engineering but re-attached afterwards, because the vintage split and the
#: default-label logic still need them.
IDENTIFIER_COLUMNS = [
    "loan_status",
    "issue_d",
    "earliest_cr_line",
    "last_pymnt_d",
    "last_credit_pull_d",
    "zip_code",
    "addr_state",
]

#: Fields only observed *after* origination — most of them only at or after
#: the default event itself.  Feeding these to a PD model lets it read the
#: outcome it is supposed to predict, so they are dropped outright.
POST_ORIGINATION_COLUMNS = [
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_amnt",
]


# ============================================================================
# WOE Binning
# ============================================================================


@dataclass
class WoEBin:
    """A single bin produced by ``WoEBinner``."""
    bin_label: str
    min_val: float | None
    max_val: float | None
    count: int
    n_events: int
    n_non_events: int
    event_rate: float
    woe: float
    iv: float


class WoEBinner:
    """Supervised Weight-of-Evidence binner with monotonicity support.

    Parameters
    ----------
    min_bins : int
        Minimum number of bins (default 3).
    max_bins : int
        Maximum number of bins (default 10).
    min_bin_size : float
        Minimum fraction of total samples in each bin (default 0.05).
    force_monotonic : bool
        If True, merge adjacent bins that break monotonicity (default True).
    iv_threshold_warn : float
        IV values above this threshold trigger a warning (default 0.5).
    """

    def __init__(
        self,
        min_bins: int = 3,
        max_bins: int = 10,
        min_bin_size: float = 0.05,
        force_monotonic: bool = True,
        iv_threshold_warn: float = 0.5,
    ):
        if min_bins < 2:
            raise ValueError("min_bins must be >= 2")
        if max_bins < min_bins:
            raise ValueError("max_bins must be >= min_bins")
        if not 0 < min_bin_size < 1:
            raise ValueError("min_bin_size must be in (0, 1)")

        self.min_bins = min_bins
        self.max_bins = max_bins
        self.min_bin_size = min_bin_size
        self.force_monotonic = force_monotonic
        self.iv_threshold_warn = iv_threshold_warn

        self.bins_: dict[str, list[WoEBin]] = {}
        self.iv_: dict[str, float] = {}
        self.fitted_ = False

    # ---- public API --------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEBinner":
        """Learn WOE bin boundaries from training data.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (numeric columns only).
        y : pd.Series
            Binary target (1 = event / default, 0 = non-event).
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a DataFrame")
        if not isinstance(y, pd.Series | np.ndarray):
            raise TypeError("y must be a Series or array-like")

        y = pd.Series(np.asarray(y).ravel(), index=X.index)
        if not y.isin([0, 1]).all():
            raise ValueError("y must be binary (0/1)")

        logger.info("Fitting WoEBinner on %d features", len(X.columns))

        self.bins_.clear()
        self.iv_.clear()

        for col in X.columns:
            self._fit_column(col, X[col], y)

        self.fitted_ = True
        logger.info("WoEBinner fit complete — %d features binned", len(X.columns))
        return self

    def transform(
        self,
        X: pd.DataFrame,
        woe_threshold: float = 0.02,
        return_bin_labels: bool = False,
    ) -> pd.DataFrame:
        """Map features to WOE values or bin labels.

        Parameters
        ----------
        X : pd.DataFrame
            Data to transform (must contain columns seen during ``fit``).
        woe_threshold : float
            Minimum IV for a feature to be included; weaker features are
            dropped.
        return_bin_labels : bool
            If True, return the bin label strings instead of WOE values.

        Returns
        -------
        pd.DataFrame
            Transformed features (one column per binned feature).
        """
        if not self.fitted_:
            raise RuntimeError("WoEBinner has not been fitted yet")

        result = {}
        for col in X.columns:
            if col not in self.bins_:
                logger.warning("Column '%s' not seen during fit; skipping", col)
                continue
            if self.iv_.get(col, 0.0) < woe_threshold:
                logger.debug("Skipping '%s' (IV=%.4f < threshold)", col, self.iv_.get(col, 0.0))
                continue

            result[col] = self._transform_column(col, X[col], return_bin_labels)

        out = pd.DataFrame(result, index=X.index)
        logger.info("Transformed %d features via WOE", len(out.columns))
        return out

    def summary(self) -> pd.DataFrame:
        """Return a DataFrame summarising bins and IV per feature."""
        rows = []
        for col, bins in self.bins_.items():
            for b in bins:
                rows.append({
                    "feature": col,
                    "bin": b.bin_label,
                    "count": b.count,
                    "n_events": b.n_events,
                    "n_non_events": b.n_non_events,
                    "event_rate": b.event_rate,
                    "woe": b.woe,
                    "iv": b.iv,
                    "feature_iv": self.iv_.get(col, 0.0),
                })
        return pd.DataFrame(rows)

    # ---- private fitting logic ---------------------------------------------

    def _fit_column(self, col: str, x: pd.Series, y: pd.Series) -> None:
        valid = x.notna() & y.notna()
        x_clean, y_clean = x[valid], y[valid]

        # initial fine-grained quantile binning
        n_bins = min(self.max_bins, x_clean.nunique())
        if n_bins < self.min_bins:
            logger.debug("Column '%s' has only %d unique values; using as-is", col, n_bins)
            bin_defs = self._bin_equispaced(x_clean, y_clean, n_bins)
        else:
            bin_defs = self._bin_quantile(x_clean, y_clean, n_bins)

        # convert dicts → WoEBin objects
        bins = [self._compute_bin_stats(b, x_clean, y_clean) for b in bin_defs]

        # merge small bins
        bins = self._merge_small_bins(bins, col)

        # enforce monotonicity
        if self.force_monotonic:
            bins = self._enforce_monotonic(bins, col, x_clean, y_clean)

        total_iv = sum(b.iv for b in bins)
        self.iv_[col] = total_iv
        self.bins_[col] = bins

        if total_iv > self.iv_threshold_warn:
            logger.warning("Feature '%s' has high IV = %.4f — possible target leakage", col, total_iv)

    @staticmethod
    def _bin_quantile(x: pd.Series, y: pd.Series, n_bins: int) -> list[dict]:
        """Create initial bins via quantile cuts."""
        # pd.qcut may fail if duplicates exist at quantile boundaries
        try:
            _, bin_edges = pd.qcut(x, q=n_bins, retbins=True, duplicates="drop")
        except ValueError:
            bin_edges = pd.interval_range(start=x.min(), end=x.max(), periods=n_bins + 1)
        return [{"min": bin_edges[i], "max": bin_edges[i + 1], "label": f"[{bin_edges[i]:.4f}, {bin_edges[i + 1]:.4f})"}
                for i in range(len(bin_edges) - 1)]

    @staticmethod
    def _bin_equispaced(x: pd.Series, y: pd.Series, n_bins: int) -> list[dict]:
        """Create initial bins with equal-width spacing."""
        bin_edges = np.linspace(x.min(), x.max(), n_bins + 1)
        bin_edges = np.unique(bin_edges)
        return [{"min": bin_edges[i], "max": bin_edges[i + 1], "label": f"[{bin_edges[i]:.4f}, {bin_edges[i + 1]:.4f})"}
                for i in range(len(bin_edges) - 1)]

    def _merge_small_bins(self, bins: list[WoEBin], col: str) -> list[WoEBin]:
        """Merge consecutive bins whose size is below *min_bin_size*."""
        if not bins:
            return bins
        total = sum(b.count for b in bins)
        merged = [bins[0]]
        for b in bins[1:]:
            last = merged[-1]
            if b.count / total < self.min_bin_size:
                # Merge this bin into the previous one
                merged[-1] = WoEBin(
                    bin_label=f"{last.min_val:.4f}–{b.max_val:.4f}",
                    min_val=last.min_val,
                    max_val=b.max_val,
                    count=last.count + b.count,
                    n_events=last.n_events + b.n_events,
                    n_non_events=last.n_non_events + b.n_non_events,
                    event_rate=(last.n_events + b.n_events) / max(last.count + b.count, 1),
                    woe=0.0,
                    iv=0.0,
                )
                logger.debug("Merged small bin into '%s'", merged[-1].bin_label)
            else:
                merged.append(b)
        return merged

    def _compute_bin_stats(self, bin_def: dict, x: pd.Series, y: pd.Series) -> WoEBin:
        mask = (x >= bin_def["min"]) & (x <= bin_def["max"])
        count = int(mask.sum())
        n_events = int(y[mask].sum())
        n_non_events = count - n_events
        event_rate = n_events / count if count > 0 else 0.0

        total_events = int(y.sum())
        total_non_events = len(y) - total_events

        # WOE = ln( (event% / total_events) / (non_event% / total_non_events) )
        # Adding a small epsilon to avoid division by zero
        eps = 1e-10
        dist_event = n_events / max(total_events, eps)
        dist_non_event = n_non_events / max(total_non_events, eps)
        woe = np.log(max(dist_event, eps) / max(dist_non_event, eps))

        # IV = (dist_event - dist_non_event) * WOE
        iv = (dist_event - dist_non_event) * woe
        iv = max(iv, 0.0)  # Clamp negative IV to 0

        if count == 0:
            woe, iv = 0.0, 0.0

        return WoEBin(
            bin_label=bin_def["label"],
            min_val=bin_def["min"],
            max_val=bin_def["max"],
            count=count,
            n_events=n_events,
            n_non_events=n_non_events,
            event_rate=event_rate,
            woe=woe,
            iv=iv,
        )

    @staticmethod
    def _infer_direction(bins: list[WoEBin]) -> int:
        """Infer the WOE trend direction: +1 rising, -1 falling.

        Decided by majority vote over adjacent steps rather than assumed, since
        risk genuinely rises with some drivers (utilisation, DTI, delinquency
        count) and falls with others (income, credit age).
        """
        diffs = [nxt.woe - cur.woe for cur, nxt in zip(bins, bins[1:], strict=False)]
        rising = sum(1 for d in diffs if d > 0)
        falling = sum(1 for d in diffs if d < 0)
        return 1 if rising >= falling else -1

    def _enforce_monotonic(
        self, bins: list[WoEBin], col: str, x: pd.Series, y: pd.Series
    ) -> list[WoEBin]:
        """Merge adjacent bins that break the feature's own monotonic WOE trend.

        The direction is inferred per feature.  Hard-coding a decreasing trend
        would collapse every rising-risk feature into a single bin, driving its
        IV to zero and silently dropping it from the model.
        """
        if len(bins) <= 2:
            return bins

        direction = self._infer_direction(bins)
        n_before = len(bins)

        changed = True
        while changed and len(bins) > 2:
            changed = False
            merged = [bins[0]]
            for curr in bins[1:]:
                prev = merged[-1]
                violates = (
                    (direction > 0 and curr.woe < prev.woe)
                    or (direction < 0 and curr.woe > prev.woe)
                )
                if violates:
                    merged[-1] = self._compute_bin_stats(
                        {
                            "min": prev.min_val,
                            "max": curr.max_val,
                            "label": f"{prev.min_val:.4f}–{curr.max_val:.4f}",
                        },
                        x, y,
                    )
                    changed = True
                else:
                    merged.append(curr)
            bins = merged

        if len(bins) != n_before:
            logger.debug(
                "'%s': enforced %s WOE trend, %d bins -> %d",
                col, "rising" if direction > 0 else "falling", n_before, len(bins),
            )
        return bins

    def _transform_column(
        self, col: str, x: pd.Series, return_bin_labels: bool
    ) -> pd.Series:
        """Map a single column's values to WOE or bin labels."""
        bins = self.bins_[col]
        result = pd.Series(np.nan, index=x.index, dtype=float if not return_bin_labels else object)

        for b in bins:
            if b.min_val is not None and b.max_val is not None:
                mask = (x >= b.min_val) & (x <= b.max_val)
            elif b.min_val is not None:
                mask = x >= b.min_val
            elif b.max_val is not None:
                mask = x <= b.max_val
            else:
                mask = pd.Series(False, index=x.index)

            if return_bin_labels:
                result[mask] = b.bin_label
            else:
                result[mask] = b.woe

        # Handle any values that fell outside all bins
        result.fillna(0.0 if not return_bin_labels else "OTHER", inplace=True)
        return result


# ============================================================================
# Ratio Builder
# ============================================================================


RATIO_DEFINITIONS = {
    "dti": {
        "numerator": "dti",
        "denominator": None,
    },
    "loan_to_income": {
        "numerator": "loan_amnt",
        "denominator": "annual_inc",
    },
    "revol_utilization": {
        "numerator": "revol_bal",
        "denominator": "annual_inc",
    },
    "total_acc_to_open_acc": {
        "numerator": "total_acc",
        "denominator": "open_acc",
    },
    "payment_to_income": {
        "numerator": "installment",
        "denominator": "annual_inc",
    },
}


class RatioBuilder:
    """Construct domain-ratio features from raw columns.

    Parameters
    ----------
    ratio_names : list of str, optional
        Which ratios to build.  If None, all pre-defined ratios are used.
    """

    def __init__(self, ratio_names: list[str] | None = None):
        self.ratio_names = ratio_names or list(RATIO_DEFINITIONS.keys())
        self.caps_: dict[str, tuple[float, float]] = {}
        self.fitted_ = False

    def build(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Append ratio columns to *df* (returns a new DataFrame).

        When *fit* is True the 1st/99th percentile caps are learned from *df*
        and stored.  When False the stored caps are re-applied, so test and OOT
        rows are capped at the training bounds rather than at their own
        quantiles.
        """
        df = df.copy()
        if fit:
            self.caps_ = {}
        for name in self.ratio_names:
            if name not in RATIO_DEFINITIONS:
                logger.warning("Unknown ratio '%s'; skipping", name)
                continue
            spec = RATIO_DEFINITIONS[name]
            num = spec["numerator"]
            den = spec["denominator"]

            if num not in df.columns:
                logger.warning("Numerator '%s' missing for ratio '%s'; skipping", num, name)
                continue

            if den is None:
                # Direct column — already a ratio
                df[name] = df[num]
            else:
                if den not in df.columns:
                    logger.warning("Denominator '%s' missing for ratio '%s'; skipping", den, name)
                    continue
                ratio_col = f"{name}_ratio"
                # Avoid division by zero
                df[ratio_col] = np.where(
                    df[den].abs() > 1e-12,
                    df[num] / df[den],
                    np.nan,
                )
                # Cap extreme values at the training bounds
                if fit:
                    self.caps_[ratio_col] = (
                        df[ratio_col].quantile(0.01),
                        df[ratio_col].quantile(0.99),
                    )
                bounds = self.caps_.get(ratio_col)
                if bounds is not None:
                    df[ratio_col] = df[ratio_col].clip(lower=bounds[0], upper=bounds[1])
                logger.debug("Built ratio '%s' (%s / %s)", ratio_col, num, den)

        if fit:
            self.fitted_ = True
        return df


# ============================================================================
# Categorical Encoder
# ============================================================================


class CategoricalEncoder:
    """Configurable categorical encoder supporting one-hot and WOE modes.

    Parameters
    ----------
    max_onehot_categories : int
        Maximum number of unique categories for one-hot encoding; beyond
        this, rare categories are grouped into "other".
    handle_unknown : str
        How to handle unknown categories during transform:
        ``"error"`` raises, ``"ignore"`` maps to all-zero.
    """

    def __init__(self, max_onehot_categories: int = 20, handle_unknown: str = "error"):
        self.max_onehot_categories = max_onehot_categories
        self.handle_unknown = handle_unknown
        self.onehot_encoder_: Any = None
        self.onehot_columns_: list[str] = []
        self.fitted_ = False

    def fit_onehot(self, df: pd.DataFrame, cat_cols: list[str]) -> "CategoricalEncoder":
        """Learn one-hot encoding vocabulary."""
        from sklearn.preprocessing import OneHotEncoder

        # Filter columns with too many categories
        cols_use = []
        for col in cat_cols:
            n_unique = df[col].nunique()
            if n_unique > self.max_onehot_categories:
                logger.warning(
                    "Column '%s' has %d categories > max=%d; rare categories will be infrequent",
                    col,
                    n_unique,
                    self.max_onehot_categories,
                )
            cols_use.append(col)

        if not cols_use:
            self.onehot_encoder_ = None
            self.onehot_columns_ = []
            self.fitted_ = True
            return self

        self.onehot_encoder_ = OneHotEncoder(
            handle_unknown="infrequent_if_exist" if self.handle_unknown == "ignore" else "error",
            max_categories=self.max_onehot_categories,
            min_frequency=int(0.01 * len(df)),  # at least 1% to keep a category
            sparse_output=False,
            dtype=np.int8,
        )
        self.onehot_encoder_.fit(df[cols_use])
        self.onehot_columns_ = cols_use
        self.fitted_ = True
        logger.info("OneHotEncoder fitted on %d categorical columns", len(cols_use))
        return self

    def transform_onehot(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply one-hot encoding and return the resulting DataFrame."""
        if not self.fitted_ or self.onehot_encoder_ is None:
            return df

        if not all(c in df.columns for c in self.onehot_columns_):
            missing = [c for c in self.onehot_columns_ if c not in df.columns]
            raise ValueError(f"Missing columns during transform: {missing}")

        encoded = self.onehot_encoder_.transform(df[self.onehot_columns_])
        col_names = self.onehot_encoder_.get_feature_names_out(self.onehot_columns_)
        encoded_df = pd.DataFrame(
            encoded, columns=col_names, index=df.index
        ).astype(np.int8)

        # Drop original cat columns and join encoded
        df = df.drop(columns=self.onehot_columns_)
        df = pd.concat([df, encoded_df], axis=1)
        return df


# ============================================================================
# Missing Indicator
# ============================================================================


class MissingIndicator:
    """Appends binary indicators for missing values in specified columns."""

    def __init__(self, suffix: str = "_missing"):
        self.suffix = suffix
        self.columns_: list[str] | None = None

    def build(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        fit: bool = True,
    ) -> pd.DataFrame:
        """Create ``<col>_missing`` flags for each specified column.

        On *fit* the column list is remembered so later splits produce exactly
        the same set of flags, even if a column happens to be complete there.
        """
        df = df.copy()
        if fit:
            self.columns_ = list(columns) if columns is not None else df.columns.tolist()

        cols = self.columns_ if self.columns_ is not None else (columns or df.columns.tolist())
        for col in cols:
            flag_col = f"{col}{self.suffix}"
            if col in df.columns:
                df[flag_col] = df[col].isna().astype(np.int8)
            else:
                df[flag_col] = np.int8(0)
        return df


# ============================================================================
# Vintage Splitter (time-based train / test / OOT)
# ============================================================================


class VintageSplitter:
    """Split data by origination vintage (time-based).

    Parameters
    ----------
    vintage_column : str
        Column containing the date or vintage label.
    train_fraction : float
        Fraction of data for training (starting from earliest vintage).
    test_fraction : float
        Fraction for validation.
    oot_fraction : float
        Fraction for out-of-time testing.
    """

    def __init__(
        self,
        vintage_column: str = "issue_d",
        train_fraction: float = 0.70,
        test_fraction: float = 0.15,
        oot_fraction: float = 0.15,
    ):
        eps = 1e-6
        if abs(train_fraction + test_fraction + oot_fraction - 1.0) > eps:
            raise ValueError("Fractions must sum to 1.0")
        self.vintage_column = vintage_column
        self.train_fraction = train_fraction
        self.test_fraction = test_fraction
        self.oot_fraction = oot_fraction

        self.train_vintages_: list = []
        self.test_vintages_: list = []
        self.oot_vintages_: list = []

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split *df* into train / test / OOT DataFrames.

        Returns
        -------
        (train_df, test_df, oot_df)
        """
        if self.vintage_column not in df.columns:
            raise KeyError(f"Vintage column '{self.vintage_column}' not found")

        # Sort by vintage and determine split points
        vintages = df[self.vintage_column].dropna().unique()
        vintages = sorted(vintages)

        n_total = len(vintages)
        n_train = max(1, int(self.train_fraction * n_total))
        n_test = max(1, int(self.test_fraction * n_total))

        self.train_vintages_ = vintages[:n_train]
        self.test_vintages_ = vintages[n_train : n_train + n_test]
        self.oot_vintages_ = vintages[n_train + n_test :]

        logger.info(
            "Vintage split — train: %d vintages (%s … %s), test: %d, OOT: %d",
            len(self.train_vintages_),
            self.train_vintages_[0],
            self.train_vintages_[-1],
            len(self.test_vintages_),
            len(self.oot_vintages_),
        )

        mask_train = df[self.vintage_column].isin(self.train_vintages_)
        mask_test = df[self.vintage_column].isin(self.test_vintages_)
        mask_oot = df[self.vintage_column].isin(self.oot_vintages_)

        return df[mask_train].copy(), df[mask_test].copy(), df[mask_oot].copy()


# ============================================================================
# End-to-end pipeline
# ============================================================================


def build_features(
    df: pd.DataFrame,
    config_path: str,
    dataset: str | None = None,
    target_col: str = "default_flag",
    fit_woe: bool = True,
    exclude_cols: list[str] | None = None,
    transformers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full feature-engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed data (output of ``preprocess_data``).
    config_path : str
        Path to YAML config.
    dataset : str or None
        Dataset variant (default from config).
    target_col : str
        Name of the binary target column.
    fit_woe : bool
        If True, fit the WoEBinner on *df*.  Ignored when *transformers* is
        supplied, since that path is transform-only by definition.
    exclude_cols : list of str, optional
        Identifier / date columns held out of feature engineering and
        re-attached afterwards.  Defaults to ``IDENTIFIER_COLUMNS``.
        ``POST_ORIGINATION_COLUMNS`` are always dropped on top of these and are
        *not* re-attached — they leak the outcome.
    transformers : dict, optional
        The dict returned by a previous ``build_features`` call.  When given,
        the fitted WoE bins, ratio caps, missing-flag columns and one-hot
        vocabulary are reused instead of being re-learned, and the output is
        reindexed to the training feature columns.  This is what makes it safe
        to featurise test / OOT rows.

    Returns
    -------
    dict with keys:
        - "features": transformed DataFrame (features + target + identifiers)
        - "woe_binner": fitted WoEBinner instance
        - "ratio_builder": RatioBuilder instance
        - "cat_encoder": CategoricalEncoder instance
        - "missing_indicator": MissingIndicator instance
        - "feature_columns": engineered feature column names (no target/ids)
        - "config": loaded config dict
    """
    if exclude_cols is None:
        exclude_cols = list(IDENTIFIER_COLUMNS)

    config = _load_config(config_path)
    if dataset is None:
        dataset = config.get("dataset", "lending_club")

    fe_config = config["feature_engineering"]
    reuse = transformers is not None
    mode = "transform" if reuse else "fit"
    logger.info(
        "Starting feature engineering pipeline for dataset='%s' (%s mode)", dataset, mode
    )
    logger.info("Input shape: %s", df.shape)

    # Separate target and protected columns
    target = df[target_col].copy() if target_col in df.columns else None
    id_cols = [c for c in exclude_cols if c in df.columns]
    leak_cols = [c for c in POST_ORIGINATION_COLUMNS if c in df.columns]
    if leak_cols:
        logger.info(
            "Dropping %d post-origination column(s) to avoid target leakage: %s",
            len(leak_cols),
            leak_cols,
        )

    # Isolate feature columns only
    feature_df = df.drop(
        columns=[target_col] + id_cols + leak_cols, errors="ignore"
    ).copy()

    # 1. Ratio features
    ratio_builder = (
        transformers["ratio_builder"] if reuse
        else RatioBuilder(ratio_names=fe_config.get("ratios"))
    )
    feature_df = ratio_builder.build(feature_df, fit=not reuse)

    # 2. Missing indicators
    missing_indicator = transformers["missing_indicator"] if reuse else MissingIndicator()
    feature_df = missing_indicator.build(feature_df, fit=not reuse)

    # 3. Separate numeric and categorical
    num_cols = list(feature_df.select_dtypes(include=[np.number]).columns)
    cat_cols = list(feature_df.select_dtypes(include=["object", "category"]).columns)

    # 4. WOE binning on numeric features
    woe_cfg = fe_config.get("woe", {})
    woe_binner = (
        transformers["woe_binner"] if reuse
        else WoEBinner(
            min_bins=woe_cfg.get("min_bins", 3),
            max_bins=woe_cfg.get("max_bins", 10),
            min_bin_size=woe_cfg.get("min_bin_size", 0.05),
            force_monotonic=woe_cfg.get("force_monotonic", True),
            iv_threshold_warn=woe_cfg.get("iv_threshold_warn", 0.5),
        )
    )

    if not reuse and fit_woe and target is not None and len(num_cols) > 0:
        valid_idx = target.notna() & (target != -1)
        woe_binner.fit(feature_df[num_cols].loc[valid_idx], target[valid_idx].astype(int))

    if woe_binner.fitted_ and len(num_cols) > 0:
        known = [c for c in num_cols if c in woe_binner.bins_]
        woe_features = woe_binner.transform(feature_df[known], woe_threshold=0.02)
        for col in woe_features.columns:
            feature_df[col] = woe_features[col]
        logger.info("WOE transformation applied to %d numeric features", len(woe_features.columns))
    elif len(num_cols) > 0:
        logger.warning("WoEBinner not fitted; skipping WOE transformation")

    # 5. Categorical encoding (one-hot)
    encode_cfg = fe_config.get("encoding", {})
    cat_encoder = (
        transformers["cat_encoder"] if reuse
        else CategoricalEncoder(
            max_onehot_categories=encode_cfg.get("max_onehot_categories", 20),
            handle_unknown=encode_cfg.get("handle_unknown", "error"),
        )
    )
    if not reuse and cat_cols:
        cat_encoder.fit_onehot(feature_df, cat_cols)
    if cat_encoder.fitted_:
        feature_df = cat_encoder.transform_onehot(feature_df)

    # Align to the training feature set so every split has identical columns
    if reuse and transformers.get("feature_columns") is not None:
        expected = transformers["feature_columns"]
        extra = [c for c in feature_df.columns if c not in expected]
        if extra:
            logger.debug("Dropping %d column(s) unseen at fit time: %s", len(extra), extra)
        feature_df = feature_df.reindex(columns=expected, fill_value=0)

    feature_columns = list(feature_df.columns)

    # Re-attach target and identifier columns (needed for splitting / labelling)
    if target is not None:
        feature_df[target_col] = target
    for col in id_cols:
        feature_df[col] = df[col]

    logger.info("Feature engineering complete. Output shape: %s", feature_df.shape)
    return {
        "features": feature_df,
        "woe_binner": woe_binner,
        "ratio_builder": ratio_builder,
        "cat_encoder": cat_encoder,
        "missing_indicator": missing_indicator,
        "feature_columns": feature_columns,
        "config": config,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def split_data(
    df: pd.DataFrame,
    config_path: str,
    dataset: str | None = None,
    target_col: str = "default_flag",
    vintage_column: str = "issue_d",
) -> dict[str, Any]:
    """Split feature-engineered data into train / test / OOT by vintage.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered DataFrame (output of ``build_features``,
        or a DataFrame containing the vintage column and target).
    config_path : str
        Path to YAML config.
    dataset : str or None
        Dataset variant (default from config).
    target_col : str
        Name of the binary target column.
    vintage_column : str
        Column containing origination date for time-based splitting.

    Returns
    -------
    dict with keys: X_train, X_test, X_oot, y_train, y_test, y_oot,
                    train_df, test_df, oot_df, vintage_splitter
    """
    train_df, test_df, oot_df = split_frame(
        df, config_path, vintage_column=vintage_column
    )

    y_train = train_df[target_col].values if target_col in train_df.columns else None
    y_test = test_df[target_col].values if target_col in test_df.columns else None
    y_oot = oot_df[target_col].values if target_col in oot_df.columns else None

    drop_cols = [target_col] + IDENTIFIER_COLUMNS + POST_ORIGINATION_COLUMNS
    X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns], errors="ignore")
    X_test = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns], errors="ignore")
    X_oot = oot_df.drop(columns=[c for c in drop_cols if c in oot_df.columns], errors="ignore")

    logger.info(
        "Data split: train=%d, test=%d, oot=%d",
        len(X_train), len(X_test), len(X_oot),
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_oot": X_oot,
        "y_train": y_train,
        "y_test": y_test,
        "y_oot": y_oot,
        "train_df": train_df,
        "test_df": test_df,
        "oot_df": oot_df,
    }


def split_frame(
    df: pd.DataFrame,
    config_path: str,
    vintage_column: str = "issue_d",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train / test / OOT frames by origination vintage.

    Falls back to a positional (still time-ordered) split when the vintage
    column is absent.  Returns the frames untouched — no columns are dropped —
    so this can be applied *before* feature engineering.
    """
    config = _load_config(config_path)
    split_config = config.get("split", {})
    vintage_col = split_config.get("vintage_column", vintage_column)

    train_frac = split_config.get("train_fraction", 0.70)
    test_frac = split_config.get("test_fraction", 0.15)
    oot_frac = split_config.get("oot_fraction", 0.15)

    if vintage_col not in df.columns:
        logger.warning(
            "Vintage column '%s' not found; falling back to positional split",
            vintage_col,
        )
        total = len(df)
        train_df = df.iloc[: int(total * train_frac)]
        test_df = df.iloc[int(total * train_frac) : int(total * (train_frac + test_frac))]
        oot_df = df.iloc[int(total * (train_frac + test_frac)) :]
    else:
        splitter = VintageSplitter(
            vintage_column=vintage_col,
            train_fraction=train_frac,
            test_fraction=test_frac,
            oot_fraction=oot_frac,
        )
        train_df, test_df, oot_df = splitter.split(df)

    return train_df, test_df, oot_df


def build_and_split(
    df: pd.DataFrame,
    config_path: str,
    dataset: str | None = None,
    target_col: str = "default_flag",
) -> dict[str, Any]:
    """Split first, then fit the feature pipeline on the training split only.

    This is the leakage-safe counterpart to calling ``build_features`` on the
    whole frame and splitting afterwards: WoE bin edges, ratio caps and the
    one-hot vocabulary are learned from train alone, then applied to test and
    OOT.  Column alignment across the three splits is guaranteed by
    ``build_features``' reindex step.

    Returns the same keys as ``split_data``, plus ``"build_result"`` (the
    fitted transformers) and ``"features"`` (all three splits concatenated,
    for downstream stages that want the full engineered frame).
    """
    config = _load_config(config_path)
    if dataset is None:
        dataset = config.get("dataset", "lending_club")

    train_raw, test_raw, oot_raw = split_frame(df, config_path)
    logger.info(
        "Vintage split before feature fitting: train=%d, test=%d, oot=%d",
        len(train_raw), len(test_raw), len(oot_raw),
    )

    build_result = build_features(
        train_raw, config_path, dataset=dataset, target_col=target_col
    )

    def _transform(raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return build_result["features"].iloc[0:0].copy()
        return build_features(
            raw,
            config_path,
            dataset=dataset,
            target_col=target_col,
            transformers=build_result,
        )["features"]

    train_df = build_result["features"]
    test_df = _transform(test_raw)
    oot_df = _transform(oot_raw)

    feature_columns = build_result["feature_columns"]

    def _y(frame: pd.DataFrame):
        return frame[target_col].values if target_col in frame.columns else None

    result = {
        "X_train": train_df[feature_columns],
        "X_test": test_df[feature_columns],
        "X_oot": oot_df[feature_columns],
        "y_train": _y(train_df),
        "y_test": _y(test_df),
        "y_oot": _y(oot_df),
        "train_df": train_df,
        "test_df": test_df,
        "oot_df": oot_df,
        "feature_columns": feature_columns,
        "build_result": build_result,
        "features": pd.concat([train_df, test_df, oot_df], ignore_index=True),
    }
    logger.info(
        "Feature pipeline fitted on train only — %d feature columns",
        len(feature_columns),
    )
    return result


def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)
