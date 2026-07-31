"""Exposure at Default (EAD) model for IFRS 9 ECL calculations.

Provides
--------
- EADModelTrainer : estimates CCF for revolving products and computes
  EAD using product-type branching logic.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class EADModelTrainer:
    """Exposure at Default (EAD) estimation model.

    For term / installment loans EAD equals the outstanding balance.
    For revolving / credit-card facilities EAD = drawn +  CCF × undrawn,
    where the CCF (Credit Conversion Factor) is estimated from historical
    defaulted accounts.

    Parameters
    ----------
    config : dict
        Configuration dictionary.  Expected keys:

        - ``ccf_min`` : float, lower bound for estimated CCF (default 0.0).
        - ``ccf_max`` : float, upper bound for estimated CCF (default 1.0).
        - ``ead_tolerance`` : float, maximum allowable relative excess of
          EAD over the original limit before a warning is raised
          (default 0.05, i.e. 5 %).
    """

    # ------------------------------------------------------------------
    # Public attributes
    # ------------------------------------------------------------------
    ccf_: float
    """Estimated Credit Conversion Factor (only meaningful after *fit*)."""

    fitted_: bool
    """Whether the model has been fitted."""

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def __init__(self, config: dict):
        self.config = config
        self.ccf_ = np.nan
        self.fitted_ = False

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame,
    ) -> "EADModelTrainer":
        """Estimate the Credit Conversion Factor from historical defaults.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain the following columns:

            - ``product_type``         : ``"term"`` or ``"revolving"``.
            - ``drawn_before_default`` : drawn balance just before default.
            - ``undrawn_limit``        : undrawn commitment amount.
            - ``ead_at_default``       : observed exposure at default.

        Only rows where ``product_type == "revolving"`` are used for
        CCF estimation.

        CCF = mean( (ead_at_default - drawn_before_default) / undrawn_limit ),
        clipped to [ccf_min, ccf_max] from the config.

        Returns
        -------
        EADModelTrainer
            Fitted instance.
        """
        _validate_fit_columns(df)

        ccf_min = self.config.get("ccf_min", 0.0)
        ccf_max = self.config.get("ccf_max", 1.0)

        revolving = df[df["product_type"].str.lower() == "revolving"].copy()

        if len(revolving) == 0:
            logger.warning("No revolving accounts in fit data; using default CCF=%.4f", ccf_min)
            self.ccf_ = ccf_min
        else:
            ratio = (
                (revolving["ead_at_default"] - revolving["drawn_before_default"])
                / revolving["undrawn_limit"].replace(0, np.nan)
            )
            valid = ratio.notna() & np.isfinite(ratio)
            n_valid = valid.sum()

            if n_valid == 0:
                logger.warning(
                    "No valid CCF observations after filtering; using default CCF=%.4f",
                    ccf_min,
                )
                self.ccf_ = ccf_min
            else:
                raw_ccf = ratio[valid].mean()
                self.ccf_ = np.clip(raw_ccf, ccf_min, ccf_max)
                logger.info(
                    "CCF estimated from %d accounts: raw=%.6f clipped=[%.4f, %.4f] → %.6f",
                    n_valid,
                    raw_ccf,
                    ccf_min,
                    ccf_max,
                    self.ccf_,
                )

        self.fitted_ = True
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Compute EAD for each row based on product type.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain:

            - ``product_type``       : ``"term"`` or ``"revolving"``.
            - ``outstanding_balance``: current outstanding balance (term).
            - ``drawn_balance``      : drawn portion (revolving).
            - ``undrawn_limit``      : undrawn commitment (revolving).
            - ``original_limit``     : total original credit limit
              (used for validation).

        Returns
        -------
        pd.Series
            Estimated EAD values (non-negative).
        """
        if not self.fitted_:
            raise RuntimeError("EADModelTrainer must be fitted before calling predict")

        _validate_predict_columns(df)

        product = df["product_type"].str.lower()

        mask_term = product == "term"
        mask_rev = product == "revolving"

        if not mask_term.any() and not mask_rev.any():
            raise ValueError(
                "product_type must contain 'term' and/or 'revolving' values"
            )

        ead = pd.Series(np.nan, index=df.index, dtype=np.float64)

        ead.loc[mask_term] = df.loc[mask_term, "outstanding_balance"].values.astype(np.float64)
        ead.loc[mask_rev] = (
            df.loc[mask_rev, "drawn_balance"].values.astype(np.float64)
            + self.ccf_ * df.loc[mask_rev, "undrawn_limit"].values.astype(np.float64)
        )

        ead = ead.clip(lower=0.0)

        self._validate_ead(ead, df)

        return ead

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Serialize the fitted model with *joblib*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, str(path))
        logger.info("EADModelTrainer saved to %s", path)

    @staticmethod
    def load(path: str | Path) -> "EADModelTrainer":
        """Deserialize a previously saved model."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"EADModelTrainer file not found: {path}")
        model = joblib.load(str(path))
        if not isinstance(model, EADModelTrainer):
            raise TypeError(f"Loaded object is not an EADModelTrainer: {type(model)}")
        logger.info("EADModelTrainer loaded from %s", path)
        return model

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_ead(ead: pd.Series, df: pd.DataFrame) -> None:
        """Apply post-prediction sanity checks on EAD values."""
        if (ead < 0).any():
            n_neg = (ead < 0).sum()
            logger.warning("%d EAD value(s) are negative — clipped to 0", n_neg)

        tol = 0.05
        if "original_limit" in df.columns:
            limit = df["original_limit"].astype(np.float64)
            excess = (ead - limit) / limit.replace(0, np.nan)
            excessive = excess.notna() & (excess > tol)
            n_excessive = excessive.sum()
            if n_excessive > 0:
                logger.warning(
                    "%d EAD value(s) exceed original limit by more than %.0f%%",
                    n_excessive,
                    tol * 100,
                )


# ============================================================================
# Column validation helpers
# ============================================================================


def _validate_fit_columns(df: pd.DataFrame) -> None:
    required = {"product_type", "drawn_before_default", "undrawn_limit", "ead_at_default"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"DataFrame missing required fit columns: {missing}")


def _validate_predict_columns(df: pd.DataFrame) -> None:
    required = {"product_type", "outstanding_balance", "drawn_balance", "undrawn_limit"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"DataFrame missing required predict columns: {missing}")
