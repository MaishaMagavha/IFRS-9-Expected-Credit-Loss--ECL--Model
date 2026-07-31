import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ECLEngine:
    """IFRS 9 Expected Credit Loss calculation engine.

    Handles staging (Stage 1/2/3), lifetime PD extension via constant
    hazard rate, discounted lifetime ECL, portfolio aggregation, and
    period-over-period movement analysis.
    """

    def __init__(self, config: dict):
        staging = config.get("staging_rules", config)
        self.sicr_pd_multiplier = staging["sicr_pd_multiplier"]
        self.sicr_dpd_threshold = staging["sicr_dpd_threshold"]
        self.default_dpd_threshold = staging["default_dpd_threshold"]

    # ------------------------------------------------------------------
    #  Staging
    # ------------------------------------------------------------------

    def assign_stages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign IFRS 9 stages {1, 2, 3} based on SICR and default criteria.

        Required columns:
            pd_12m, pd_at_origination, days_past_due

        Optional columns (used if present):
            default_flag
        """
        result = df.copy()

        sicr_pd = (
            result["pd_12m"]
            >= result["pd_at_origination"] * self.sicr_pd_multiplier
        )
        sicr_dpd = result["days_past_due"] >= self.sicr_dpd_threshold
        sicr = sicr_pd | sicr_dpd

        default = result["days_past_due"] >= self.default_dpd_threshold
        if "default_flag" in result.columns:
            default = default | result["default_flag"].astype(bool)

        result["stage"] = 1
        result.loc[sicr & ~default, "stage"] = 2
        result.loc[default, "stage"] = 3

        return result

    # ------------------------------------------------------------------
    #  PD helpers
    # ------------------------------------------------------------------

    def compute_12m_pd(self, df: pd.DataFrame) -> pd.Series:
        """Return the 12-month PD column, clipped to [0, 1]."""
        return df["pd_12m"].clip(0.0, 1.0)

    def extend_pd_to_lifetime(
        self,
        pd_12m: np.ndarray,
        remaining_term_months: np.ndarray,
    ) -> np.ndarray:
        """Extend 12-month PD to lifetime using a constant hazard rate.

        lifetime_PD = 1 - (1 - pd_12m) ** term_years
        term_years is floored to a minimum of 1.
        When term_years == 1, returns pd_12m directly to avoid
        floating-point drift from the identity 1 - (1 - x)**1.
        """
        pd_12m = np.clip(pd_12m, 0.0, 1.0)
        term_years = np.maximum(remaining_term_months / 12.0, 1.0)
        lifetime_pd = np.where(
            term_years <= 1.0,
            pd_12m,
            1.0 - np.power(1.0 - pd_12m, term_years),
        )
        return np.clip(lifetime_pd, 0.0, 1.0)

    def compute_lifetime_pd(self, df: pd.DataFrame) -> pd.Series:
        """Add lifetime PD column to a DataFrame."""
        pd_12m = df["pd_12m"].clip(0.0, 1.0)
        term_years = np.maximum(
            df.get("remaining_term_months", df.get("remaining_term_years", 12)) / 12.0,
            1.0,
        )
        lifetime_pd = np.where(
            term_years <= 1.0,
            pd_12m,
            1.0 - np.power(1.0 - pd_12m, term_years),
        )
        return pd.Series(np.clip(lifetime_pd, 0.0, 1.0), index=df.index)

    # ------------------------------------------------------------------
    #  ECL computation
    # ------------------------------------------------------------------

    def compute_ecl(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute ECL per account.

        Stage 1 (12-month ECL):
            ecl = pd_12m * lgd * ead

        Stage 2/3 (lifetime ECL, discounted at EIR):
            For each future year t:
                marginal_pd_t = (1 - pd_12m)^(t-1) * pd_12m
                shortfall_t    = marginal_pd_t * lgd * ead
                discounted_t   = shortfall_t / (1 + eir)^t
            lifetime ecl = sum(discounted_t for t = 1 .. term_years)

        Edge cases:
            - ecl never exceeds ead (hard ceiling)
            - if remaining_term_months <= 0, treated as 1 year
            - pd / lgd clipped to [0, 1]; ead clipped to >= 0
        """
        result = df.copy()

        pd_12m = result["pd_12m"].clip(0.0, 1.0).values
        lgd = result["lgd"].clip(0.0, 1.0).values
        ead = result["ead"].clip(lower=0.0).values
        eir = result["eir"].fillna(0.0).values
        term_months = result["remaining_term_months"].values
        term_years = np.maximum(term_months / 12.0, 1.0)
        stage = result["stage"].values

        result["horizon"] = np.where(stage == 1, "12m", "lifetime")

        # -- Stage 1 (12-month ECL, undiscounted) --
        ecl_12m = pd_12m * lgd * ead

        # -- Stage 2/3 (lifetime ECL, discounted) --
        max_term = int(term_years.max()) + 1
        discounted = np.zeros(len(result))

        for t in range(1, max_term + 1):
            mask = term_years >= t
            if not mask.any():
                break
            survival = np.power(1.0 - pd_12m, t - 1)
            marginal_pd = survival * pd_12m
            shortfall = marginal_pd * lgd * ead
            discount_factor = np.power(1.0 + eir, t)
            discounted += np.where(mask, shortfall / discount_factor, 0.0)

        result["pd_lifetime"] = np.where(
            term_years <= 1.0,
            pd_12m,
            1.0 - np.power(1.0 - pd_12m, term_years),
        )
        result["ecl"] = np.where(stage == 1, ecl_12m, discounted)

        # Hard ceiling: ECL never exceeds EAD
        result["ecl"] = np.minimum(result["ecl"], ead)

        return result

    # ------------------------------------------------------------------
    #  Portfolio aggregation
    # ------------------------------------------------------------------

    def aggregate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate ECL by stage.

        Returns a DataFrame with columns:
            stage, total_ecl, count, mean_pd, mean_lgd, mean_ead
        """
        grouped = df.groupby("stage", as_index=False).agg(
            total_ecl=("ecl", "sum"),
            count=("ecl", "count"),
            mean_pd=("pd_12m", "mean"),
            mean_lgd=("lgd", "mean"),
            mean_ead=("ead", "mean"),
        )
        return grouped

    # ------------------------------------------------------------------
    #  Movement analysis (ECL bridge)
    # ------------------------------------------------------------------

    def movement_analysis(
        self,
        previous_df: pd.DataFrame,
        current_df: pd.DataFrame,
    ) -> dict[str, float]:
        """Decompose the total ECL change into volume, rate, and other.

        Uses account-level merging to isolate:
            volume : change driven by EAD movement (holding rate constant)
            rate   : change driven by parameter shifts (PD / LGD / EIR)
            other  : residual that ensures components sum to total_movement

        Returns a dict with keys:
            total_movement, volume, rate, other
        """
        merged = previous_df.merge(
            current_df,
            on="account_id",
            how="outer",
            suffixes=("_prev", "_curr"),
            indicator=True,
        )

        for col in ["ecl", "ead", "pd_12m", "lgd"]:
            merged[f"{col}_prev"] = merged[f"{col}_prev"].fillna(0.0)
            merged[f"{col}_curr"] = merged[f"{col}_curr"].fillna(0.0)

        total_movement = merged["ecl_curr"].sum() - merged["ecl_prev"].sum()

        # Unit rate (ECL per unit of EAD) for each account
        safe_ead_prev = merged["ead_prev"].replace(0, np.nan)
        safe_ead_curr = merged["ead_curr"].replace(0, np.nan)

        prev_rate = (merged["ecl_prev"] / safe_ead_prev).fillna(0.0)
        curr_rate = (merged["ecl_curr"] / safe_ead_curr).fillna(0.0)

        volume = ((merged["ead_curr"] - merged["ead_prev"]) * prev_rate).sum()
        rate = (merged["ead_curr"] * (curr_rate - prev_rate)).sum()
        other = total_movement - volume - rate

        return {
            "total_movement": total_movement,
            "volume": volume,
            "rate": rate,
            "other": other,
        }
