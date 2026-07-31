import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit

logger = logging.getLogger(__name__)


class MacroOverlay:
    def __init__(self, config: dict):
        self.config = config
        self.macro_data: pd.DataFrame | None = None
        self.segment_regressions: dict[str, sm.regression.linear_model.RegressionResultsWrapper] = {}
        self.scenario_multipliers: dict[str, dict[str, float]] = {}
        self.blended_df: pd.DataFrame | None = None
        self._fitted = False

    def load_macro_data(self, path: str) -> pd.DataFrame:
        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Macro data file not found: {path}")
        df = pd.read_csv(path_obj)
        df["date"] = pd.to_datetime(df["date"])
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)
        required = {"gdp_growth", "unemployment_rate", "interest_rate"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Macro data missing required columns: {missing}")
        self.macro_data = df
        logger.info("Loaded macro data: %s rows, date range %s to %s", len(df), df["date"].min(), df["date"].max())
        return df

    def fit_segment_regression(
        self, segment_historical_df: pd.DataFrame
    ) -> sm.regression.linear_model.RegressionResultsWrapper:
        segment_name = segment_historical_df.get("segment", "default").iloc[0] if "segment" in segment_historical_df.columns else "default"
        if self.macro_data is None:
            raise RuntimeError("Macro data not loaded. Call load_macro_data first.")

        if "date" in segment_historical_df.columns:
            merged = segment_historical_df.merge(self.macro_data, on="date", how="inner")
        else:
            if len(self.macro_data) != len(segment_historical_df):
                raise ValueError("segment_historical_df must have a 'date' column or same length as macro_data")
            merged = segment_historical_df.copy()
            for col in ["gdp_growth", "unemployment_rate", "interest_rate"]:
                merged[col] = self.macro_data[col].values

        required_cols = {"default_rate", "gdp_growth", "unemployment_rate", "interest_rate"}
        missing = required_cols - set(merged.columns)
        if missing:
            raise ValueError(f"segment_historical_df missing required columns: {missing}")

        merged = merged.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["default_rate", "gdp_growth", "unemployment_rate", "interest_rate"]
        )

        dr = merged["default_rate"].values
        dr = np.clip(dr, 1e-6, 1 - 1e-6)
        y = logit(dr)
        X = merged[["gdp_growth", "unemployment_rate", "interest_rate"]].values
        X = sm.add_constant(X)
        model = sm.OLS(y, X)
        results = model.fit()

        self.segment_regressions[segment_name] = results
        self._fitted = True
        logger.info(
            "Fitted regression for segment '%s': R²=%.4f, params=%s",
            segment_name, results.rsquared, dict(zip(["const", "gdp_growth", "unemployment_rate", "interest_rate"], results.params, strict=False)),
        )
        return results

    def compute_scenario_multipliers(self) -> dict[str, dict[str, float]]:
        if not self._fitted:
            raise RuntimeError("No regression fitted. Call fit_segment_regression first.")

        scenario_projections = self.config.get("macro_scenarios", {}).get("scenario_projections", {})
        if not scenario_projections:
            raise ValueError("No scenario_projections found in config")

        variables = self.config.get("macro_scenarios", {}).get("variables", ["gdp_growth", "unemployment_rate", "interest_rate"])

        multipliers: dict[str, dict[str, float]] = {}

        for segment_name, results in self.segment_regressions.items():
            segment_mult = {}
            baseline_dr = None
            coef = results.params
            for scenario_name, projections in scenario_projections.items():
                forecast_values = []
                for v in variables:
                    vals = projections.get(v, [0.0])
                    forecast_values.append(np.mean(vals))
                X_scenario = np.array([[1.0] + forecast_values])
                logit_pred = X_scenario @ coef
                dr_pred = expit(logit_pred).item()
                segment_mult[scenario_name] = dr_pred
                if scenario_name == "baseline":
                    baseline_dr = dr_pred

            if baseline_dr is not None and baseline_dr > 0:
                for scenario_name in list(segment_mult.keys()):
                    segment_mult[scenario_name] = segment_mult[scenario_name] / baseline_dr
            else:
                for scenario_name in list(segment_mult.keys()):
                    segment_mult[scenario_name] = 1.0

            multipliers[segment_name] = segment_mult

        self.scenario_multipliers = multipliers
        logger.info("Computed scenario multipliers: %s", multipliers)
        return multipliers

    def apply_overlay(self, df: pd.DataFrame, segment_column: str = "segment") -> pd.DataFrame:
        if not self.scenario_multipliers:
            raise RuntimeError("Scenario multipliers not computed. Call compute_scenario_multipliers first.")

        df = df.copy()
        for scenario_name in self.config.get("macro_scenarios", {}).get("scenario_projections", {}).keys():
            col = f"pd_macro_{scenario_name}"
            if col in df.columns:
                continue
            df[col] = 0.0

        if segment_column in df.columns:
            for segment in df[segment_column].unique():
                if segment not in self.scenario_multipliers:
                    logger.warning("No multiplier for segment '%s', using 1.0", segment)
                    multipliers = {s: 1.0 for s in self.config.get("macro_scenarios", {}).get("scenario_projections", {}).keys()}
                else:
                    multipliers = self.scenario_multipliers[segment]

                mask = df[segment_column] == segment
                for scenario_name, mult in multipliers.items():
                    col = f"pd_macro_{scenario_name}"
                    pd_col = next((c for c in ["pd_12m", "pd_lifetime", "pd"] if c in df.columns), None)
                    if pd_col is not None:
                        df.loc[mask, col] = df.loc[mask, pd_col] * mult
                    else:
                        df.loc[mask, col] = mult
        else:
            segment = "default"
            multipliers = self.scenario_multipliers.get(segment, {})
            for scenario_name, mult in multipliers.items():
                col = f"pd_macro_{scenario_name}"
                pd_col = next((c for c in ["pd_12m", "pd_lifetime", "pd"] if c in df.columns), None)
                if pd_col is not None:
                    df[col] = df[pd_col] * mult
                else:
                    df[col] = mult

        logger.info("Applied macro overlay for %s segments", len(self.scenario_multipliers))
        return df

    def blend_scenarios(self, df: pd.DataFrame) -> pd.DataFrame:
        weights = self.config.get("macro_scenarios", {}).get("weights", {})
        if not weights:
            raise ValueError("No scenario weights found in config")

        df = df.copy()
        scenario_names = list(self.config.get("macro_scenarios", {}).get("scenario_projections", {}).keys())
        blended = pd.Series(0.0, index=df.index)

        for scenario_name in scenario_names:
            col = f"pd_macro_{scenario_name}"
            w = weights.get(scenario_name, 0.0)
            if col in df.columns:
                blended += w * df[col]
            else:
                logger.warning("Column '%s' not found, using 0", col)

        df["pd_blended"] = blended
        df["pd_blended"] = df["pd_blended"].clip(0.0, 1.0)
        self.blended_df = df
        logger.info("Blended scenarios with weights: %s", weights)
        return df

    def validate_scenarios(self) -> bool:
        weights = self.config.get("macro_scenarios", {}).get("weights", {})
        total_weight = sum(weights.values())
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(f"Scenario weights sum to {total_weight}, expected 1.0")

        if not self.scenario_multipliers:
            logger.warning("No multipliers computed yet, skipping downturn >= baseline check")
            return True

        for segment, mults in self.scenario_multipliers.items():
            baseline = mults.get("baseline", 1.0)
            downturn = mults.get("downturn", 0.0)
            if downturn < baseline - 1e-6:
                raise ValueError(
                    f"Segment '{segment}': downturn multiplier ({downturn:.4f}) "
                    f"is less than baseline multiplier ({baseline:.4f})"
                )

        logger.info("Scenario validation passed")
        return True

    def save(self, path: str) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "config": self.config,
            "macro_data": self.macro_data,
            "segment_regressions": self.segment_regressions,
            "scenario_multipliers": self.scenario_multipliers,
            "blended_df": self.blended_df,
            "_fitted": self._fitted,
        }
        with open(path_obj, "wb") as f:
            pickle.dump(state, f)
        logger.info("MacroOverlay saved to %s", path)

    def load(self, path: str) -> "MacroOverlay":
        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"MacroOverlay file not found: {path}")
        with open(path_obj, "rb") as f:
            state = pickle.load(f)
        obj = MacroOverlay(state["config"])
        obj.macro_data = state["macro_data"]
        obj.segment_regressions = state["segment_regressions"]
        obj.scenario_multipliers = state["scenario_multipliers"]
        obj.blended_df = state["blended_df"]
        obj._fitted = state["_fitted"]
        logger.info("MacroOverlay loaded from %s", path)
        return obj
