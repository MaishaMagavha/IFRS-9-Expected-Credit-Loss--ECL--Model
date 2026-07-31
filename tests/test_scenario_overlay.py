import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.macro.scenario_overlay import MacroOverlay


@pytest.fixture
def config() -> dict:
    return {
        "macro_scenarios": {
            "variables": ["gdp_growth", "unemployment_rate", "interest_rate"],
            "scenario_projections": {
                "baseline": {
                    "gdp_growth": [2.0, 2.1],
                    "unemployment_rate": [3.8, 3.9],
                    "interest_rate": [4.5, 4.5],
                },
                "optimistic": {
                    "gdp_growth": [3.0, 3.2],
                    "unemployment_rate": [3.4, 3.3],
                    "interest_rate": [4.0, 3.8],
                },
                "downturn": {
                    "gdp_growth": [-1.0, -2.0],
                    "unemployment_rate": [7.0, 6.5],
                    "interest_rate": [5.5, 6.0],
                },
            },
            "weights": {"baseline": 0.60, "optimistic": 0.20, "downturn": 0.20},
        },
    }


@pytest.fixture
def macro_csv(tmp_path) -> str:
    """Quarterly macro series driven by a cycle plus independent variation.

    The independent noise matters: three series that are exact functions of one
    cycle are perfectly collinear, and OLS can then split the coefficients
    between them arbitrarily.
    """
    rng = np.random.default_rng(11)
    n = 60
    t = np.arange(n)
    cycle = np.sin(2 * np.pi * t / 16.0)
    df = pd.DataFrame({
        "date": pd.date_range("2010-01-01", periods=n, freq="QS"),
        "gdp_growth": 2.0 - 1.5 * cycle + rng.normal(0, 0.8, n),
        "unemployment_rate": 5.0 + 1.5 * cycle + rng.normal(0, 0.8, n),
        "interest_rate": 4.0 + 0.8 * cycle + rng.normal(0, 0.8, n),
    })
    path = tmp_path / "macro_series.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def fitted_overlay(config, macro_csv) -> MacroOverlay:
    overlay = MacroOverlay(config)
    macro = overlay.load_macro_data(macro_csv)
    # Default rate rises with unemployment, which is the relationship the
    # regression is supposed to recover.
    history = pd.DataFrame({
        "date": macro["date"],
        "default_rate": 1 / (1 + np.exp(-(-3.0 + 0.30 * (macro["unemployment_rate"] - 5.0)))),
    })
    overlay.fit_segment_regression(history)
    overlay.compute_scenario_multipliers()
    return overlay


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def test_load_missing_file_raises(config):
    with pytest.raises(FileNotFoundError):
        MacroOverlay(config).load_macro_data("does/not/exist.csv")


def test_load_rejects_incomplete_columns(config, tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2020-01-01"], "gdp_growth": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        MacroOverlay(config).load_macro_data(str(path))


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

def test_fit_requires_macro_data_first(config):
    overlay = MacroOverlay(config)
    with pytest.raises(RuntimeError, match="Macro data not loaded"):
        overlay.fit_segment_regression(pd.DataFrame({"default_rate": [0.1]}))


def test_regression_recovers_unemployment_sign(fitted_overlay):
    results = fitted_overlay.segment_regressions["default"]
    # params: [const, gdp_growth, unemployment_rate, interest_rate]
    assert results.params[2] > 0, "unemployment should raise the default rate"


def test_multipliers_before_fit_raises(config):
    with pytest.raises(RuntimeError, match="No regression fitted"):
        MacroOverlay(config).compute_scenario_multipliers()


# ---------------------------------------------------------------------------
# Scenario multipliers
# ---------------------------------------------------------------------------

def test_baseline_multiplier_is_unity(fitted_overlay):
    assert fitted_overlay.scenario_multipliers["default"]["baseline"] == pytest.approx(1.0)


def test_downturn_is_worse_than_baseline_than_optimistic(fitted_overlay):
    mults = fitted_overlay.scenario_multipliers["default"]
    assert mults["downturn"] > mults["baseline"] > mults["optimistic"]


def test_validate_scenarios_passes_on_ordered_multipliers(fitted_overlay):
    assert fitted_overlay.validate_scenarios() is True


def test_validate_rejects_weights_that_do_not_sum_to_one(config, fitted_overlay):
    fitted_overlay.config["macro_scenarios"]["weights"] = {
        "baseline": 0.5, "optimistic": 0.2, "downturn": 0.2,
    }
    with pytest.raises(ValueError, match="expected 1.0"):
        fitted_overlay.validate_scenarios()


def test_validate_rejects_downturn_below_baseline(fitted_overlay):
    fitted_overlay.scenario_multipliers["default"]["downturn"] = 0.5
    with pytest.raises(ValueError, match="less than baseline"):
        fitted_overlay.validate_scenarios()


# ---------------------------------------------------------------------------
# Applying the overlay
# ---------------------------------------------------------------------------

def test_apply_overlay_before_multipliers_raises(config):
    with pytest.raises(RuntimeError, match="multipliers not computed"):
        MacroOverlay(config).apply_overlay(pd.DataFrame({"pd_12m": [0.1]}))


def test_apply_overlay_scales_pd_per_scenario(fitted_overlay):
    df = pd.DataFrame({"pd_12m": [0.05, 0.10]})
    out = fitted_overlay.apply_overlay(df)
    mults = fitted_overlay.scenario_multipliers["default"]

    for scenario, mult in mults.items():
        expected = df["pd_12m"] * mult
        pd.testing.assert_series_equal(
            out[f"pd_macro_{scenario}"], expected, check_names=False
        )


def test_blend_is_weighted_average_of_scenarios(fitted_overlay):
    df = pd.DataFrame({"pd_12m": [0.05, 0.10]})
    out = fitted_overlay.blend_scenarios(fitted_overlay.apply_overlay(df))

    weights = fitted_overlay.config["macro_scenarios"]["weights"]
    mults = fitted_overlay.scenario_multipliers["default"]
    blended_mult = sum(weights[s] * mults[s] for s in weights)
    expected = (df["pd_12m"] * blended_mult).clip(0.0, 1.0)

    pd.testing.assert_series_equal(out["pd_blended"], expected, check_names=False)


def test_blended_pd_stays_within_unit_interval(fitted_overlay):
    df = pd.DataFrame({"pd_12m": [0.0, 0.99, 1.0]})
    out = fitted_overlay.blend_scenarios(fitted_overlay.apply_overlay(df))
    assert out["pd_blended"].between(0.0, 1.0).all()


def test_blend_raises_without_weights(fitted_overlay):
    fitted_overlay.config["macro_scenarios"]["weights"] = {}
    with pytest.raises(ValueError, match="No scenario weights"):
        fitted_overlay.blend_scenarios(pd.DataFrame({"pd_12m": [0.1]}))


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def test_save_load_round_trip(fitted_overlay, tmp_path):
    path = tmp_path / "overlay.pkl"
    fitted_overlay.save(str(path))

    loaded = MacroOverlay(fitted_overlay.config).load(str(path))
    assert loaded.scenario_multipliers == fitted_overlay.scenario_multipliers
    assert loaded._fitted is True


def test_load_missing_overlay_raises(config, tmp_path):
    with pytest.raises(FileNotFoundError):
        MacroOverlay(config).load(str(tmp_path / "nope.pkl"))
