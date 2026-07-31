import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.ecl_engine import ECLEngine


@pytest.fixture
def config() -> dict:
    return {
        "staging_rules": {
            "sicr_pd_multiplier": 2.0,
            "sicr_dpd_threshold": 30,
            "default_dpd_threshold": 90,
        },
    }


@pytest.fixture
def portfolio() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 100
    df = pd.DataFrame({
        "account_id": [f"ACC_{i:04d}" for i in range(n)],
        "pd_12m": rng.uniform(0.01, 0.15, n),
        "pd_at_origination": rng.uniform(0.01, 0.10, n),
        "lgd": rng.uniform(0.2, 0.8, n),
        "ead": rng.uniform(1000, 50000, n),
        "days_past_due": rng.integers(0, 120, n),
        "eir": rng.uniform(0.03, 0.12, n),
        "remaining_term_months": rng.integers(6, 60, n),
    })
    return df


def test_stage_1_assignment(config, portfolio):
    engine = ECLEngine(config)
    staged = engine.assign_stages(portfolio)
    stage1 = staged[staged["stage"] == 1]
    for _, row in stage1.iterrows():
        assert row["days_past_due"] < config["staging_rules"]["sicr_dpd_threshold"]
        assert row["pd_12m"] < row["pd_at_origination"] * config["staging_rules"]["sicr_pd_multiplier"]


def test_stage_2_assignment(config, portfolio):
    engine = ECLEngine(config)
    staged = engine.assign_stages(portfolio)
    stage2 = staged[staged["stage"] == 2]
    for _, row in stage2.iterrows():
        assert row["days_past_due"] < config["staging_rules"]["default_dpd_threshold"]
        assert row["pd_12m"] >= row["pd_at_origination"] * config["staging_rules"]["sicr_pd_multiplier"] or \
               row["days_past_due"] >= config["staging_rules"]["sicr_dpd_threshold"]


def test_stage_3_assignment(config, portfolio):
    engine = ECLEngine(config)
    staged = engine.assign_stages(portfolio)
    stage3 = staged[staged["stage"] == 3]
    for _, row in stage3.iterrows():
        assert row["days_past_due"] >= config["staging_rules"]["default_dpd_threshold"]


def test_12m_ecl(config, portfolio):
    engine = ECLEngine(config)
    staged = engine.assign_stages(portfolio)
    results = engine.compute_ecl(staged)
    stage1 = results[results["stage"] == 1]
    assert np.allclose(stage1["ecl"], stage1["pd_12m"] * stage1["lgd"] * stage1["ead"], atol=1e-6)


def test_lifetime_ecl(config, portfolio):
    engine = ECLEngine(config)
    staged = engine.assign_stages(portfolio)
    results = engine.compute_ecl(staged)
    stage2 = results[results["stage"] == 2]
    assert (stage2["ecl"] > 0).all()


def test_lifetime_pd_extension(config, portfolio):
    engine = ECLEngine(config)
    extended = engine.extend_pd_to_lifetime(
        portfolio["pd_12m"].values, portfolio["remaining_term_months"].values
    )
    assert np.all(extended >= portfolio["pd_12m"].values)
    assert np.all(extended <= 1.0)


def test_discounting(config, portfolio):
    engine = ECLEngine(config)
    staged = engine.assign_stages(portfolio)
    results = engine.compute_ecl(staged)
    for _, row in results.iterrows():
        if row["stage"] > 1:
            undiscounted = row["pd_lifetime"] * row["lgd"] * row["ead"]
            assert row["ecl"] <= undiscounted * 1.001


def test_ecl_never_exceeds_ead(config, portfolio):
    engine = ECLEngine(config)
    staged = engine.assign_stages(portfolio)
    results = engine.compute_ecl(staged)
    assert np.all(results["ecl"] <= results["ead"] * 1.001)


def test_portfolio_aggregation(config, portfolio):
    engine = ECLEngine(config)
    staged = engine.assign_stages(portfolio)
    results = engine.compute_ecl(staged)
    agg = engine.aggregate(results)
    assert "stage" in agg.columns
    assert "total_ecl" in agg.columns
    assert "count" in agg.columns
    assert agg["total_ecl"].sum() == pytest.approx(results["ecl"].sum(), rel=1e-6)


def test_movement_analysis(config, portfolio):
    engine = ECLEngine(config)
    previous_staged = engine.assign_stages(portfolio)
    previous_ecl = engine.compute_ecl(previous_staged)
    previous_ecl["ecl"] = previous_ecl["ecl"] * 0.9

    current_staged = engine.assign_stages(portfolio)
    current_ecl = engine.compute_ecl(current_staged)

    movement = engine.movement_analysis(previous_ecl, current_ecl)
    expected_movement = current_ecl["ecl"].sum() - previous_ecl["ecl"].sum()
    assert abs(movement["total_movement"] - expected_movement) < 1.0
