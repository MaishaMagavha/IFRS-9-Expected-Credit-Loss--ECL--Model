import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.build_features import (
    POST_ORIGINATION_COLUMNS,
    CategoricalEncoder,
    MissingIndicator,
    RatioBuilder,
    VintageSplitter,
    WoEBinner,
    build_and_split,
    build_features,
    split_frame,
)


@pytest.fixture
def config_file(tmp_path) -> str:
    config = {
        "dataset": "lending_club",
        "feature_engineering": {
            "woe": {
                "min_bins": 3,
                "max_bins": 10,
                "min_bin_size": 0.05,
                "force_monotonic": True,
                "iv_threshold_warn": 0.5,
            },
            "ratios": ["dti", "loan_to_income", "revol_utilization"],
            "encoding": {"max_onehot_categories": 20, "handle_unknown": "ignore"},
        },
        "split": {
            "method": "vintage",
            "train_fraction": 0.70,
            "test_fraction": 0.15,
            "oot_fraction": 0.15,
            "vintage_column": "issue_d",
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


@pytest.fixture
def loan_frame() -> pd.DataFrame:
    """Loan-shaped frame where risk rises with dti and falls with income."""
    rng = np.random.default_rng(7)
    n = 1200
    dti = rng.uniform(0, 40, n)
    annual_inc = rng.lognormal(10.5, 0.5, n)
    logit = -2.0 + 0.06 * (dti - 20) - 0.6 * np.log(annual_inc / 50000)
    default_flag = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    return pd.DataFrame({
        "loan_amnt": rng.lognormal(9.5, 0.4, n),
        "annual_inc": annual_inc,
        "dti": dti,
        "revol_bal": rng.lognormal(8, 0.8, n),
        "open_acc": rng.poisson(8, n),
        "total_acc": rng.poisson(15, n),
        "grade": rng.choice(list("ABCDE"), n),
        "issue_d": pd.to_datetime(
            rng.choice(pd.date_range("2016-01-01", periods=24, freq="MS"), n)
        ),
        "out_prncp": rng.uniform(0, 5000, n),
        "total_pymnt": rng.uniform(1000, 40000, n),
        "recoveries": rng.uniform(0, 500, n),
        "default_flag": default_flag,
    })


# ---------------------------------------------------------------------------
# WoEBinner
# ---------------------------------------------------------------------------

def test_woe_binner_rejects_non_binary_target():
    binner = WoEBinner()
    X = pd.DataFrame({"a": np.arange(50, dtype=float)})
    with pytest.raises(ValueError, match="binary"):
        binner.fit(X, pd.Series(np.arange(50)))


def test_woe_binner_keeps_rising_risk_feature():
    """A feature whose risk rises with value must survive binning.

    Enforcing a fixed decreasing trend collapses such a feature into one bin
    and drives its IV to zero, silently dropping a genuine predictor.
    """
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.uniform(0, 1, n)
    y = pd.Series((rng.random(n) < x).astype(int))
    binner = WoEBinner(force_monotonic=True)
    binner.fit(pd.DataFrame({"rising": x}), y)

    assert len(binner.bins_["rising"]) > 1, "rising-risk feature collapsed to a single bin"
    assert binner.iv_["rising"] > 0.1


def test_woe_binner_keeps_falling_risk_feature():
    rng = np.random.default_rng(1)
    n = 2000
    x = rng.uniform(0, 1, n)
    y = pd.Series((rng.random(n) < (1 - x)).astype(int))
    binner = WoEBinner(force_monotonic=True)
    binner.fit(pd.DataFrame({"falling": x}), y)

    assert len(binner.bins_["falling"]) > 1
    assert binner.iv_["falling"] > 0.1


def test_woe_bins_are_monotonic_after_fit():
    rng = np.random.default_rng(2)
    n = 3000
    x = rng.uniform(0, 1, n)
    y = pd.Series((rng.random(n) < x).astype(int))
    binner = WoEBinner(force_monotonic=True)
    binner.fit(pd.DataFrame({"x": x}), y)

    woes = [b.woe for b in binner.bins_["x"]]
    rising = all(b >= a for a, b in zip(woes, woes[1:], strict=False))
    falling = all(b <= a for a, b in zip(woes, woes[1:], strict=False))
    assert rising or falling, f"WOE sequence is not monotonic: {woes}"


def test_woe_transform_before_fit_raises():
    with pytest.raises(RuntimeError, match="not been fitted"):
        WoEBinner().transform(pd.DataFrame({"a": [1.0, 2.0]}))


def test_woe_iv_is_non_negative():
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"a": rng.normal(size=800), "b": rng.normal(size=800)})
    y = pd.Series(rng.integers(0, 2, 800))
    binner = WoEBinner()
    binner.fit(X, y)
    assert all(v >= 0 for v in binner.iv_.values())


# ---------------------------------------------------------------------------
# RatioBuilder
# ---------------------------------------------------------------------------

def test_ratio_builder_reuses_training_caps():
    """Transform-mode rows must be capped at the training bounds, not their own."""
    train = pd.DataFrame({"loan_amnt": np.linspace(1000, 10000, 200),
                          "annual_inc": np.full(200, 50000.0)})
    builder = RatioBuilder(ratio_names=["loan_to_income"])
    builder.build(train, fit=True)
    caps = builder.caps_["loan_to_income_ratio"]

    # An extreme unseen row must be clipped to the stored upper bound.
    test = pd.DataFrame({"loan_amnt": [10_000_000.0], "annual_inc": [50000.0]})
    out = builder.build(test, fit=False)
    assert out["loan_to_income_ratio"].iloc[0] == pytest.approx(caps[1])


def test_ratio_builder_handles_zero_denominator():
    df = pd.DataFrame({"loan_amnt": [1000.0, 2000.0], "annual_inc": [0.0, 50000.0]})
    out = RatioBuilder(ratio_names=["loan_to_income"]).build(df)
    assert pd.isna(out["loan_to_income_ratio"].iloc[0])


def test_ratio_builder_skips_missing_columns():
    df = pd.DataFrame({"loan_amnt": [1000.0]})
    out = RatioBuilder(ratio_names=["loan_to_income"]).build(df)
    assert "loan_to_income_ratio" not in out.columns


# ---------------------------------------------------------------------------
# MissingIndicator / CategoricalEncoder
# ---------------------------------------------------------------------------

def test_missing_indicator_columns_stable_across_splits():
    train = pd.DataFrame({"a": [1.0, np.nan], "b": [1.0, 2.0]})
    indicator = MissingIndicator()
    indicator.build(train, fit=True)

    # 'a' is complete here, but the flag must still be emitted.
    test = pd.DataFrame({"a": [3.0], "b": [4.0]})
    out = indicator.build(test, fit=False)
    assert "a_missing" in out.columns
    assert "b_missing" in out.columns


def test_categorical_encoder_is_inert_before_fit():
    encoder = CategoricalEncoder()
    df = pd.DataFrame({"grade": ["A", "B"]})
    pd.testing.assert_frame_equal(encoder.transform_onehot(df), df)


# ---------------------------------------------------------------------------
# VintageSplitter
# ---------------------------------------------------------------------------

def test_vintage_splitter_rejects_bad_fractions():
    with pytest.raises(ValueError, match="sum to 1.0"):
        VintageSplitter(train_fraction=0.8, test_fraction=0.3, oot_fraction=0.3)


def test_vintage_splitter_is_chronological_and_disjoint():
    df = pd.DataFrame({
        "issue_d": pd.to_datetime(
            np.repeat(pd.date_range("2016-01-01", periods=20, freq="MS"), 5)
        ),
        "v": range(100),
    })
    train, test, oot = VintageSplitter().split(df)

    assert len(train) + len(test) + len(oot) == len(df)
    assert train["issue_d"].max() < test["issue_d"].min()
    assert test["issue_d"].max() < oot["issue_d"].min()


def test_vintage_splitter_missing_column_raises():
    with pytest.raises(KeyError, match="not found"):
        VintageSplitter().split(pd.DataFrame({"x": [1, 2]}))


def test_split_frame_falls_back_without_vintage_column(config_file):
    df = pd.DataFrame({"x": range(100)})
    train, test, oot = split_frame(df, config_file)
    assert len(train) + len(test) + len(oot) == 100
    assert len(train) == 70


# ---------------------------------------------------------------------------
# build_features / build_and_split
# ---------------------------------------------------------------------------

def test_post_origination_columns_are_dropped(config_file, loan_frame):
    result = build_features(loan_frame, config_file)
    leaked = set(POST_ORIGINATION_COLUMNS) & set(result["feature_columns"])
    assert not leaked, f"post-origination columns leaked into features: {leaked}"


def test_build_features_reuses_transformers(config_file, loan_frame):
    train = loan_frame.iloc[:800]
    test = loan_frame.iloc[800:]

    fitted = build_features(train, config_file)
    transformed = build_features(test, config_file, transformers=fitted)

    assert transformed["feature_columns"] == fitted["feature_columns"]
    assert transformed["woe_binner"] is fitted["woe_binner"]
    assert transformed["cat_encoder"] is fitted["cat_encoder"]


def test_build_and_split_fits_on_train_only(config_file, loan_frame):
    """The binner's IV must come from the training rows alone.

    Fitting on the whole frame would fold test and OOT labels into the bin
    edges, so the two IV dictionaries below must match exactly -- and must
    differ from a binner that saw everything.
    """
    result = build_and_split(loan_frame, config_file)
    binner = result["build_result"]["woe_binner"]

    raw_train, _, _ = split_frame(loan_frame, config_file)
    train_only = build_features(raw_train, config_file)
    assert binner.iv_ == pytest.approx(train_only["woe_binner"].iv_, rel=1e-9)

    full_frame = build_features(loan_frame, config_file)
    assert binner.iv_ != pytest.approx(full_frame["woe_binner"].iv_, rel=1e-6), (
        "fitting on train only produced the same IVs as fitting on everything, "
        "so the split is not actually being respected"
    )


def test_build_and_split_aligns_columns(config_file, loan_frame):
    result = build_and_split(loan_frame, config_file)
    assert list(result["X_train"].columns) == list(result["X_test"].columns)
    assert list(result["X_train"].columns) == list(result["X_oot"].columns)
    assert len(result["X_train"]) == len(result["y_train"])
    assert len(result["X_test"]) == len(result["y_test"])


def test_build_and_split_excludes_target_from_features(config_file, loan_frame):
    result = build_and_split(loan_frame, config_file)
    assert "default_flag" not in result["X_train"].columns
    assert "issue_d" not in result["X_train"].columns


def test_build_and_split_splits_are_disjoint(config_file, loan_frame):
    result = build_and_split(loan_frame, config_file)
    idx = [set(result[k].index) for k in ("X_train", "X_test", "X_oot")]
    assert not idx[0] & idx[1]
    assert not idx[1] & idx[2]
    assert not idx[0] & idx[2]
