import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocess import (
    cap_outliers_iqr,
    create_default_label,
    impute_missing,
    preprocess_data,
    standardise_categories,
)


@pytest.fixture
def sample_config() -> dict:
    return {
        "preprocessing": {
            "default_label": {
                "lending_club": {
                    "default_values": ["Charged Off", "Default"],
                    "non_default_values": ["Fully Paid"],
                },
                "home_credit": {
                    "target_column": "TARGET",
                    "default_value": 1,
                    "non_default_value": 0,
                },
            },
            "outlier_method": "iqr",
            "outlier_multiplier": 3.0,
            "max_null_fraction": 0.5,
        },
        "dataset": "lending_club",
    }


def test_create_default_label_lending_club(sample_config):
    df = pd.DataFrame({
        "loan_status": ["Charged Off", "Fully Paid", "Current", "Charged Off", "Fully Paid"],
    })
    result = create_default_label(df, sample_config, dataset="lending_club")
    assert "default_flag" in result.columns
    expected = [1.0, 0.0, np.nan, 1.0, 0.0]
    for a, b in zip(result["default_flag"], expected, strict=True):
        if np.isnan(b):
            assert np.isnan(a)
        else:
            assert a == b


def test_create_default_label_lending_club_case_insensitive(sample_config):
    df = pd.DataFrame({
        "loan_status": ["charged off", "fully paid", "CHARGED OFF"],
    })
    result = create_default_label(df, sample_config, dataset="lending_club")
    assert list(result["default_flag"]) == [1.0, 0.0, 1.0]


def test_create_default_label_home_credit(sample_config):
    df = pd.DataFrame({"TARGET": [1, 0, 1, 0, 0]})
    result = create_default_label(df, sample_config, dataset="home_credit")
    assert "default_flag" in result.columns
    assert list(result["default_flag"]) == [1.0, 0.0, 1.0, 0.0, 0.0]


def test_create_default_label_unknown_dataset(sample_config):
    df = pd.DataFrame({"loan_status": ["Fully Paid"]})
    with pytest.raises(ValueError, match="Unknown dataset"):
        create_default_label(df, sample_config, dataset="unknown")


def test_create_default_label_home_credit_missing_target(sample_config):
    df = pd.DataFrame({"not_target": [1, 0]})
    with pytest.raises(KeyError, match="TARGET"):
        create_default_label(df, sample_config, dataset="home_credit")


def test_impute_missing_median():
    df = pd.DataFrame({
        "numeric_col": [1.0, 2.0, np.nan, 4.0, 5.0],
        "cat_col": ["a", "b", None, "a", "b"],
    })
    result = impute_missing(df, max_null_fraction=0.5, numeric_strategy="median")
    assert result["numeric_col"].iloc[2] == pytest.approx(3.0)
    assert result["cat_col"].iloc[2] == "a"


def test_impute_missing_mode():
    df = pd.DataFrame({
        "numeric_col": [10.0, np.nan, 30.0],
        "cat_col": ["x", None, "x"],
    })
    result = impute_missing(df, max_null_fraction=0.5, categorical_strategy="mode")
    assert result["numeric_col"].iloc[1] == pytest.approx(20.0)
    assert result["cat_col"].iloc[1] == "x"


def test_impute_missing_threshold():
    df = pd.DataFrame({
        "good_col": [1, 2, 3, 4, 5],
        "bad_col": [np.nan, np.nan, np.nan, 4, None],
    })
    result = impute_missing(df, max_null_fraction=0.5)
    assert "good_col" in result.columns
    assert "bad_col" not in result.columns


def test_impute_missing_all_present():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    result = impute_missing(df)
    pd.testing.assert_frame_equal(result, df)


def test_cap_outliers_iqr_basic():
    df = pd.DataFrame({"values": [1, 2, 3, 4, 5, 100, 200]})
    result = cap_outliers_iqr(df, multiplier=1.5)
    Q1 = df["values"].quantile(0.25)
    Q3 = df["values"].quantile(0.75)
    IQR = Q3 - Q1
    upper = Q3 + 1.5 * IQR
    assert result["values"].max() == pytest.approx(upper)
    assert result["values"].min() == 1


def test_cap_outliers_iqr_no_outliers():
    df = pd.DataFrame({"values": [1, 2, 3, 4, 5]})
    result = cap_outliers_iqr(df, multiplier=3.0)
    pd.testing.assert_series_equal(result["values"], df["values"])


def test_cap_outliers_iqr_skip_cols():
    df = pd.DataFrame({"skip_me": [1, 2, 100, 200], "cap_me": [1, 2, 3, 100]})
    result = cap_outliers_iqr(df, multiplier=1.5, skip_cols=["skip_me"])
    assert result["skip_me"].max() == 200
    assert result["cap_me"].max() < 100


def test_standardise_categories():
    df = pd.DataFrame({
        "status": ["  Charged Off ", "Fully Paid", "LATE (31-120 days)"],
        "grade": ["A", "B", "C"],
    })
    result = standardise_categories(df)
    assert list(result["status"]) == ["charged_off", "fully_paid", "late_(31-120_days)"]
    assert list(result["grade"]) == ["a", "b", "c"]


def test_standardise_categories_subset():
    df = pd.DataFrame({
        "col_a": ["  Hello ", "World"],
        "col_b": ["Keep", "Me"],
    })
    result = standardise_categories(df, columns=["col_a"])
    assert list(result["col_a"]) == ["hello", "world"]
    assert list(result["col_b"]) == ["Keep", "Me"]


def test_preprocess_data_lending_club(sample_config, tmp_path):
    config_path = tmp_path / "config.yaml"
    import yaml
    with open(config_path, "w") as f:
        yaml.dump(sample_config, f)

    df = pd.DataFrame({
        "loan_status": ["Fully Paid", "Charged Off", "Current"],
        "amount": [1000, 2000, np.nan],
        "term": [" 36 months", " 60 months", " 36 months"],
    })

    result = preprocess_data(df, str(config_path), dataset="lending_club")
    assert "default_flag" in result.columns
    assert result.shape[0] == 2
    assert result["default_flag"].iloc[0] == 0.0
    assert result["default_flag"].iloc[1] == 1.0


def test_preprocess_data_home_credit(sample_config, tmp_path):
    sample_config["dataset"] = "home_credit"
    config_path = tmp_path / "config.yaml"
    import yaml
    with open(config_path, "w") as f:
        yaml.dump(sample_config, f)

    df = pd.DataFrame({
        "TARGET": [1, 0, 1],
        "CNT_CHILDREN": [0, 2, np.nan],
        "NAME_EDUCATION_TYPE": ["Secondary", None, "Higher"],
    })

    result = preprocess_data(df, str(config_path), dataset="home_credit")
    assert "default_flag" in result.columns
    assert result["default_flag"].iloc[0] == 1.0
    assert result["default_flag"].iloc[1] == 0.0
    assert result["default_flag"].iloc[2] == 1.0
