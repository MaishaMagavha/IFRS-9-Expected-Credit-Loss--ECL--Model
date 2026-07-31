import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.lgd_model import LGDModelTrainer


@pytest.fixture
def config() -> dict:
    return {
        "random_state": 42,
        "beta_regression": {"link": "logit"},
        "xgboost": {
            "n_estimators": 50,
            "max_depth": 3,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "early_stopping_rounds": 10,
            "eval_metric": "mae",
        },
    }


@pytest.fixture
def synthetic_bounded_data() -> tuple:
    rng = np.random.default_rng(42)
    n = 300
    X = pd.DataFrame({
        "collateral_ratio": rng.beta(2, 5, n),
        "loan_grade_encoded": rng.integers(1, 8, n).astype(float),
        "recovery_expenses": rng.exponential(0.1, n),
    })
    raw = (
        0.3
        - 0.4 * X["collateral_ratio"]
        + 0.05 * X["loan_grade_encoded"]
        + 0.1 * X["recovery_expenses"]
        + rng.normal(0, 0.1, n)
    )
    y = np.clip(raw, 0.01, 0.99)
    return X, y


def test_lgd_model_init(config):
    trainer = LGDModelTrainer(config)
    assert trainer.beta_model is None
    assert trainer.xgb_model is None


def test_train_beta_regression(config, synthetic_bounded_data):
    X, y = synthetic_bounded_data
    trainer = LGDModelTrainer(config)
    trainer.train_beta_regression(X.values, y.values)
    assert trainer.beta_model is not None
    preds = trainer.predict(X.values, model_type="beta")
    assert np.all((preds >= 0) & (preds <= 1))


def test_train_xgboost(config, synthetic_bounded_data):
    X, y = synthetic_bounded_data
    trainer = LGDModelTrainer(config)
    trainer.train_xgboost(X.values, y.values, None, None)
    assert trainer.xgb_model is not None
    preds = trainer.predict(X.values, model_type="xgboost")
    assert np.all((preds >= 0) & (preds <= 1))


def test_predict_bounded(config, synthetic_bounded_data):
    X, y = synthetic_bounded_data
    trainer = LGDModelTrainer(config)
    trainer.train_beta_regression(X.values, y.values)
    preds = trainer.predict(X.values, model_type="beta")
    assert np.all(preds >= 0)
    assert np.all(preds <= 1)


def test_save_load(config, synthetic_bounded_data):
    X, y = synthetic_bounded_data
    trainer = LGDModelTrainer(config)
    trainer.train(X.values, y.values)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "lgd")
        trainer.save(path)
        loaded = LGDModelTrainer(config)
        loaded.load(path)
        assert loaded.beta_model is not None
        orig_preds = trainer.predict(X.values, model_type="beta")
        loaded_preds = loaded.predict(X.values, model_type="beta")
        np.testing.assert_array_almost_equal(orig_preds, loaded_preds)


def test_evaluate(config, synthetic_bounded_data):
    X, y = synthetic_bounded_data
    trainer = LGDModelTrainer(config)
    trainer.train_beta_regression(X.values, y.values)
    metrics = trainer.evaluate(X.values, y.values)
    assert "beta" in metrics
    assert "mae" in metrics["beta"]
