import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.pd_model import PDModelTrainer


@pytest.fixture
def config() -> dict:
    return {
        "random_seed": 42,
        "logistic_C": 0.1,
        "logistic_max_iter": 1000,
        "logistic_solver": "lbfgs",
        "logistic_penalty": "l2",
        "xgb_n_estimators": 50,
        "xgb_max_depth": 3,
        "xgb_learning_rate": 0.1,
        "xgb_subsample": 0.8,
        "xgb_colsample_bytree": 0.8,
        "xgb_reg_alpha": 0.1,
        "xgb_reg_lambda": 1.0,
        "xgb_early_stopping_rounds": 10,
        "use_optuna": False,
    }


@pytest.fixture
def synthetic_data() -> tuple:
    rng = np.random.default_rng(42)
    n = 500
    X = pd.DataFrame({
        "feature_1": rng.normal(0, 1, n),
        "feature_2": rng.normal(0, 1, n),
        "feature_3": rng.normal(0, 1, n),
    })
    log_odds = -1.0 + 0.8 * X["feature_1"] - 0.5 * X["feature_2"] + 0.3 * X["feature_3"]
    prob = 1 / (1 + np.exp(-log_odds))
    y = (rng.uniform(0, 1, n) < prob).astype(int)
    return X, y


def test_pd_model_init(config):
    trainer = PDModelTrainer(config)
    assert trainer.logistic_model is None
    assert trainer.xgboost_model is None
    assert trainer.calibrated_logistic is None
    assert trainer.calibrated_xgboost is None


def test_train_logistic(config, synthetic_data):
    X, y = synthetic_data
    trainer = PDModelTrainer(config)
    trainer.train_logistic(X, y)
    assert trainer.logistic_model is not None
    preds = trainer.predict_proba(X, model_type="logistic")
    assert preds.shape == (len(X),)
    assert np.all((preds >= 0) & (preds <= 1))


def test_train_xgboost(config, synthetic_data):
    X, y = synthetic_data
    trainer = PDModelTrainer(config)
    trainer.train_xgboost(X, y, None, None)
    assert trainer.xgboost_model is not None
    preds = trainer.predict_proba(X, model_type="xgboost")
    assert preds.shape == (len(X),)
    assert np.all((preds >= 0) & (preds <= 1))


def test_predict_proba_logistic(config, synthetic_data):
    X, y = synthetic_data
    trainer = PDModelTrainer(config)
    trainer.train_logistic(X, y)
    preds = trainer.predict_proba(X, model_type="logistic")
    assert np.all(preds >= 0) and np.all(preds <= 1)


def test_predict_proba_xgboost(config, synthetic_data):
    X, y = synthetic_data
    trainer = PDModelTrainer(config)
    trainer.train_xgboost(X, y, None, None)
    preds = trainer.predict_proba(X, model_type="xgboost")
    assert np.all(preds >= 0) and np.all(preds <= 1)


def test_calibration(config, synthetic_data):
    X, y = synthetic_data
    n_train = 400
    X_train, X_cal = X.iloc[:n_train], X.iloc[n_train:]
    y_train, y_cal = y[:n_train], y[n_train:]

    trainer = PDModelTrainer(config)
    trainer.train_logistic(X_train, y_train)
    trainer.calibrate(X_cal, y_cal, model_type="logistic")

    raw_preds = trainer.predict_proba(X_cal, model_type="logistic")
    cal_preds = trainer.predict_proba(X_cal, model_type="logistic")

    raw_brier = np.mean((raw_preds - y_cal) ** 2)
    cal_brier = np.mean((cal_preds - y_cal) ** 2)
    assert cal_brier <= raw_brier + 0.02


def test_save_load(config, synthetic_data):
    X, y = synthetic_data
    trainer = PDModelTrainer(config)
    trainer.train_logistic(X, y)
    trainer.train_xgboost(X, y, None, None)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "pd_model")
        trainer.save(path)
        loaded = PDModelTrainer(config)
        loaded.load(path)
        assert loaded.logistic_model is not None
        assert loaded.xgboost_model is not None
        orig_preds = trainer.predict_proba(X, model_type="logistic")
        loaded_preds = loaded.predict_proba(X, model_type="logistic")
        np.testing.assert_array_almost_equal(orig_preds, loaded_preds)


def test_feature_importance_logistic(config, synthetic_data):
    X, y = synthetic_data
    trainer = PDModelTrainer(config)
    trainer.train(X, y)
    importance = trainer.feature_importance(model_type="logistic")
    assert "coefficients" in importance
    assert list(importance["coefficients"].columns) == ["feature", "coefficient", "abs_coefficient"]


def test_class_imbalance_handling(config):
    rng = np.random.default_rng(42)
    n = 1000
    X = pd.DataFrame({"x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n)})
    y = np.zeros(n, dtype=int)
    y[:50] = 1
    rng.shuffle(y)

    trainer = PDModelTrainer(config)
    trainer.train(X, y)
    preds = trainer.predict_proba(X, model_type="logistic")
    assert np.all((preds >= 0) & (preds <= 1))
