import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.ead_model import EADModelTrainer


@pytest.fixture
def config() -> dict:
    return {
        "ccf_min": 0.0,
        "ccf_max": 1.0,
    }


@pytest.fixture
def revolving_fit_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 200
    drawn = rng.uniform(500, 5000, n)
    undrawn = rng.uniform(1000, 10000, n)
    ead_at_default = drawn + rng.uniform(0, 0.8, n) * undrawn
    df = pd.DataFrame({
        "product_type": ["revolving"] * n,
        "drawn_before_default": drawn,
        "undrawn_limit": undrawn,
        "ead_at_default": ead_at_default,
    })
    return df


@pytest.fixture
def term_predict_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 100
    return pd.DataFrame({
        "product_type": ["term"] * n,
        "outstanding_balance": rng.uniform(1000, 20000, n),
        "drawn_balance": rng.uniform(0, 5000, n),
        "undrawn_limit": [0] * n,
        "original_limit": rng.uniform(2000, 25000, n),
    })


@pytest.fixture
def revolving_predict_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 100
    drawn = rng.uniform(500, 5000, n)
    undrawn = rng.uniform(1000, 10000, n)
    return pd.DataFrame({
        "product_type": ["revolving"] * n,
        "outstanding_balance": drawn,
        "drawn_balance": drawn,
        "undrawn_limit": undrawn,
        "original_limit": drawn + undrawn,
    })


def test_ead_model_init(config):
    trainer = EADModelTrainer(config)
    assert np.isnan(trainer.ccf_)
    assert not trainer.fitted_


def test_fit_ccf(config, revolving_fit_data):
    trainer = EADModelTrainer(config)
    trainer.fit(revolving_fit_data)
    assert trainer.fitted_
    assert config["ccf_min"] <= trainer.ccf_ <= config["ccf_max"]


def test_predict_term_loan(config, term_predict_data):
    trainer = EADModelTrainer(config)
    trainer.ccf_ = 0.0
    trainer.fitted_ = True
    predictions = trainer.predict(term_predict_data)
    assert np.allclose(predictions, term_predict_data["outstanding_balance"].values, atol=1e-6)


def test_predict_revolving(config, revolving_predict_data):
    trainer = EADModelTrainer(config)
    test_ccf = 0.5
    trainer.ccf_ = test_ccf
    trainer.fitted_ = True
    predictions = trainer.predict(revolving_predict_data)
    expected = revolving_predict_data["drawn_balance"] + test_ccf * revolving_predict_data["undrawn_limit"]
    assert np.allclose(predictions, expected, atol=1e-6)


def test_predict_bounded(config, revolving_predict_data):
    trainer = EADModelTrainer(config)
    trainer.ccf_ = 0.5
    trainer.fitted_ = True
    predictions = trainer.predict(revolving_predict_data)
    assert np.all(predictions >= 0)


def test_save_load(config, revolving_fit_data):
    trainer = EADModelTrainer(config)
    trainer.fit(revolving_fit_data)
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        path = f.name
    trainer.save(path)
    loaded = EADModelTrainer.load(path)
    assert loaded.ccf_ == trainer.ccf_
    Path(path).unlink(missing_ok=True)


def test_fit_no_revolving_data(config):
    df = pd.DataFrame({
        "product_type": ["term", "term"],
        "drawn_before_default": [100, 200],
        "undrawn_limit": [0, 0],
        "ead_at_default": [100, 200],
    })
    trainer = EADModelTrainer(config)
    trainer.fit(df)
    assert trainer.fitted_
    assert trainer.ccf_ == config["ccf_min"]


def test_predict_before_fit_raises(config, term_predict_data):
    trainer = EADModelTrainer(config)
    with pytest.raises(RuntimeError, match="fitted"):
        trainer.predict(term_predict_data)
