import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import statsmodels.api as sm
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
from statsmodels.genmod.families import Binomial

logger = logging.getLogger(__name__)


class LGDModelTrainer:
    """Loss Given Default (LGD) model with fractional logit and XGBoost tracks.

    Predicts the proportion of exposure that will not be recovered given a
    default event.  Targets are continuous values in [0, 1].
    """

    def __init__(self, config: dict):
        self.config = config
        self.beta_model = None
        self.xgb_model = None
        self._random_state = config.get("random_state", 42)
        self._xgb_params = config.get("xgboost", {})
        self._beta_fallback = False

    # ------------------------------------------------------------------
    # Public training API
    # ------------------------------------------------------------------

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> None:
        self.beta_model = self.train_beta_regression(X_train, y_train)
        self.xgb_model = self.train_xgboost(X_train, y_train, X_val, y_val)

    # ------------------------------------------------------------------
    # Beta regression (fractional logit)
    # ------------------------------------------------------------------

    def train_beta_regression(self, X: np.ndarray, y: np.ndarray):
        """Fit a fractional logit model via GLM with Binomial(link=Logit).

        If the GLM fails to converge, falls back to linear regression on
        logit-transformed targets.
        """
        X = np.asarray(X)
        y = np.asarray(y, dtype=float)
        X_const = sm.add_constant(X, has_constant="add")

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = sm.GLM(
                    y,
                    X_const,
                    family=Binomial(link=sm.genmod.families.links.Logit()),
                )
                fitted = model.fit(maxiter=100, disp=False)
            self._beta_fallback = False
            self.beta_model = fitted
            logger.info("Beta regression (fractional logit) converged")
            return fitted
        except Exception as exc:
            logger.warning(
                "Beta regression GLM failed (%s), using logistic transform fallback",
                exc,
            )
            from sklearn.linear_model import LinearRegression

            y_clipped = np.clip(y, 1e-6, 1 - 1e-6)
            y_logit = np.log(y_clipped / (1 - y_clipped))
            lin = LinearRegression()
            lin.fit(X_const, y_logit)
            self._beta_fallback = True
            self.beta_model = lin
            return lin

    # ------------------------------------------------------------------
    # XGBoost
    # ------------------------------------------------------------------

    def train_xgboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ):
        params: dict = {
            "objective": "reg:squarederror",
            "random_state": self._random_state,
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        }
        params.update(self._xgb_params)
        params.pop("early_stopping_rounds", None)
        params.pop("eval_metric", None)

        eval_set = None
        eval_metric = None
        early_stopping_rounds = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]
            eval_metric = "mae"
            early_stopping_rounds = self._xgb_params.get("early_stopping_rounds", 50)

        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            eval_metric=eval_metric,
            early_stopping_rounds=early_stopping_rounds,
            verbose=False,
        )
        self.xgb_model = model
        logger.info("XGBoost regressor trained (best iteration=%s)", getattr(model, "best_iteration", None))
        return model

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray, model_type: str = "beta") -> np.ndarray:
        X = np.asarray(X)

        if model_type == "beta":
            if self.beta_model is None:
                raise ValueError("Beta model not trained yet; call train() first.")
            X_const = sm.add_constant(X, has_constant="add")
            if self._beta_fallback:
                logits = self.beta_model.predict(X_const)
                pred = 1.0 / (1.0 + np.exp(-logits))
            else:
                pred = self.beta_model.predict(X_const, linear=False)
        elif model_type == "xgboost":
            if self.xgb_model is None:
                raise ValueError("XGBoost model not trained yet; call train() first.")
            pred = self.xgb_model.predict(X)
        else:
            raise ValueError(f"Unknown model_type '{model_type}'; use 'beta' or 'xgboost'.")

        return np.clip(pred, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict[str, dict[str, float] | None]:
        y_true = np.asarray(y_true, dtype=float)
        results: dict[str, dict[str, float] | None] = {}

        for model_type in ("beta", "xgboost"):
            try:
                y_pred = self.predict(X, model_type=model_type)
                mask = ~(np.isnan(y_true) | np.isnan(y_pred))
                yt, yp = y_true[mask], y_pred[mask]
                results[model_type] = {
                    "mae": float(mean_absolute_error(yt, yp)),
                    "r_squared": float(r2_score(yt, yp)),
                    "mean_prediction": float(np.mean(yp)),
                    "mean_actual": float(np.mean(yt)),
                }
            except Exception as exc:
                logger.warning("Evaluation failed for '%s': %s", model_type, exc)
                results[model_type] = None

        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path_prefix: str | Path) -> None:
        path_prefix = Path(path_prefix)
        path_prefix.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.beta_model, f"{path_prefix}_beta.pkl")
        joblib.dump(self.xgb_model, f"{path_prefix}_xgb.pkl")
        joblib.dump(self._beta_fallback, f"{path_prefix}_beta_fallback.pkl")
        logger.info("Models saved to %s_{beta,xgb}.pkl", path_prefix)

    def load(self, path_prefix: str | Path):
        path_prefix = Path(path_prefix)
        self.beta_model = joblib.load(f"{path_prefix}_beta.pkl")
        self.xgb_model = joblib.load(f"{path_prefix}_xgb.pkl")
        fallback_path = f"{path_prefix}_beta_fallback.pkl"
        if Path(fallback_path).exists():
            self._beta_fallback = joblib.load(fallback_path)
        else:
            self._beta_fallback = False
        logger.info("Models loaded from %s_{beta,xgb}.pkl", path_prefix)
        return self

    # ------------------------------------------------------------------
    # Distribution comparison  (convenience helper)
    # ------------------------------------------------------------------

    @staticmethod
    def distribution_summary(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        bins: int = 20,
    ) -> dict[str, np.ndarray]:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true, y_pred = y_true[mask], y_pred[mask]
        bin_edges = np.linspace(0, 1, bins + 1)
        true_hist, _ = np.histogram(y_true, bins=bin_edges, density=True)
        pred_hist, _ = np.histogram(y_pred, bins=bin_edges, density=True)
        return {
            "bin_edges": bin_edges,
            "true_density": true_hist,
            "pred_density": pred_hist,
        }
