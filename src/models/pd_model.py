import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)


class PDModelTrainer:
    def __init__(self, config: dict):
        self.config = config
        self.random_state = config.get('random_seed', config.get('random_state', 42))

        self.logistic_model: LogisticRegression | None = None
        self.xgboost_model: xgb.XGBClassifier | None = None
        self.calibrated_logistic: CalibratedClassifierCV | None = None
        self.calibrated_xgboost: CalibratedClassifierCV | None = None

        self.woe_columns: list[str] | None = config.get('woe_columns')
        self.feature_columns: list[str] | None = config.get('feature_columns')

        self._logistic_cfg = config.get('logistic', {})
        self._xgb_cfg = config.get('xgboost', {})
        self._cal_cfg = config.get('calibration', {})

        # Imbalance is corrected exactly once.  Enabling SMOTE disables the
        # estimator-side class weighting, because applying both shifts the
        # predicted probability level -- and ECL consumes the probability
        # itself, not just the ranking.
        self.use_smote: bool = config.get('use_smote', False)

        self._X_train_woe: pd.DataFrame | None = None
        self._X_train_features: pd.DataFrame | None = None

        np.random.seed(self.random_state)
        logger.info("PDModelTrainer initialized with random_state=%d", self.random_state)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Starting model training with %d training samples", len(X_train))

        if self.use_smote:
            smote = SMOTE(random_state=self.random_state)
            X_res, y_res = smote.fit_resample(X_train, y_train)
            logger.info(
                "SMOTE applied: %d -> %d samples",
                len(X_train), len(X_res),
            )
        else:
            X_res, y_res = X_train, y_train
            logger.info(
                "SMOTE disabled; relying on estimator class weighting for imbalance",
            )

        if self.woe_columns is not None:
            X_logistic = X_res[self.woe_columns]
            self._X_train_woe = X_res[self.woe_columns].copy()
        else:
            X_logistic = X_res
            self._X_train_woe = X_res.copy()

        logger.info("Training logistic regression with %d features", X_logistic.shape[1])
        self.logistic_model = self.train_logistic(X_logistic, y_res)

        if self.feature_columns is not None:
            X_xgb = X_res[self.feature_columns]
            self._X_train_features = X_res[self.feature_columns].copy()
        else:
            X_xgb = X_res
            self._X_train_features = X_res.copy()

        X_val_xgb = None
        if X_val is not None:
            if self.feature_columns is not None:
                X_val_xgb = X_val[self.feature_columns]
            else:
                X_val_xgb = X_val

        logger.info("Training XGBoost with %d features", X_xgb.shape[1])
        self.xgboost_model = self.train_xgboost(X_xgb, y_res, X_val_xgb, y_val)

    def train_logistic(self, X_train, y_train) -> LogisticRegression:
        C = self._logistic_cfg.get('C', 1.0)
        max_iter = self._logistic_cfg.get('max_iter', 1000)
        solver = self._logistic_cfg.get('solver', 'lbfgs')
        penalty = self._logistic_cfg.get('penalty', 'l2')
        class_weight = self._logistic_cfg.get('class_weight', 'balanced')

        if self.use_smote and class_weight is not None:
            logger.info(
                "SMOTE already balanced the classes; ignoring class_weight=%r",
                class_weight,
            )
            class_weight = None

        model = LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=self.random_state,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        logger.info("Logistic regression trained. C=%.4f, Train AUC=%.4f", C, train_auc)

        self.logistic_model = model
        return model

    def train_xgboost(self, X_train, y_train, X_val, y_val) -> xgb.XGBClassifier:
        use_optuna = self.config.get('use_optuna', self._xgb_cfg.get('use_optuna', False))
        has_val = X_val is not None and y_val is not None

        if use_optuna and has_val:
            n_trials = self.config.get('optuna_n_trials', self._xgb_cfg.get('optuna_n_trials', 20))
            logger.info("Starting Optuna tuning with %d trials", n_trials)
            best_params = self._optuna_tune(X_train, y_train, X_val, y_val, n_trials)
            logger.info("Optuna best params: %s", best_params)
        else:
            best_params = {
                'n_estimators': self._xgb_cfg.get('n_estimators', 200),
                'max_depth': self._xgb_cfg.get('max_depth', 6),
                'learning_rate': self._xgb_cfg.get('learning_rate', 0.1),
                'subsample': self._xgb_cfg.get('subsample', 0.8),
                'colsample_bytree': self._xgb_cfg.get('colsample_bytree', 0.8),
                'min_child_weight': self._xgb_cfg.get('min_child_weight', 1),
                'gamma': self._xgb_cfg.get('gamma', 0),
                'reg_lambda': self._xgb_cfg.get('reg_lambda', 1),
                'reg_alpha': self._xgb_cfg.get('reg_alpha', 0),
            }

        eval_set = [(X_train, y_train)]
        if has_val:
            eval_set.append((X_val, y_val))

        early_stopping_rounds = self._xgb_cfg.get('early_stopping_rounds', 50)

        model = xgb.XGBClassifier(
            **best_params,
            eval_metric='auc',
            early_stopping_rounds=early_stopping_rounds if has_val else None,
            random_state=self.random_state,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False,
        )

        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        logger.info("XGBoost trained. Train AUC=%.4f", train_auc)
        if has_val:
            val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
            logger.info("XGBoost validation AUC=%.4f", val_auc)

        self.xgboost_model = model
        return model

    def _optuna_tune(self, X_train, y_train, X_val, y_val, n_trials: int) -> dict:
        import optuna

        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'gamma': trial.suggest_float('gamma', 0.0, 5.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            }

            model = xgb.XGBClassifier(
                **params,
                eval_metric='auc',
                early_stopping_rounds=50,
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=0,
            )
            model.fit(
                X_train, y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                verbose=False,
            )
            val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
            return val_auc

        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study = optuna.create_study(direction='maximize', sampler=sampler)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        return study.best_params

    def calibrate(self, X_cal, y_cal, model_type: str = 'logistic'):
        if model_type == 'logistic':
            if self.logistic_model is None:
                raise ValueError("Logistic model not trained yet. Call train() first.")
            if self.woe_columns is not None:
                X_cal_sel = X_cal[self.woe_columns]
            else:
                X_cal_sel = X_cal
            method = self._cal_cfg.get('method_logistic', 'sigmoid')
            model = self.logistic_model
        elif model_type == 'xgboost':
            if self.xgboost_model is None:
                raise ValueError("XGBoost model not trained yet. Call train() first.")
            if self.feature_columns is not None:
                X_cal_sel = X_cal[self.feature_columns]
            else:
                X_cal_sel = X_cal
            method = self._cal_cfg.get('method_xgboost', 'isotonic')
            model = self.xgboost_model
        else:
            raise ValueError(f"Unknown model_type: {model_type}. Use 'logistic' or 'xgboost'.")

        calibrator = CalibratedClassifierCV(estimator=model, method=method, cv='prefit')
        calibrator.fit(X_cal_sel, y_cal)

        cal_auc = roc_auc_score(y_cal, calibrator.predict_proba(X_cal_sel)[:, 1])
        logger.info("Calibrated %s model. Cal AUC=%.4f", model_type, cal_auc)

        if model_type == 'logistic':
            self.calibrated_logistic = calibrator
        else:
            self.calibrated_xgboost = calibrator

        return calibrator

    def predict_proba(self, X, model_type: str = 'logistic') -> np.ndarray:
        if model_type == 'logistic':
            if self.calibrated_logistic is not None:
                model = self.calibrated_logistic
            elif self.logistic_model is not None:
                model = self.logistic_model
            else:
                raise ValueError("Logistic model not available. Train and calibrate first.")
            if self.woe_columns is not None:
                X_sel = X[self.woe_columns]
            else:
                X_sel = X
        elif model_type == 'xgboost':
            if self.calibrated_xgboost is not None:
                model = self.calibrated_xgboost
            elif self.xgboost_model is not None:
                model = self.xgboost_model
            else:
                raise ValueError("XGBoost model not available. Train and calibrate first.")
            if self.feature_columns is not None:
                X_sel = X[self.feature_columns]
            else:
                X_sel = X
        else:
            raise ValueError(f"Unknown model_type: {model_type}.")

        proba = model.predict_proba(X_sel)[:, 1]
        return proba

    def feature_importance(self, model_type: str = 'xgboost'):
        if model_type == 'xgboost':
            if self.xgboost_model is None:
                raise ValueError("XGBoost model not trained yet.")
            if self._X_train_features is None:
                raise ValueError("Training data not available. Call train() first.")
            X_sample = self._X_train_features.iloc[:min(100, len(self._X_train_features))]
            explainer = shap.TreeExplainer(self.xgboost_model)
            shap_values = explainer.shap_values(X_sample)
            return {
                'shap_values': shap_values,
                'expected_value': explainer.expected_value,
                'feature_names': X_sample.columns.tolist(),
                'data': X_sample.values,
            }

        elif model_type == 'logistic':
            if self.logistic_model is None:
                raise ValueError("Logistic model not trained yet.")
            if self._X_train_woe is None:
                raise ValueError("Training data not available. Call train() first.")
            coef_df = pd.DataFrame({
                'feature': self._X_train_woe.columns,
                'coefficient': self.logistic_model.coef_[0],
                'abs_coefficient': np.abs(self.logistic_model.coef_[0]),
            }).sort_values('abs_coefficient', ascending=False).reset_index(drop=True)
            return {'coefficients': coef_df}

        else:
            raise ValueError(f"Unknown model_type: {model_type}.")

    def save(self, path_prefix: str):
        path_prefix = Path(path_prefix)
        path_prefix.parent.mkdir(parents=True, exist_ok=True)

        artifacts = {
            'logistic_model': self.logistic_model,
            'xgboost_model': self.xgboost_model,
            'calibrated_logistic': self.calibrated_logistic,
            'calibrated_xgboost': self.calibrated_xgboost,
            'config': self.config,
            'woe_columns': self.woe_columns,
            'feature_columns': self.feature_columns,
            '_X_train_woe': self._X_train_woe,
            '_X_train_features': self._X_train_features,
        }

        save_path = str(path_prefix) + '_artifacts.joblib'
        joblib.dump(artifacts, save_path)
        logger.info("Models saved to %s", save_path)

        config_path = str(path_prefix) + '_config.json'
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2, default=str)

    def load(self, path_prefix: str):
        save_path = str(Path(path_prefix)) + '_artifacts.joblib'
        artifacts = joblib.load(save_path)

        self.logistic_model = artifacts.get('logistic_model')
        self.xgboost_model = artifacts.get('xgboost_model')
        self.calibrated_logistic = artifacts.get('calibrated_logistic')
        self.calibrated_xgboost = artifacts.get('calibrated_xgboost')
        self.config = artifacts.get('config', self.config)
        self.woe_columns = artifacts.get('woe_columns')
        self.feature_columns = artifacts.get('feature_columns')
        self._X_train_woe = artifacts.get('_X_train_woe')
        self._X_train_features = artifacts.get('_X_train_features')

        logger.info("Models loaded from %s", save_path)
