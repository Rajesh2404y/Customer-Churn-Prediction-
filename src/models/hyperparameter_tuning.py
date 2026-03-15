import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from src.utils.logger import get_logger

logger = get_logger(__name__)


def tune_xgboost(X_train, y_train, cv, n_trials: int = 50) -> XGBClassifier:
    logger.info("Tuning XGBoost (%d trials)...", n_trials)

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 300, 800),
            "max_depth":        trial.suggest_int("max_depth", 3, 7),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "subsample":        trial.suggest_float("subsample", 0.5, 0.9),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 7),
            "gamma":            trial.suggest_float("gamma", 0, 0.5),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0, 1.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 3.0),
            "eval_metric": "logloss", "random_state": 42
        }
        return cross_val_score(XGBClassifier(**params), X_train, y_train,
                               cv=cv, scoring="roc_auc", n_jobs=-1).mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    logger.info("XGB Best CV AUC: %.4f", study.best_value)
    return XGBClassifier(**study.best_params, eval_metric="logloss", random_state=42)


def tune_lightgbm(X_train, y_train, cv, n_trials: int = 50) -> LGBMClassifier:
    logger.info("Tuning LightGBM (%d trials)...", n_trials)

    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 300, 800),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "max_depth":         trial.suggest_int("max_depth", 4, 12),
            "num_leaves":        trial.suggest_int("num_leaves", 20, 100),
            "subsample":         trial.suggest_float("subsample", 0.5, 0.9),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 0.9),
            "reg_alpha":         trial.suggest_float("reg_alpha", 0, 1.0),
            "reg_lambda":        trial.suggest_float("reg_lambda", 0, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "random_state": 42, "verbose": -1
        }
        return cross_val_score(LGBMClassifier(**params), X_train, y_train,
                               cv=cv, scoring="roc_auc", n_jobs=-1).mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    logger.info("LGBM Best CV AUC: %.4f", study.best_value)
    return LGBMClassifier(**study.best_params, random_state=42, verbose=-1)


def tune_catboost(X_train, y_train, cv, n_trials: int = 50) -> CatBoostClassifier:
    logger.info("Tuning CatBoost (%d trials)...", n_trials)
    X_arr = X_train.values if hasattr(X_train, "values") else X_train

    def objective(trial):
        params = {
            "iterations":          trial.suggest_int("iterations", 300, 800),
            "depth":               trial.suggest_int("depth", 4, 8),
            "learning_rate":       trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1, 10),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
            "random_strength":     trial.suggest_float("random_strength", 0, 1),
            "random_seed": 42, "verbose": 0, "allow_writing_files": False
        }
        return cross_val_score(CatBoostClassifier(**params), X_arr, y_train,
                               cv=cv, scoring="roc_auc", n_jobs=1).mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    logger.info("CAT Best CV AUC: %.4f", study.best_value)
    return CatBoostClassifier(**study.best_params, random_seed=42,
                              verbose=0, allow_writing_files=False)
