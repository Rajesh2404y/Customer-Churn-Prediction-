import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold

from src.config.config_loader import load_config, get_paths
from src.data.data_ingestion import load_dataset, verify_structure
from src.data.data_validation import validate
from src.data.data_transformation import clean, encode, split_features_target
from src.features.feature_engineering import engineer_features, select_strong_features
from src.models.hyperparameter_tuning import tune_xgboost, tune_lightgbm, tune_catboost
from src.models.train_model import apply_smote, build_pipelines, train_all, train_stacking
from src.models.model_selection import select_best_model
from src.models.evaluate_model import (
    print_report, save_evaluation_plots, save_feature_importance
)
from src.explainability.shap_explainer import explain
from src.utils.helpers import find_optimal_threshold
from src.utils.common import save_object
from src.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]


def run_training_pipeline():
    logger.info("=" * 55)
    logger.info("Training Pipeline Started")
    logger.info("=" * 55)

    # Config
    config = load_config()
    paths  = get_paths(config)
    cfg_data  = config["data"]
    cfg_model = config["model"]

    # Data ingestion
    df = load_dataset(paths["data_path"])
    verify_structure(df, REQUIRED_COLUMNS)

    # Validation
    validate(df)

    # Transformation
    df = clean(df, cfg_data["drop_columns"])
    df = engineer_features(df, config)
    df = encode(df)
    X, y = split_features_target(df, cfg_data["target_column"])

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg_data["test_size"],
        random_state=cfg_data["random_state"], stratify=y
    )
    logger.info("Train: %d | Test: %d", X_train.shape[0], X_test.shape[0])

    # SMOTE
    X_train_res, y_train_res = apply_smote(X_train, y_train,
                                           cfg_model["smote_random_state"])

    # Feature selection
    X_train_res, X_test_sel, strong_features = select_strong_features(
        X_train_res, y_train_res, X_test,
        threshold=config["feature_engineering"]["weak_feature_threshold"]
    )

    cv = StratifiedKFold(n_splits=cfg_model["cv_folds"],
                         shuffle=True, random_state=cfg_data["random_state"])

    # Hyperparameter tuning
    best_xgb  = tune_xgboost(X_train_res, y_train_res, cv, cfg_model["optuna_trials"])
    best_lgbm = tune_lightgbm(X_train_res, y_train_res, cv, cfg_model["optuna_trials"])
    best_cat  = tune_catboost(X_train_res, y_train_res, cv, cfg_model["optuna_trials"])

    # Train all models
    pipelines, best_cat = build_pipelines(best_xgb, best_lgbm, best_cat)
    results = train_all(pipelines, best_cat, X_train_res, y_train_res,
                        X_test_sel, y_test, cv)

    # Stacking ensemble
    stack, scaler, stack_prob, stack_auc = train_stacking(
        best_xgb, best_lgbm, X_train_res, y_train_res, X_test_sel, y_test
    )
    results["Stacking Ensemble"] = {
        "pipeline": stack, "auc": stack_auc,
        "cv_mean": stack_auc, "cv_std": 0.0,
        "prob": stack_prob
    }

    # Model selection
    best_name, best_result = select_best_model(results)
    best_prob = best_result["prob"]

    # Optimal threshold
    best_threshold = find_optimal_threshold(
        y_test, best_prob,
        threshold_range=cfg_model["threshold_range"],
        step=cfg_model["threshold_step"]
    )
    best_pred = (best_prob > best_threshold).astype(int)
    print_report(y_test, best_pred, best_threshold)

    # Evaluation plots
    save_evaluation_plots(
        results, y_test, best_name, best_pred, best_threshold,
        paths["plots_dir"] / "model_evaluation.png",
        paths["plots_dir"] / "feature_importance.png"
    )

    # Feature importance
    for mn in ["LightGBM (Tuned)", "XGBoost (Tuned)", "CatBoost (Tuned)"]:
        if mn in results:
            clf = results[mn]["pipeline"]
            if hasattr(clf, "named_steps"):
                clf = clf.named_steps["clf"]
            save_feature_importance(clf, strong_features, mn,
                                    paths["plots_dir"] / "feature_importance.png")
            break

    # SHAP explainability
    for mn in ["LightGBM (Tuned)", "XGBoost (Tuned)"]:
        if mn in results:
            clf = results[mn]["pipeline"].named_steps["clf"]
            explain(clf, X_test_sel.iloc[:200], strong_features, paths["plots_dir"])
            break

    # Save model
    if best_name == "Stacking Ensemble":
        artifact = {"model": stack, "scaler": scaler, "threshold": best_threshold}
    else:
        artifact = {"model": best_result["pipeline"],
                    "scaler": None, "threshold": best_threshold}

    save_object(artifact, paths["model_path"])
    save_object(strong_features, paths["features_path"])

    logger.info("Training Pipeline Completed. Best Model: %s (AUC=%.4f)",
                best_name, best_result["auc"])


if __name__ == "__main__":
    run_training_pipeline()
