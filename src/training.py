import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score,
    roc_curve, f1_score, confusion_matrix, ConfusionMatrixDisplay
)
from imblearn.combine import SMOTETomek
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT          = Path(__file__).resolve().parent.parent
DATA_PATH     = ROOT / "data" / "customer_churn.csv"
MODEL_PATH    = ROOT / "models" / "churn_model.pkl"
FEATURES_PATH = ROOT / "models" / "feature_columns.pkl"
EVAL_PLOT_PATH  = ROOT / "models" / "model_evaluation.png"
IMP_PLOT_PATH   = ROOT / "models" / "feature_importance.png"


def load_and_engineer(path: Path = DATA_PATH) -> tuple:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df.drop(columns=["customerID"], errors="ignore", inplace=True)

    df["AverageSpend"]      = df["TotalCharges"] / df["tenure"].replace(0, 1)
    df["ChargesPerMonth"]   = df["TotalCharges"] / df["tenure"].replace(0, 1)
    df["IsLongTerm"]        = (df["tenure"] > 24).astype(int)
    df["HighSpender"]       = (df["MonthlyCharges"] > 80).astype(int)
    df["LowTenureHighBill"] = ((df["tenure"] < 12) & (df["MonthlyCharges"] > 70)).astype(int)
    df["ChargeRatio"]       = df["MonthlyCharges"] / (df["TotalCharges"] + 1)
    df["TenureGroup"]       = pd.cut(
        df["tenure"], bins=[0, 12, 36, 72], labels=["New", "Medium", "Loyal"]
    )

    df = pd.get_dummies(df, drop_first=True)
    X = df.drop("Churn_Yes", axis=1)
    y = df["Churn_Yes"].astype(int)
    print("Shape:", df.shape, "| Features:", X.shape[1])
    return X, y


def select_strong_features(X_train, y_train, X_test, threshold=0.01):
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    imp = pd.Series(rf.feature_importances_, index=X_train.columns)
    strong = imp[imp >= threshold].index.tolist()
    print("Strong features kept:", len(strong))
    return X_train[strong], X_test[strong], strong


def tune_xgboost(X_train, y_train, cv, n_trials=50):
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
    print("XGB Best CV AUC:", round(study.best_value, 4))
    return XGBClassifier(**study.best_params, eval_metric="logloss", random_state=42)


def tune_lightgbm(X_train, y_train, cv, n_trials=50):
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
    print("LGBM Best CV AUC:", round(study.best_value, 4))
    return LGBMClassifier(**study.best_params, random_state=42, verbose=-1)


def tune_catboost(X_train, y_train, cv, n_trials=50):
    # Use numpy array — CatBoost handles scaling internally, no StandardScaler needed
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
        scores = cross_val_score(CatBoostClassifier(**params), X_arr, y_train,
                                 cv=cv, scoring="roc_auc", n_jobs=1)
        return scores.mean()
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    print("CAT Best CV AUC:", round(study.best_value, 4))
    return CatBoostClassifier(**study.best_params, random_seed=42, verbose=0,
                              allow_writing_files=False)


def find_optimal_threshold(y_test, probs):
    best_t, best_f1 = 0.5, 0.0
    print("\n{:<12} {:<10} {:<10} {:<10}".format("Threshold", "F1", "Recall", "Precision"))
    print("-" * 42)
    for t in np.arange(0.25, 0.56, 0.05):
        pred = (probs > t).astype(int)
        f1  = f1_score(y_test, pred)
        rec = (y_test[pred == 1] == 1).sum() / y_test.sum() if y_test.sum() > 0 else 0
        pre = (y_test[pred == 1] == 1).mean() if pred.sum() > 0 else 0.0
        print("{:<12.2f} {:<10.4f} {:<10.4f} {:<10.4f}".format(t, f1, rec, pre))
        if f1 > best_f1:
            best_f1 = f1
            best_t  = round(t, 2)
    print("\nBest Threshold: {:.2f}  (F1={:.4f})".format(best_t, best_f1))
    return best_t


def save_evaluation_plots(results, y_test, best_name, best_pred, best_threshold):
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle("Model Evaluation", fontsize=14, fontweight="bold")

    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["prob"])
        axes[0].plot(fpr, tpr, label="{} ({:.3f})".format(name, res["auc"]))
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7)

    cm = confusion_matrix(y_test, best_pred)
    ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"]).plot(
        cmap="Blues", ax=axes[1])
    axes[1].set_title("Confusion Matrix - {} (t={:.2f})".format(best_name, best_threshold))

    names  = list(results.keys())
    aucs   = [results[n]["auc"] for n in names]
    colors = ["#e67e22", "#9b59b6", "#1abc9c", "#2ecc71", "#e74c3c"]
    bars   = axes[2].barh(names, aucs, color=colors[:len(names)])
    axes[2].set_xlim(0.75, 0.92)
    axes[2].set_title("Model AUC Comparison")
    axes[2].set_xlabel("ROC-AUC Score")
    for bar, val in zip(bars, aucs):
        axes[2].text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                     "{:.4f}".format(val), va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(EVAL_PLOT_PATH, dpi=150)
    plt.close()
    print("Evaluation plot saved:", EVAL_PLOT_PATH)


def save_importance_plot(model, features, name):
    if hasattr(model, "feature_importances_"):
        imp   = pd.Series(model.feature_importances_, index=features)
        top10 = imp.nlargest(10).sort_values()
        fig, ax = plt.subplots(figsize=(9, 5))
        top10.plot(kind="barh", ax=ax, color="#3498db")
        ax.set_title("Top 10 Feature Importances - " + name)
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        plt.savefig(IMP_PLOT_PATH, dpi=150)
        plt.close()
        print("Feature importance saved:", IMP_PLOT_PATH)
        print("\nTop 10 Features:")
        print(top10.sort_values(ascending=False).round(4))


if __name__ == "__main__":
    # Load & engineer
    X, y = load_and_engineer()

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("Train:", X_train.shape[0], "| Test:", X_test.shape[0])

    # SMOTETomek
    smt = SMOTETomek(random_state=42)
    X_train_res, y_train_res = smt.fit_resample(X_train, y_train)
    print("After SMOTETomek:", pd.Series(y_train_res).value_counts().to_dict())

    # Feature selection
    X_train_res, X_test_sel, strong_features = select_strong_features(
        X_train_res, y_train_res, X_test
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Tune models
    print("\n" + "=" * 45)
    print("Tuning XGBoost...")
    best_xgb = tune_xgboost(X_train_res, y_train_res, cv)

    print("\n" + "=" * 45)
    print("Tuning LightGBM...")
    best_lgbm = tune_lightgbm(X_train_res, y_train_res, cv)

    print("\n" + "=" * 45)
    print("Tuning CatBoost...")
    best_cat = tune_catboost(X_train_res, y_train_res, cv)

    # Base model pipelines
    base_models = {
        "XGBoost (Optuna)": Pipeline([("scaler", StandardScaler()), ("clf", best_xgb)]),
        "LightGBM (Optuna)": Pipeline([("scaler", StandardScaler()), ("clf", best_lgbm)]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=500, max_features="log2",
                                           random_state=42, n_jobs=-1))
        ]),
    }

    # Train & evaluate
    results = {}
    for name, pipe in base_models.items():
        cv_scores = cross_val_score(pipe, X_train_res, y_train_res,
                                    cv=cv, scoring="roc_auc")
        pipe.fit(X_train_res, y_train_res)
        prob = pipe.predict_proba(X_test_sel)[:, 1]
        auc  = roc_auc_score(y_test, prob)
        results[name] = {"pipeline": pipe, "auc": auc,
                         "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(),
                         "prob": prob}
        print("\n" + "=" * 45)
        print("  Model    :", name)
        print("  CV AUC   : {:.4f} +/- {:.4f}".format(cv_scores.mean(), cv_scores.std()))
        print("  Test AUC : {:.4f}".format(auc))

    # CatBoost evaluated separately (no scaler, uses numpy arrays)
    best_cat.fit(X_train_res.values, y_train_res)
    cat_prob = best_cat.predict_proba(X_test_sel.values)[:, 1]
    cat_auc  = roc_auc_score(y_test, cat_prob)
    cat_cv   = cross_val_score(best_cat, X_train_res.values, y_train_res,
                               cv=cv, scoring="roc_auc", n_jobs=1)
    results["CatBoost (Optuna)"] = {
        "pipeline": best_cat, "auc": cat_auc,
        "cv_mean": cat_cv.mean(), "cv_std": cat_cv.std(),
        "prob": cat_prob
    }
    print("\n" + "=" * 45)
    print("  Model    : CatBoost (Optuna)")
    print("  CV AUC   : {:.4f} +/- {:.4f}".format(cat_cv.mean(), cat_cv.std()))
    print("  Test AUC : {:.4f}".format(cat_auc))

    # Stacking ensemble
    print("\n" + "=" * 45)
    print("Training Stacking Ensemble...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled  = scaler.transform(X_test_sel)

    stack = StackingClassifier(
        estimators=[
            ("xgb",  best_xgb), ("lgbm", best_lgbm),
            ("rf",   RandomForestClassifier(n_estimators=500, max_features="log2",
                                            random_state=42, n_jobs=-1))
        ],
        final_estimator=LogisticRegression(max_iter=1000, C=1.0),
        cv=5, passthrough=False, n_jobs=-1
    )
    stack.fit(X_train_scaled, y_train_res)
    stack_prob = stack.predict_proba(X_test_scaled)[:, 1]
    stack_auc  = roc_auc_score(y_test, stack_prob)
    results["Stacking Ensemble"] = {
        "pipeline": stack, "auc": stack_auc,
        "cv_mean": stack_auc, "cv_std": 0.0,
        "prob": stack_prob, "scaler": scaler
    }
    print("  Test AUC : {:.4f}".format(stack_auc))

    # Best model
    best_name = max(results, key=lambda k: results[k]["auc"])
    best_prob = results[best_name]["prob"]
    print("\n" + "=" * 45)
    print("Best Model :", best_name)
    print("Test AUC   : {:.4f}".format(results[best_name]["auc"]))

    # Optimal threshold
    best_threshold = find_optimal_threshold(y_test, best_prob)
    best_pred = (best_prob > best_threshold).astype(int)
    print(classification_report(y_test, best_pred, target_names=["No Churn", "Churn"]))

    # Plots
    save_evaluation_plots(results, y_test, best_name, best_pred, best_threshold)
    for mn in ["LightGBM (Optuna)", "XGBoost (Optuna)", "CatBoost (Optuna)"]:
        if mn == "CatBoost (Optuna)":
            clf = results[mn]["pipeline"]  # CatBoost stored directly, not in pipeline
        else:
            clf = results[mn]["pipeline"].named_steps["clf"]
        save_importance_plot(clf, strong_features, mn)
        break

    # Save
    if best_name == "Stacking Ensemble":
        joblib.dump({"model": stack, "scaler": scaler,
                     "threshold": best_threshold}, MODEL_PATH)
    else:
        joblib.dump({"model": results[best_name]["pipeline"],
                     "scaler": None, "threshold": best_threshold}, MODEL_PATH)

    joblib.dump(strong_features, FEATURES_PATH)
    print("\nModel saved       :", MODEL_PATH)
    print("Feature cols saved:", FEATURES_PATH)
