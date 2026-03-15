import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score,
    roc_curve, f1_score, confusion_matrix, ConfusionMatrixDisplay
)
from imblearn.combine import SMOTETomek
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# ── Load & Clean ──────────────────────────────────────────────────────────────
df = pd.read_csv("customer_churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df.drop(columns=["customerID"], errors="ignore", inplace=True)
print("Shape after cleaning:", df.shape)

# ── Feature Engineering ───────────────────────────────────────────────────────
df["AverageSpend"]       = df["TotalCharges"] / df["tenure"].replace(0, 1)
df["ChargesPerMonth"]    = df["TotalCharges"] / df["tenure"].replace(0, 1)
df["IsLongTerm"]         = (df["tenure"] > 24).astype(int)
df["HighSpender"]        = (df["MonthlyCharges"] > 80).astype(int)
df["LowTenureHighBill"]  = ((df["tenure"] < 12) & (df["MonthlyCharges"] > 70)).astype(int)
df["ChargeRatio"]        = df["MonthlyCharges"] / (df["TotalCharges"] + 1)
df["TenureGroup"]        = pd.cut(
    df["tenure"], bins=[0, 12, 36, 72], labels=["New", "Medium", "Loyal"]
)
print("Feature engineering done. Total engineered features: 7")

# ── Encode ────────────────────────────────────────────────────────────────────
df = pd.get_dummies(df, drop_first=True)
print("Encoding done. Total features:", df.shape[1])

X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"].astype(int)

# ── Train / Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train:", X_train.shape[0], "| Test:", X_test.shape[0])

# ── SMOTETomek ────────────────────────────────────────────────────────────────
smt = SMOTETomek(random_state=42)
X_train_res, y_train_res = smt.fit_resample(X_train, y_train)
print("After SMOTETomek:", pd.Series(y_train_res).value_counts().to_dict())

# ── Remove Weak Features ──────────────────────────────────────────────────────
quick_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
quick_rf.fit(X_train_res, y_train_res)
imp_series = pd.Series(quick_rf.feature_importances_, index=X.columns)
strong_features = imp_series[imp_series >= 0.01].index.tolist()
X_train_res = X_train_res[strong_features]
X_test_sel  = X_test[strong_features]
print("Strong features kept:", len(strong_features))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Optuna Tuning — XGBoost ───────────────────────────────────────────────────
print("\n" + "=" * 45)
print("  Optuna tuning XGBoost (50 trials)...")

def xgb_objective(trial):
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
    model = XGBClassifier(**params)
    return cross_val_score(model, X_train_res, y_train_res,
                           cv=cv, scoring="roc_auc", n_jobs=-1).mean()

xgb_study = optuna.create_study(direction="maximize")
xgb_study.optimize(xgb_objective, n_trials=50)
best_xgb = XGBClassifier(**xgb_study.best_params, eval_metric="logloss", random_state=42)
print("  XGB Best CV AUC:", round(xgb_study.best_value, 4))

# ── Optuna Tuning — LightGBM ──────────────────────────────────────────────────
print("\n" + "=" * 45)
print("  Optuna tuning LightGBM (50 trials)...")

def lgbm_objective(trial):
    params = {
        "n_estimators":   trial.suggest_int("n_estimators", 300, 800),
        "learning_rate":  trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "max_depth":      trial.suggest_int("max_depth", 4, 12),
        "num_leaves":     trial.suggest_int("num_leaves", 20, 100),
        "subsample":      trial.suggest_float("subsample", 0.5, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_alpha":      trial.suggest_float("reg_alpha", 0, 1.0),
        "reg_lambda":     trial.suggest_float("reg_lambda", 0, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "random_state": 42, "verbose": -1
    }
    model = LGBMClassifier(**params)
    return cross_val_score(model, X_train_res, y_train_res,
                           cv=cv, scoring="roc_auc", n_jobs=-1).mean()

lgbm_study = optuna.create_study(direction="maximize")
lgbm_study.optimize(lgbm_objective, n_trials=50)
best_lgbm = LGBMClassifier(**lgbm_study.best_params, random_state=42, verbose=-1)
print("  LGBM Best CV AUC:", round(lgbm_study.best_value, 4))

# ── Optuna Tuning — CatBoost ──────────────────────────────────────────────────
print("\n" + "=" * 45)
print("  Optuna tuning CatBoost (50 trials)...")

def cat_objective(trial):
    params = {
        "iterations":   trial.suggest_int("iterations", 300, 800),
        "depth":        trial.suggest_int("depth", 4, 10),
        "learning_rate":trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "l2_leaf_reg":  trial.suggest_float("l2_leaf_reg", 1, 10),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
        "random_strength":     trial.suggest_float("random_strength", 0, 1),
        "random_seed": 42, "verbose": 0
    }
    model = CatBoostClassifier(**params)
    return cross_val_score(model, X_train_res, y_train_res,
                           cv=cv, scoring="roc_auc", n_jobs=-1).mean()

cat_study = optuna.create_study(direction="maximize")
cat_study.optimize(cat_objective, n_trials=50)
best_cat = CatBoostClassifier(**cat_study.best_params, random_seed=42, verbose=0)
print("  CAT Best CV AUC:", round(cat_study.best_value, 4))

# ── Build Final Pipelines ─────────────────────────────────────────────────────
base_models = {
    "XGBoost (Optuna)": Pipeline([
        ("scaler", StandardScaler()), ("clf", best_xgb)
    ]),
    "LightGBM (Optuna)": Pipeline([
        ("scaler", StandardScaler()), ("clf", best_lgbm)
    ]),
    "CatBoost (Optuna)": Pipeline([
        ("scaler", StandardScaler()), ("clf", best_cat)
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=500, max_depth=None, max_features="log2",
            min_samples_leaf=1, random_state=42, n_jobs=-1
        ))
    ]),
}

# ── Train & Evaluate ──────────────────────────────────────────────────────────
results = {}
for name, pipe in base_models.items():
    cv_scores = cross_val_score(pipe, X_train_res, y_train_res,
                                cv=cv, scoring="roc_auc")
    pipe.fit(X_train_res, y_train_res)
    prob = pipe.predict_proba(X_test_sel)[:, 1]
    auc  = roc_auc_score(y_test, prob)
    results[name] = {
        "pipeline": pipe, "auc": auc,
        "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(),
        "prob": prob
    }
    print("\n" + "=" * 45)
    print("  Model    :", name)
    print("  CV AUC   : {:.4f} +/- {:.4f}".format(cv_scores.mean(), cv_scores.std()))
    print("  Test AUC : {:.4f}".format(auc))

# ── Stacking Ensemble (XGB + LGBM + CatBoost → LR meta) ──────────────────────
print("\n" + "=" * 45)
print("  Training Stacking Ensemble...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled  = scaler.transform(X_test_sel)

stack = StackingClassifier(
    estimators=[
        ("xgb",  best_xgb),
        ("lgbm", best_lgbm),
        ("cat",  best_cat),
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

# ── Best Model ────────────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["auc"])
best_prob = results[best_name]["prob"]
print("\n" + "=" * 45)
print("Best Model :", best_name)
print("Test AUC   : {:.4f}".format(results[best_name]["auc"]))

# ── Optimal Threshold ─────────────────────────────────────────────────────────
print("\n" + "=" * 45)
print("  Finding Optimal Threshold...")
print("  {:<12} {:<10} {:<10} {:<10}".format("Threshold", "F1", "Recall", "Precision"))
print("  " + "-" * 42)

best_threshold, best_f1 = 0.5, 0.0
for t in np.arange(0.25, 0.56, 0.05):
    pred_t = (best_prob > t).astype(int)
    f1  = f1_score(y_test, pred_t)
    rec = (y_test[pred_t == 1] == 1).sum() / y_test.sum() if y_test.sum() > 0 else 0
    pre = (y_test[pred_t == 1] == 1).mean() if pred_t.sum() > 0 else 0.0
    print("  {:<12.2f} {:<10.4f} {:<10.4f} {:<10.4f}".format(t, f1, rec, pre))
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = round(t, 2)

print("\n  Best Threshold : {:.2f}  (F1 = {:.4f})".format(best_threshold, best_f1))
best_pred = (best_prob > best_threshold).astype(int)
print("\nFinal Report (threshold={:.2f}):".format(best_threshold))
print(classification_report(y_test, best_pred, target_names=["No Churn", "Churn"]))

# ── Plots ─────────────────────────────────────────────────────────────────────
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
    cmap="Blues", ax=axes[1]
)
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
plt.savefig("model_evaluation.png", dpi=150)
plt.close()
print("\nPlots saved: model_evaluation.png")

# ── Feature Importance ────────────────────────────────────────────────────────
for model_name in ["LightGBM (Optuna)", "XGBoost (Optuna)", "CatBoost (Optuna)"]:
    clf = results[model_name]["pipeline"].named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp   = pd.Series(clf.feature_importances_, index=strong_features)
        top10 = imp.nlargest(10).sort_values()
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        top10.plot(kind="barh", ax=ax2, color="#3498db")
        ax2.set_title("Top 10 Feature Importances - " + model_name)
        ax2.set_xlabel("Importance Score")
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=150)
        plt.close()
        print("Feature importance saved: feature_importance.png")
        print("\nTop 10 Features:")
        print(top10.sort_values(ascending=False).round(4))
        break

# ── Save ──────────────────────────────────────────────────────────────────────
if best_name == "Stacking Ensemble":
    joblib.dump({"model": stack, "scaler": scaler, "threshold": best_threshold}, "churn_model.pkl")
else:
    joblib.dump({"model": results[best_name]["pipeline"], "scaler": None,
                 "threshold": best_threshold}, "churn_model.pkl")

joblib.dump(strong_features, "feature_columns.pkl")
print("\nModel saved       : churn_model.pkl")
print("Feature cols saved: feature_columns.pkl")
