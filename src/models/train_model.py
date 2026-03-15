import warnings
warnings.filterwarnings("ignore")

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score
from imblearn.combine import SMOTETomek
from src.utils.logger import get_logger

logger = get_logger(__name__)


def apply_smote(X_train, y_train, random_state: int = 42):
    logger.info("Applying SMOTETomek...")
    smt = SMOTETomek(random_state=random_state)
    X_res, y_res = smt.fit_resample(X_train, y_train)
    import pandas as pd
    logger.info("After SMOTETomek: %s", pd.Series(y_res).value_counts().to_dict())
    return X_res, y_res


def build_pipelines(best_xgb, best_lgbm, best_cat) -> dict:
    from sklearn.preprocessing import StandardScaler
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=500, max_features="log2",
                                           random_state=42, n_jobs=-1))
        ]),
        "XGBoost (Tuned)": Pipeline([
            ("scaler", StandardScaler()), ("clf", best_xgb)
        ]),
        "LightGBM (Tuned)": Pipeline([
            ("scaler", StandardScaler()), ("clf", best_lgbm)
        ]),
    }, best_cat


def train_all(pipelines: dict, best_cat, X_train, y_train,
              X_test, y_test, cv) -> dict:
    results = {}

    for name, pipe in pipelines.items():
        logger.info("Training %s...", name)
        cv_scores = cross_val_score(pipe, X_train, y_train,
                                    cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        auc  = roc_auc_score(y_test, prob)
        results[name] = {"pipeline": pipe, "auc": auc,
                         "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(),
                         "prob": prob}
        logger.info("%s | CV AUC: %.4f +/- %.4f | Test AUC: %.4f",
                    name, cv_scores.mean(), cv_scores.std(), auc)

    # CatBoost — no scaler needed
    logger.info("Training CatBoost (Tuned)...")
    best_cat.fit(X_train.values, y_train)
    cat_prob = best_cat.predict_proba(X_test.values)[:, 1]
    cat_auc  = roc_auc_score(y_test, cat_prob)
    cat_cv   = cross_val_score(best_cat, X_train.values, y_train,
                               cv=cv, scoring="roc_auc", n_jobs=1)
    results["CatBoost (Tuned)"] = {
        "pipeline": best_cat, "auc": cat_auc,
        "cv_mean": cat_cv.mean(), "cv_std": cat_cv.std(),
        "prob": cat_prob
    }
    logger.info("CatBoost | CV AUC: %.4f | Test AUC: %.4f", cat_cv.mean(), cat_auc)
    return results


def train_stacking(best_xgb, best_lgbm, X_train, y_train,
                   X_test, y_test) -> tuple:
    from sklearn.preprocessing import StandardScaler
    logger.info("Training Stacking Ensemble...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    stack = StackingClassifier(
        estimators=[
            ("xgb",  best_xgb),
            ("lgbm", best_lgbm),
            ("rf",   RandomForestClassifier(n_estimators=500, max_features="log2",
                                            random_state=42, n_jobs=-1))
        ],
        final_estimator=LogisticRegression(max_iter=1000, C=1.0),
        cv=5, passthrough=False, n_jobs=-1
    )
    stack.fit(X_train_s, y_train)
    prob = stack.predict_proba(X_test_s)[:, 1]
    auc  = roc_auc_score(y_test, prob)
    logger.info("Stacking Ensemble Test AUC: %.4f", auc)
    return stack, scaler, prob, auc
