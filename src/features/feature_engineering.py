import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src.utils.logger import get_logger

logger = get_logger(__name__)


def engineer_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    logger.info("Starting feature engineering...")
    fe = config["feature_engineering"]
    df = df.copy()

    df["AverageSpend"]      = df["TotalCharges"] / df["tenure"].replace(0, 1)
    df["ChargesPerMonth"]   = df["TotalCharges"] / df["tenure"].replace(0, 1)
    df["IsLongTerm"]        = (df["tenure"] > fe["long_term_threshold"]).astype(int)
    df["HighSpender"]       = (df["MonthlyCharges"] > fe["high_spender_threshold"]).astype(int)
    df["LowTenureHighBill"] = (
        (df["tenure"] < fe["low_tenure_threshold"]) &
        (df["MonthlyCharges"] > fe["high_bill_threshold"])
    ).astype(int)
    df["ChargeRatio"]       = df["MonthlyCharges"] / (df["TotalCharges"] + 1)
    df["TenureGroup"]       = pd.cut(
        df["tenure"],
        bins=fe["tenure_bins"],
        labels=fe["tenure_labels"]
    )

    logger.info("Feature engineering done. Shape: %s", df.shape)
    return df


def select_strong_features(X_train: pd.DataFrame, y_train: pd.Series,
                            X_test: pd.DataFrame, threshold: float = 0.01) -> tuple:
    logger.info("Selecting strong features (threshold=%.2f)...", threshold)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    imp    = pd.Series(rf.feature_importances_, index=X_train.columns)
    strong = imp[imp >= threshold].index.tolist()
    logger.info("Strong features selected: %d / %d", len(strong), len(X_train.columns))
    return X_train[strong], X_test[strong], strong
