import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)


def clean(df: pd.DataFrame, drop_columns: list) -> pd.DataFrame:
    logger.info("Starting data cleaning...")
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    before = len(df)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df.drop(columns=drop_columns, errors="ignore", inplace=True)
    logger.info("Removed %d rows. Final shape: %s", before - len(df), df.shape)
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Encoding categorical variables...")
    df = pd.get_dummies(df, drop_first=True)
    logger.info("Encoding done. Total features: %d", df.shape[1])
    return df


def split_features_target(df: pd.DataFrame, target: str) -> tuple:
    if target not in df.columns:
        raise ValueError("Target column '{}' not found.".format(target))
    X = df.drop(target, axis=1)
    y = df[target].astype(int)
    logger.info("Features: %d | Target: %s", X.shape[1], target)
    return X, y
