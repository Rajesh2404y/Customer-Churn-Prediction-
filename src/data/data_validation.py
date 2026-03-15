import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)

EXPECTED_SCHEMA = {
    "tenure":          "int64",
    "MonthlyCharges":  "float64",
    "TotalCharges":    "object",
    "Churn":           "object",
}


def check_missing_values(df: pd.DataFrame) -> None:
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        logger.warning("Missing values found:\n%s", missing)
    else:
        logger.info("No missing values found.")


def check_schema(df: pd.DataFrame) -> None:
    for col, dtype in EXPECTED_SCHEMA.items():
        if col not in df.columns:
            raise ValueError("Expected column missing: {}".format(col))
        if str(df[col].dtype) != dtype:
            logger.warning("Column '%s' expected dtype '%s', got '%s'",
                           col, dtype, df[col].dtype)
    logger.info("Schema validation passed.")


def check_class_balance(df: pd.DataFrame, target: str = "Churn") -> None:
    dist = df[target].value_counts(normalize=True) * 100
    logger.info("Class distribution:\n%s", dist.round(2))
    minority = dist.min()
    if minority < 15:
        logger.warning("Class imbalance detected. Minority class: %.1f%%", minority)


def validate(df: pd.DataFrame) -> None:
    logger.info("Starting data validation...")
    check_missing_values(df)
    check_schema(df)
    check_class_balance(df)
    logger.info("Data validation completed.")
