import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest
from src.data.data_ingestion import load_dataset
from src.data.data_transformation import clean

DATA_PATH = Path("data/customer_churn.csv")


def load_and_clean(path=DATA_PATH):
    df = load_dataset(path)
    return clean(df, ["customerID"])


def test_load_returns_dataframe():
    df = load_and_clean(DATA_PATH)
    assert isinstance(df, pd.DataFrame)


def test_no_missing_values():
    df = load_and_clean(DATA_PATH)
    assert df.isnull().sum().sum() == 0


def test_no_customer_id_column():
    df = load_and_clean(DATA_PATH)
    assert "customerID" not in df.columns


def test_total_charges_is_numeric():
    df = load_and_clean(DATA_PATH)
    assert pd.api.types.is_numeric_dtype(df["TotalCharges"])


def test_churn_column_exists():
    df = load_and_clean(DATA_PATH)
    assert "Churn" in df.columns


def test_row_count_after_cleaning():
    df = load_and_clean(DATA_PATH)
    assert len(df) > 7000
