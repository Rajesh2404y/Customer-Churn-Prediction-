import pandas as pd
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_dataset(path: Path) -> pd.DataFrame:
    logger.info("Loading dataset from %s", path)
    if not Path(path).exists():
        raise FileNotFoundError("Dataset not found: {}".format(path))
    df = pd.read_csv(path)
    logger.info("Dataset loaded. Shape: %s", df.shape)
    return df


def verify_structure(df: pd.DataFrame, required_columns: list) -> None:
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: {}".format(missing))
    logger.info("Dataset structure verified. All required columns present.")
