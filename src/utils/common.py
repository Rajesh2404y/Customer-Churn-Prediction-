import joblib
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_object(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Saved object to %s", path)


def load_object(path: Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("File not found: {}".format(path))
    obj = joblib.load(path)
    logger.info("Loaded object from %s", path)
    return obj
