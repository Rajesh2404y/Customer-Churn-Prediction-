import yaml
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    logger.info("Config loaded from %s", path)
    return config


def get_paths(config: dict) -> dict:
    root = Path(__file__).resolve().parent.parent.parent
    return {k: root / v for k, v in config["paths"].items()}
