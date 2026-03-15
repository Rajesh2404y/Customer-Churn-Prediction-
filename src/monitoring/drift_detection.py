import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from src.utils.logger import get_logger

logger = get_logger(__name__)


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame,
                 reports_dir: Path, p_threshold: float = 0.05) -> dict:
    logger.info("Running drift detection...")
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    drift_results = {}
    numeric_cols = reference.select_dtypes(include=np.number).columns.tolist()

    for col in numeric_cols:
        if col not in current.columns:
            continue
        stat, p_value = stats.ks_2samp(reference[col].dropna(), current[col].dropna())
        drifted = p_value < p_threshold
        drift_results[col] = {
            "ks_statistic": round(stat, 4),
            "p_value":      round(p_value, 4),
            "drifted":      drifted
        }
        if drifted:
            logger.warning("Drift detected in '%s' (p=%.4f)", col, p_value)

    drifted_count = sum(1 for v in drift_results.values() if v["drifted"])
    logger.info("Drift detection complete. %d / %d features drifted.",
                drifted_count, len(drift_results))

    # Save report
    report_path = reports_dir / "drift_report.csv"
    pd.DataFrame(drift_results).T.to_csv(report_path)
    logger.info("Drift report saved: %s", report_path)
    return drift_results
