import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from src.utils.logger import get_logger

logger = get_logger(__name__)


def find_optimal_threshold(y_test, probs, threshold_range=(0.25, 0.55), step=0.05) -> float:
    best_t, best_f1 = 0.5, 0.0
    logger.info("Finding optimal threshold...")
    print("\n{:<12} {:<10} {:<10} {:<10}".format("Threshold", "F1", "Recall", "Precision"))
    print("-" * 42)
    for t in np.arange(threshold_range[0], threshold_range[1], step):
        pred = (probs > t).astype(int)
        f1  = f1_score(y_test, pred)
        rec = (y_test[pred == 1] == 1).sum() / y_test.sum() if y_test.sum() > 0 else 0
        pre = (y_test[pred == 1] == 1).mean() if pred.sum() > 0 else 0.0
        print("{:<12.2f} {:<10.4f} {:<10.4f} {:<10.4f}".format(t, f1, rec, pre))
        if f1 > best_f1:
            best_f1 = f1
            best_t  = round(float(t), 2)
    logger.info("Best threshold: %.2f (F1=%.4f)", best_t, best_f1)
    return best_t


def save_plot(fig, path) -> None:
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Plot saved: %s", path)
