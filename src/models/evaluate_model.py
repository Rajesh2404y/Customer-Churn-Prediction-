import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay
)
from src.utils.helpers import save_plot
from src.utils.logger import get_logger

logger = get_logger(__name__)


def print_report(y_test, pred, threshold: float) -> None:
    print("\nClassification Report (threshold={:.2f}):".format(threshold))
    print(classification_report(y_test, pred, target_names=["No Churn", "Churn"]))


def save_evaluation_plots(results: dict, y_test, best_name: str,
                          best_pred, best_threshold: float,
                          eval_path, imp_path) -> None:
    logger.info("Saving evaluation plots...")
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle("Model Evaluation", fontsize=14, fontweight="bold")

    # ROC Curves
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["prob"])
        axes[0].plot(fpr, tpr, label="{} ({:.3f})".format(name, res["auc"]))
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7)

    # Confusion Matrix
    cm = confusion_matrix(y_test, best_pred)
    ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"]).plot(
        cmap="Blues", ax=axes[1])
    axes[1].set_title("Confusion Matrix - {} (t={:.2f})".format(best_name, best_threshold))

    # AUC Comparison
    names  = list(results.keys())
    aucs   = [results[n]["auc"] for n in names]
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6", "#1abc9c", "#e74c3c"]
    bars   = axes[2].barh(names, aucs, color=colors[:len(names)])
    axes[2].set_xlim(0.75, 0.92)
    axes[2].set_title("Model AUC Comparison")
    axes[2].set_xlabel("ROC-AUC Score")
    for bar, val in zip(bars, aucs):
        axes[2].text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                     "{:.4f}".format(val), va="center", fontsize=8)

    save_plot(fig, eval_path)
    logger.info("Evaluation plot saved: %s", eval_path)


def save_feature_importance(model, features: list, name: str, path) -> None:
    import pandas as pd
    if not hasattr(model, "feature_importances_"):
        logger.warning("Model %s has no feature_importances_", name)
        return
    imp   = pd.Series(model.feature_importances_, index=features)
    top10 = imp.nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    top10.plot(kind="barh", ax=ax, color="#3498db")
    ax.set_title("Top 10 Feature Importances - " + name)
    ax.set_xlabel("Importance Score")
    save_plot(fig, path)
    logger.info("Feature importance saved: %s", path)
    print("\nTop 10 Features:")
    print(top10.sort_values(ascending=False).round(4))
