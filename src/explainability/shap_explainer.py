import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def explain(model, X_sample, feature_names: list, plots_dir: Path) -> None:
    try:
        import shap
    except ImportError:
        logger.warning("SHAP not installed. Run: pip install shap")
        return

    logger.info("Generating SHAP explanations...")
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Use TreeExplainer for tree-based models
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
    except Exception:
        explainer = shap.Explainer(model, X_sample)
        shap_values = explainer(X_sample).values

    # Handle binary classification output
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    # Summary plot
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_sample,
                      feature_names=feature_names,
                      show=False, plot_type="bar")
    plt.tight_layout()
    summary_path = plots_dir / "shap_summary_plot.png"
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("SHAP summary plot saved: %s", summary_path)

    # Feature importance plot
    mean_abs = np.abs(shap_vals).mean(axis=0)
    import pandas as pd
    imp = pd.Series(mean_abs, index=feature_names).nlargest(10).sort_values()
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    imp.plot(kind="barh", ax=ax2, color="#e74c3c")
    ax2.set_title("SHAP Feature Importance (Top 10)")
    ax2.set_xlabel("Mean |SHAP Value|")
    plt.tight_layout()
    imp_path = plots_dir / "shap_feature_importance.png"
    plt.savefig(imp_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("SHAP feature importance saved: %s", imp_path)
