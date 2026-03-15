from src.utils.logger import get_logger

logger = get_logger(__name__)


def select_best_model(results: dict) -> tuple:
    logger.info("Selecting best model...")
    print("\n" + "=" * 55)
    print("{:<25} {:<12} {:<12}".format("Model", "CV AUC", "Test AUC"))
    print("-" * 55)
    for name, res in results.items():
        print("{:<25} {:<12} {:<12}".format(
            name,
            "{:.4f}".format(res["cv_mean"]),
            "{:.4f}".format(res["auc"])
        ))
    print("=" * 55)

    best_name = max(results, key=lambda k: results[k]["auc"])
    best_auc  = results[best_name]["auc"]
    logger.info("Best model: %s (Test AUC=%.4f)", best_name, best_auc)
    print("\nBest Model : {}".format(best_name))
    print("Test AUC   : {:.4f}".format(best_auc))
    return best_name, results[best_name]
