"""
End-to-end training pipeline.

Steps:
    1. Ingest + validate raw data      (src.data_ingestion)
    2. Preprocess + persist transformer (src.preprocessing)
    3. Train, tune, track in MLflow and save the best model (src.train)
    4. (optional) Generate a data-drift report (monitoring.drift_monitor)

Usage:
    python pipeline.py            # train only
    python pipeline.py --drift    # train, then build the drift report
"""

import argparse
import time

from src.logger import logger
from src.train import train_models


def run_pipeline(run_drift: bool = False):

    start = time.perf_counter()
    logger.info("Pipeline started.")

    # Ingestion and preprocessing run inside train_models()
    best_model_name, best_roc_auc = train_models()

    if run_drift:
        from monitoring.drift_monitor import run_drift_detection

        run_drift_detection()

    elapsed = time.perf_counter() - start
    logger.info(
        f"Pipeline finished in {elapsed:.1f}s. "
        f"Best model: {best_model_name} (ROC-AUC={best_roc_auc:.4f})"
    )
    print(f"\nPipeline finished in {elapsed:.1f}s")

    return best_model_name, best_roc_auc


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Churn MLOps pipeline")
    parser.add_argument(
        "--drift",
        action="store_true",
        help="Generate the Evidently data-drift report after training.",
    )
    args = parser.parse_args()

    run_pipeline(run_drift=args.drift)
