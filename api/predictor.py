import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import load_config
from src.logger import logger


config = load_config()

# Load model, preprocessor and decision threshold once when the API starts
model = joblib.load(config["artifacts"]["model_path"])
preprocessor = joblib.load(config["artifacts"]["preprocessor_path"])

metadata_path = Path(config["artifacts"]["metadata_path"])
if metadata_path.exists():
    THRESHOLD = json.loads(metadata_path.read_text())["threshold"]
else:
    THRESHOLD = 0.5
    logger.warning("model_meta.json not found; using threshold 0.5")


def predict_customer(customer_data):

    logger.info("Prediction request received")

    df = pd.DataFrame([customer_data])
    transformed_data = preprocessor.transform(df)

    churn_probability = float(model.predict_proba(transformed_data)[0, 1])
    prediction = int(churn_probability >= THRESHOLD)

    logger.info(
        f"Prediction: {prediction}, Churn probability: {churn_probability:.4f}"
    )

    return {
        "prediction": "Yes" if prediction == 1 else "No",
        "probability": round(churn_probability, 4),
        "threshold": THRESHOLD,
    }
