import joblib
import pandas as pd

from src.config import load_config
from tests.test_api import SAMPLE_CUSTOMER


def _load_artifacts():
    config = load_config()
    model = joblib.load(config["artifacts"]["model_path"])
    preprocessor = joblib.load(config["artifacts"]["preprocessor_path"])
    return model, preprocessor


def test_artifacts_load():
    model, preprocessor = _load_artifacts()
    assert hasattr(model, "predict_proba")
    assert hasattr(preprocessor, "transform")


def test_model_outputs_valid_probabilities():
    model, preprocessor = _load_artifacts()

    X = preprocessor.transform(pd.DataFrame([SAMPLE_CUSTOMER]))
    proba = model.predict_proba(X)[0]

    assert len(proba) == 2
    assert abs(proba.sum() - 1.0) < 1e-6
    assert int(model.predict(X)[0]) in {0, 1}
