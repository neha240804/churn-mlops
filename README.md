# Customer Churn Prediction — End-to-End MLOps

Predicts whether a telecom customer is likely to churn, from raw data to a deployed, monitored API.

**Stack:** Python · scikit-learn · XGBoost · MLflow · DVC · FastAPI · Pydantic · Docker · GitHub Actions · Evidently AI · Streamlit · Render

## Live Demo

- **Streamlit app:** https://churn-mlops-e7t2pa9qxg7i7224uuinbb.streamlit.app/
- **FastAPI backend (Render):** https://churn-mlops-7tul.onrender.com
- **Swagger API docs:** https://churn-mlops-7tul.onrender.com/docs

## Architecture

```
 Raw CSV (DVC-tracked)
        │
        ▼
 data_ingestion.py ── schema + data-quality validation
        │
        ▼
 preprocessing.py ─── ColumnTransformer (impute → scale / one-hot) ──► preprocessor.pkl
        │
        ▼
 train.py ─────────── 4 models + GridSearchCV, all runs logged to MLflow
        │             best by CV ROC-AUC, F1-tuned threshold ──► model.pkl
        ▼
 api/ (FastAPI) ───── /predict with Pydantic validation, Dockerized, deployed on Render
        │
        ▼
 streamlit_app.py ─── web UI that calls the deployed API

 monitoring/drift_monitor.py ── Evidently data-drift report (HTML)
 .github/workflows ──────────── CI: install + pytest on every push / PR to main
```

## Results

Dataset: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), 7,043 customers, 19 features, stratified 80/20 split.

Models are tuned and compared with 5-fold stratified cross-validation on the training set only. The best model (by CV ROC-AUC) is then scored once on the held-out test set. Its decision threshold is tuned on out-of-fold predictions to maximise F1 for the churn class. The default threshold of 0.5 misses about half of the customers who churn.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.57 | 0.764 | 0.540 | 0.735 | 0.623 | 0.846 |
| Random Forest (tuned) | 0.34 | 0.774 | 0.555 | 0.743 | 0.635 | 0.843 |
| Gradient Boosting | 0.32 | 0.773 | 0.553 | **0.751** | 0.637 | 0.842 |
| **XGBoost (tuned, deployed)** | 0.34 | **0.781** | **0.568** | 0.735 | **0.641** | **0.847** |

**Impact of threshold tuning + feature engineering on the deployed XGBoost model** (same test set):

| | Before (0.5 threshold) | After (tuned threshold) |
|---|---|---|
| Recall (churners caught) | 0.532 | **0.735** (+38%) |
| F1 | 0.597 | **0.641** |
| ROC-AUC | 0.845 | **0.847** |
| Accuracy | 0.809 | 0.781 |

Accuracy drops slightly because the model now flags more customers as at-risk. That is the intended trade-off for churn, where missing a churner usually costs more than a false alarm. Engineered features: number of subscribed services, average monthly spend, its gap from the current charge, and a new-customer flag.

*From a single run of `python pipeline.py` (random_state=42). The threshold and metrics are saved to `data/artifacts/model_meta.json`. Run `mlflow ui` to browse all runs.*

## API Latency

| Environment | Requests | p50 | p95 |
|---|---|---|---|
| Local (uvicorn, model + API only) | 3 runs × 200 | 7.5–7.8 ms | **8.4–9.0 ms** |
| Render free tier (end-to-end, incl. network) | 100 | 284 ms | 340 ms |

Sequential requests after a 10-request warm-up, measured with `scripts/latency_test.py`. The Render figure is dominated by network round-trip and free-tier hosting, not inference.

## Quickstart

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
dvc pull                                            # fetch the raw dataset

python pipeline.py            # train + save best model
python pipeline.py --drift    # also build monitoring/drift_report.html
mlflow ui                     # browse experiments at http://127.0.0.1:5000
```

### Run the API

```bash
uvicorn api.main:app --reload            # http://127.0.0.1:8000/docs
# or
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35, "TotalCharges": 70.35
}'
# → {"prediction": "Yes" | "No", "probability": <churn probability>, "threshold": 0.3446}
```

### Run the UI

```bash
streamlit run streamlit_app.py
```

## Tests

```bash
python -m pytest
```

Covers config loading, model artifact loading and output validity, and API integration (`/health`, valid predictions, 422 on invalid input).

## Monitoring

`monitoring/drift_monitor.py` compares a sample against the training data with Evidently's `DataDriftPreset`. It currently **simulates** drift (a 25% increase in `MonthlyCharges`) to demonstrate detection; swap in real production inputs to use it live.

## Project structure

```
api/            FastAPI app, Pydantic schema, predictor
config/         config.yaml (paths, split settings)
data/           raw (DVC) and model artifacts
monitoring/     Evidently drift detection
src/            ingestion, preprocessing, training, logging
tests/          pytest suite
pipeline.py     end-to-end training entry point
```
