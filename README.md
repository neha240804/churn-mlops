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
        │             best model by ROC-AUC ──► model.pkl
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

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.806 | 0.657 | 0.783 | 0.614 | 0.841 |
| Random Forest (tuned) | 0.800 | 0.690 | 0.516 | 0.578 | 0.839 |
| Gradient Boosting | 0.806 | 0.674 | 0.524 | 0.589 | 0.843 |
| **XGBoost (tuned)** | **0.809** | 0.679 | 0.532 | 0.597 | **0.845** |

*Values from MLflow runs; re-run `python pipeline.py` and check `mlflow ui` for the latest numbers.*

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
# → {"prediction": "Yes" | "No", "probability": <confidence of that prediction>}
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
