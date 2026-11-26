from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 70.35,
}


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "Healthy"}


def test_predict_valid_customer():
    response = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 200

    body = response.json()
    assert body["prediction"] in {"Yes", "No"}
    assert 0.0 <= body["probability"] <= 1.0
    assert 0.0 < body["threshold"] < 1.0

    # Prediction must agree with the churn probability and threshold
    expected = "Yes" if body["probability"] >= body["threshold"] else "No"
    assert body["prediction"] == expected


def test_predict_missing_field_rejected():
    payload = dict(SAMPLE_CUSTOMER)
    payload.pop("tenure")

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_wrong_type_rejected():
    payload = dict(SAMPLE_CUSTOMER, MonthlyCharges="not-a-number")

    response = client.post("/predict", json=payload)
    assert response.status_code == 422
