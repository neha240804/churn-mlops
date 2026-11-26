"""
Measure /predict latency.

Usage:
    python scripts/latency_test.py http://127.0.0.1:8000/predict 200
"""
import statistics, sys, time, requests

URL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200

payload = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35, "TotalCharges": 70.35,
}

s = requests.Session()
for _ in range(10):
    s.post(URL, json=payload, timeout=120)

times = []
for _ in range(N):
    t = time.perf_counter()
    r = s.post(URL, json=payload, timeout=60)
    r.raise_for_status()
    times.append((time.perf_counter() - t) * 1000)

times.sort()
print("response:", r.json())
print(f"n={N}  p50={statistics.median(times):.1f} ms  "
      f"p95={times[int(N * 0.95)]:.1f} ms  max={times[-1]:.1f} ms")
