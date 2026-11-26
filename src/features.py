import pandas as pd

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

BASE_NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

ENGINEERED_FEATURES = [
    "NumServices",
    "AvgMonthlySpend",
    "ChargeDelta",
    "IsNewCustomer",
]

NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_FEATURES


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features. Used inside the saved preprocessor, so the
    API applies exactly the same transformation at prediction time.
    """

    X = X.copy()

    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

    # How many add-on services the customer has
    X["NumServices"] = (X[SERVICE_COLUMNS] == "Yes").sum(axis=1)

    # Average historical spend per month vs. current monthly charge
    X["AvgMonthlySpend"] = (
        X["TotalCharges"].fillna(0) / X["tenure"].clip(lower=1)
    )
    X["ChargeDelta"] = X["MonthlyCharges"] - X["AvgMonthlySpend"]

    # Churn risk is highest in the first months
    X["IsNewCustomer"] = (X["tenure"] <= 6).astype(int)

    return X
