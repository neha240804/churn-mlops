import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
from scipy.stats import randint, uniform
from xgboost import XGBClassifier

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)

from src.config import load_config
from src.logger import logger
from src.preprocessing import preprocess_data


def get_models(random_state):

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=random_state
        ),
        "XGBoost": XGBClassifier(
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=1,
        ),
    }


def get_search(model_name, model, cv, scale_pos_weight, random_state):
    """Return a hyperparameter search for the model, or None to fit as-is."""

    if model_name == "Random Forest":
        return GridSearchCV(
            model,
            {
                "n_estimators": [200, 400],
                "max_depth": [6, 10, None],
                "min_samples_leaf": [1, 5, 10],
            },
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
        )

    if model_name == "XGBoost":
        return RandomizedSearchCV(
            model,
            {
                "n_estimators": randint(100, 600),
                "max_depth": randint(2, 6),
                "learning_rate": uniform(0.01, 0.15),
                "subsample": uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.5, 0.5),
                "min_child_weight": randint(1, 10),
                "reg_lambda": uniform(0.5, 5),
                "gamma": uniform(0, 2),
                "scale_pos_weight": [1, scale_pos_weight],
            },
            n_iter=60,
            scoring="roc_auc",
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
        )

    return None


def tune_threshold(y_true, y_prob):
    """Pick the probability cut-off that maximises F1 for the churn class."""

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best = int(np.argmax(f1[:-1]))
    return float(thresholds[best])


def evaluate(y_true, y_prob, threshold):

    y_pred = (y_prob >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def train_models():

    config = load_config()
    random_state = config["training"]["random_state"]

    X_train, X_test, y_train, y_test = preprocess_data()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    best = {"cv_roc_auc": -1.0}

    mlflow.set_experiment("Customer Churn Prediction")

    for model_name, model in get_models(random_state).items():

        with mlflow.start_run(run_name=model_name):

            search = get_search(
                model_name, model, cv, scale_pos_weight, random_state
            )

            if search is not None:
                print(f"\nTuning {model_name}...")
                search.fit(X_train, y_train)
                model = search.best_estimator_
                mlflow.log_params(search.best_params_)

            # Out-of-fold probabilities on the training set: used for model
            # selection and threshold tuning, so the test set stays unseen.
            oof_prob = cross_val_predict(
                clone(model), X_train, y_train,
                cv=cv, method="predict_proba",
            )[:, 1]
            cv_roc_auc = roc_auc_score(y_train, oof_prob)
            threshold = tune_threshold(y_train, oof_prob)

            model.fit(X_train, y_train)
            test_prob = model.predict_proba(X_test)[:, 1]

            metrics = evaluate(y_test, test_prob, threshold)
            default_metrics = evaluate(y_test, test_prob, 0.5)

            mlflow.log_param("model", model_name)
            mlflow.log_param("threshold", round(threshold, 4))
            mlflow.log_metric("cv_roc_auc", cv_roc_auc)
            for name, value in metrics.items():
                mlflow.log_metric(name, value)
            mlflow.log_metric("f1_at_0.5", default_metrics["f1_score"])

            if model_name == "XGBoost":
                mlflow.xgboost.log_model(xgb_model=model, name="model")
            else:
                mlflow.sklearn.log_model(sk_model=model, name="model")

            print("=" * 50)
            print(f"{model_name}  (threshold={threshold:.2f})")
            print("=" * 50)
            print(f"CV ROC-AUC: {cv_roc_auc:.4f}")
            for name, value in metrics.items():
                print(f"{name:10s}: {value:.4f}")
            print(f"F1 @ 0.5  : {default_metrics['f1_score']:.4f}")

            if cv_roc_auc > best["cv_roc_auc"]:
                best = {
                    "model_name": model_name,
                    "model": model,
                    "cv_roc_auc": cv_roc_auc,
                    "threshold": threshold,
                    "test_metrics": metrics,
                }

    joblib.dump(best["model"], config["artifacts"]["model_path"])

    metadata = {
        "model_name": best["model_name"],
        "threshold": round(best["threshold"], 4),
        "cv_roc_auc": round(best["cv_roc_auc"], 4),
        "test_metrics": {
            k: round(float(v), 4) for k, v in best["test_metrics"].items()
        },
    }
    metadata_path = Path(config["artifacts"]["metadata_path"])
    metadata_path.write_text(json.dumps(metadata, indent=2))

    logger.info(
        f"Best model saved: {best['model_name']} "
        f"(CV ROC-AUC={best['cv_roc_auc']:.4f}, "
        f"threshold={best['threshold']:.2f})"
    )
    print(
        f"\nBest model: {best['model_name']} "
        f"(CV ROC-AUC={best['cv_roc_auc']:.4f}, "
        f"threshold={best['threshold']:.2f})"
    )

    return best["model_name"], best["test_metrics"]["roc_auc"]


if __name__ == "__main__":
    train_models()
