"""Обучение регрессии, оценка и регистрация модели оценки квартир."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from service.predict import BASELINE_PRICE, FEATURES


# ----------------------------- Конфигурация -----------------------------
DATA_PATH = "features/train_features.csv"
TARGET_COL = "price"

FEATURE_COLS = list(FEATURES)

PARAMS = {
    "model": "ridge",          # "linear" | "ridge"
    "alpha": 100,              # только для ridge
    "test_size": 0.2,
    "random_state": 42,
    "log_target": True,        # обучать на log1p(price), предсказывать в рублях
}

EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = "LinReg"
CHAMPION_TAG = "champion"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")


# ----------------------------- Загрузка данных -----------------------------
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл с фичами: {path}")

    df = pd.read_csv(path)
    print(f"Загружено строк: {len(df)}")
    print(f"Колонки: {list(df.columns)}")

    missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки: {missing}")

    df = df[FEATURE_COLS + [TARGET_COL]].copy()
    before = len(df)
    df = df.dropna()
    df = df[(df[TARGET_COL] > 0) & (df["total_meters"] > 0) & (df["floors_count"] >= 1)]

    print(f"После чистки: {len(df)} (удалено {before - len(df)})")

    if len(df) < 50:
        raise ValueError("Слишком мало данных для обучения (<50 строк).")

    # Выравниваем типы данных под то, что присылает Flask-сервис
    df["total_meters"] = df["total_meters"].astype("float64")
    df["floors_count"] = df["floors_count"].astype("int64")
    for col in ("rooms_1", "rooms_2", "rooms_3"):
        df[col] = df[col].astype("int64")
    for col in ("first_floor", "last_floor"):
        df[col] = df[col].astype(bool)

    return df


# ----------------------------- Модель -----------------------------
def build_model(params: dict):
    if params["model"] == "ridge":
        reg = Ridge(alpha=params["alpha"], random_state=params["random_state"])
    else:
        reg = LinearRegression()

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", reg),
    ])

    if params["log_target"]:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipe


# ----------------------------- Метрики -----------------------------
def evaluate(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


# ----------------------------- Обучение -----------------------------
def train(data_path=DATA_PATH, tracking_uri=MLFLOW_TRACKING_URI, params=None, promote=True):
    params = {**PARAMS, **(params or {})}
    df = load_data(data_path)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL].astype("float64")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params["test_size"], random_state=params["random_state"],
    )
    model = build_model(params)
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    train_metrics = evaluate(y_train, y_pred_train)
    test_metrics = evaluate(y_test, y_pred_test)
    baselines = {
        "test_constant_mae": mean_absolute_error(y_test, np.full(len(y_test), BASELINE_PRICE)),
        "test_median_mae": mean_absolute_error(y_test, np.full(len(y_test), y_train.median())),
    }
    qualifies = test_metrics["mae"] < min(baselines.values())

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=params["model"]) as run:
        git = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        mlflow.set_tags({
            "data_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
            "git_commit": git.stdout.strip() or "unknown",
        })
        mlflow.log_params({
            **params,
            "n_samples": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "features": ",".join(FEATURE_COLS),
        })
        mlflow.log_metrics({
            **{f"train_{key}": score for key, score in train_metrics.items()},
            **{f"test_{key}": score for key, score in test_metrics.items()},
            **baselines,
        })

        fitted_pipe = model.regressor_ if params["log_target"] else model
        weights = fitted_pipe.named_steps["regressor"].coef_
        coefficients = dict(zip(FEATURE_COLS, map(float, weights), strict=True))
        mlflow.log_dict(coefficients, "coefficients.json")
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "test_predictions.csv"
            predictions = X_test.assign(
                y_true=y_test, y_pred=y_pred_test, abs_error=np.abs(y_test - y_pred_test),
            )
            predictions.to_csv(pred_path, index=False)
            mlflow.log_artifact(str(pred_path), artifact_path="predictions")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_train.head(3),
            signature=infer_signature(X_train, y_pred_train),
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        version = model_info.registered_model_version
        if promote and qualifies:
            client = MlflowClient()
            client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_TAG, version)
            print(f"Модель {REGISTERED_MODEL_NAME} v{version} получила алиас @{CHAMPION_TAG}.")
        else:
            print(f"Модель {REGISTERED_MODEL_NAME} v{version} зарегистрирована как кандидат.")

        print(f"MLflow run_id: {run.info.run_id}")
        print(f"Тестовые метрики: {test_metrics}. Контрольные MAE: {baselines}.")
        return run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA_PATH, help="Путь к CSV с признаками")
    parser.add_argument("--tracking-uri", default=MLFLOW_TRACKING_URI, help="Хранилище MLflow")
    parser.add_argument("--model", choices=("ridge", "linear"), default=PARAMS["model"])
    parser.add_argument("--alpha", type=float, default=PARAMS["alpha"], help="Коэффициент Ridge")
    parser.add_argument(
        "--no-promote", action="store_true", help="Зарегистрировать кандидата без смены алиаса",
    )
    args = parser.parse_args()
    train(args.data, args.tracking_uri, {"model": args.model, "alpha": args.alpha}, not args.no_promote)
