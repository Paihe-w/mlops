import mlflow
import numpy as np
import pandas as pd

from service import predict
from train import FEATURE_COLS, REGISTERED_MODEL_NAME, train


def test_training_logs_metrics_and_loads_registered_champion(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = pd.DataFrame(0, index=range(100), columns=FEATURE_COLS)
    data["total_meters"] = np.linspace(25, 100, len(data))
    data["floors_count"] = 12
    data["rooms_2"] = 1
    data["first_floor"] = False
    data["last_floor"] = False
    data["price"] = 1_000_000 + 170_000 * data["total_meters"]
    csv_path = tmp_path / "features.csv"
    data.to_csv(csv_path, index=False)

    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    previous_uri = mlflow.get_tracking_uri()
    try:
        run_id = train(csv_path, uri, {"model": "linear", "log_target": False})
        client = mlflow.MlflowClient(tracking_uri=uri)
        run = client.get_run(run_id)
        assert run.data.metrics["test_mae"] < run.data.metrics["test_median_mae"]
        assert len(run.data.tags["data_sha256"]) == 64
        assert client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
        monkeypatch.setattr(predict, "MLFLOW_TRACKING_URI", uri)
        monkeypatch.setattr(predict, "MLFLOW_MODEL_NAME", REGISTERED_MODEL_NAME)
        prediction = predict.mlflow_champion()([[50.0, 12, 0, 1, 0, False, False]])
        np.testing.assert_allclose(prediction, [9_500_000])
    finally:
        mlflow.set_tracking_uri(previous_uri)
