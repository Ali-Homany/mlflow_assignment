"""Download the latest registered model version from DagsHub (MLflow) into ./model."""
import os
import sys

import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = os.environ.get("MODEL_NAME", "digits-rf")
OUT_DIR = os.environ.get("MODEL_DIR", "model")

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
client = MlflowClient()

versions = client.search_model_versions(f"name='{MODEL_NAME}'")
if not versions:
    sys.exit(f"No registered versions found for model '{MODEL_NAME}'")

latest = max(versions, key=lambda v: int(v.version))
print(f"Fetching {MODEL_NAME} version {latest.version}")
mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{MODEL_NAME}/{latest.version}", dst_path=OUT_DIR)
print("Saved to", OUT_DIR)
