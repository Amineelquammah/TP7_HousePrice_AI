import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "HousePrice-AI"
MODEL_NAME = "HousePriceRegressor"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)

experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
if experiment is None:
    raise RuntimeError("Expérience introuvable. Exécutez d'abord src/train.py.")

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.rmse_mad ASC"],
    max_results=1
)
if not runs:
    raise RuntimeError("Aucun Run trouvé.")

best_run = runs[0]
model_uri = f"runs:/{best_run.info.run_id}/houseprice_model"
registered = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=registered.version
)

print(f"Modèle enregistré : {MODEL_NAME}, version {registered.version}")
print(f"Alias champion -> version {registered.version}")
