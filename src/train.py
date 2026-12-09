from pathlib import Path
import json
import yaml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "house_prices.csv"
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "metrics"
MODEL_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(exist_ok=True)

with open(ROOT / "params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

df = pd.read_csv(DATA)
target = "price_mad"
X = df.drop(columns=[target])
y = df[target]

numeric_features = ["area_m2", "bedrooms", "bathrooms", "age_years", "distance_center_km"]
categorical_features = ["neighborhood"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

if params["model_type"] == "linear":
    estimator = LinearRegression()
    model_params = {"model_type": "linear"}
elif params["model_type"] == "random_forest":
    estimator = RandomForestRegressor(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        random_state=int(params["random_state"]),
        n_jobs=-1
    )
    model_params = {
        "model_type": "random_forest",
        "n_estimators": int(params["n_estimators"]),
        "max_depth": int(params["max_depth"]),
        "random_state": int(params["random_state"])
    }
else:
    raise ValueError("model_type doit être 'linear' ou 'random_forest'")

model = Pipeline([("preprocessor", preprocessor), ("regressor", estimator)])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=float(params["test_size"]),
    random_state=int(params["random_state"])
)

# Le serveur MLflow doit être lancé dans un autre terminal.
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("HousePrice-AI")

with mlflow.start_run() as run:
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, predictions))
    rmse = float(mean_squared_error(y_test, predictions) ** 0.5)
    r2 = float(r2_score(y_test, predictions))

    mlflow.log_params(model_params)
    mlflow.log_param("test_size", float(params["test_size"]))
    mlflow.log_param("dataset_rows", len(df))
    mlflow.log_metric("mae_mad", mae)
    mlflow.log_metric("rmse_mad", rmse)
    mlflow.log_metric("r2", r2)
    mlflow.set_tag("project", "HousePrice-AI")
    mlflow.set_tag("dataset", "data/raw/house_prices.csv")
    mlflow.sklearn.log_model(
        model,
        name="houseprice_model",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
        ]
    )
    joblib.dump(model, MODEL_DIR / "model.joblib")
    metrics = {
        "mae_mad": round(mae, 2),
        "rmse_mad": round(rmse, 2),
        "r2": round(r2, 4),
        "run_id": run.info.run_id,
        "model_type": params["model_type"]
    }
    with open(METRICS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("Entraînement terminé.")
    print(json.dumps(metrics, indent=4))
