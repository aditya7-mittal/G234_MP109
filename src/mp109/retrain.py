
import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.mp109.cleaning import clean_data


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
LATER_PATH = ROOT / "data" / "raw" / "later.csv"
PARAMS_PATH = ROOT / "params.yaml"
MODEL_PATH = ROOT / "models" / "model.joblib"

NUMERIC_FEATURES = [
    "age_years", "km_driven", "engine_cc",
    "owners", "service_records", "accidents"
]

CATEGORICAL_FEATURES = ["brand_tier", "city_zone"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "resale_thousand_rs"

REGISTERED_MODEL = "MP109_Used_Two_Wheeler"


def build_model(config):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=config["training"]["random_state"]
        ))
    ])


def calculate_mae_by_group(model, data):
    """Measure how v1 performs for each city zone in the later dataset."""
    group_mae = {}

    for zone, group in data.groupby("city_zone", sort=True):
        predictions = model.predict(group[FEATURES])
        group_mae[str(zone)] = float(
            mean_absolute_error(group[TARGET], predictions)
        )

    if not group_mae:
        raise ValueError("Cannot calculate group MAE: later dataset is empty")

    worst_served_group = max(group_mae, key=group_mae.get)
    return group_mae, worst_served_group


def main():
    with open(PARAMS_PATH, encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    with open(TRAIN_PATH, "rb") as file:
        data_sha256 = hashlib.sha256(file.read()).hexdigest()

    train = clean_data(
        pd.read_csv(TRAIN_PATH), config["cleaning"]
    )

    later = clean_data(
        pd.read_csv(LATER_PATH), config["cleaning"]
    )

    later["date"] = pd.to_datetime(later["date"])
    later = later.sort_values(
        "date", kind="stable"
    ).reset_index(drop=True)

    split_index = int(len(later) * 0.70)

    later_train = later.iloc[:split_index].copy()
    check = later.iloc[split_index:].copy()

    combined = pd.concat(
        [train, later_train], ignore_index=True
    )

    # Load the existing V1 model.
    v1_model = joblib.load(MODEL_PATH)

    # Report v1 performance on all later data by city zone for monitoring.
    mae_by_group, worst_served_group = calculate_mae_by_group(
        v1_model, later
    )

    print("\nV1 MAE by city zone on later data:")
    for zone, mae in mae_by_group.items():
        print(f"{zone:10s}: {mae:.6f}")
    print("Worst-served group:", worst_served_group)

    # Evaluate V1 on the fixed final 30%.
    v1_predictions = v1_model.predict(check[FEATURES])

    mae_v1 = mean_absolute_error(
        check[TARGET], v1_predictions
    )

    # Train V2 without using the final 30%.
    v2_model = build_model(config)

    v2_model.fit(
        combined[FEATURES],
        combined[TARGET]
    )

    # Evaluate V2 on exactly the same final 30%.
    v2_predictions = v2_model.predict(check[FEATURES])

    mae_v2 = mean_absolute_error(
        check[TARGET], v2_predictions
    )

    improvement = (mae_v1 - mae_v2) / mae_v1
    promote = mae_v2 <= 0.95 * mae_v1

    print("Original cleaned training rows:", len(train))
    print("Later training rows:", len(later_train))
    print("Combined V2 training rows:", len(combined))
    print("Final evaluation rows:", len(check))
    print("Evaluation dates:", check["date"].min(), "to", check["date"].max())

    print(f"\nV1 MAE: {mae_v1:.6f}")
    print(f"V2 MAE: {mae_v2:.6f}")
    print(f"Improvement: {improvement * 100:.2f}%")

    print(
        "\nDecision:",
        "PROMOTE V2" if promote else "KEEP V1"
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("MP109_Used_Two_Wheeler_v2")

    with mlflow.start_run(run_name="v2_retraining") as run:
        mlflow.log_param("n_estimators", 300)
        mlflow.log_param("max_depth", "None")
        mlflow.log_param(
            "random_state", config["training"]["random_state"]
        )
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("later_training_rows", len(later_train))
        mlflow.log_param("combined_training_rows", len(combined))
        mlflow.log_param("evaluation_rows", len(check))

        mlflow.log_metric("mae_v1_on_check", mae_v1)
        mlflow.log_metric("mae_v2_on_check", mae_v2)
        mlflow.log_metric("improvement_fraction", improvement)
        for zone, group_mae in mae_by_group.items():
            mlflow.log_metric(
                f"mae_v1_later_{zone.lower()}", group_mae
            )
        mlflow.set_tag("worst_served_group", worst_served_group)

        if promote:
            model_info = mlflow.sklearn.log_model(
                sk_model=v2_model,
                artifact_path="model",
                registered_model_name=REGISTERED_MODEL,
                serialization_format="cloudpickle"
            )

            version = model_info.registered_model_version

        run_id = run.info.run_id

    if promote:
        client = MlflowClient()

        client.set_registered_model_alias(
            REGISTERED_MODEL, "champion", version
        )

        joblib.dump(v2_model, MODEL_PATH)

        print("\nRegistered V2 version:", version)
        print("Champion alias updated to V2.")
        print("Exported V2 model:", MODEL_PATH)
    else:
        print("\nV1 remains the champion.")
        print("The existing model.joblib was preserved.")

    print("\nV2 MLflow run ID:", run_id)

    return {
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "mae_v1": mae_v1,
        "mae_v2": mae_v2,
        "decision": "promote" if promote else "keep",
        "run_id": run_id
    }


if __name__ == "__main__":
    main()
