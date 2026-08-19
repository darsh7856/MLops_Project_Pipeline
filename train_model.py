"""
train_model.py
----------------
Stands in locally for Pipeline 1 (Zeba: ingestion/feature store) + Pipeline 2
(Aditya: model comparison + MLflow registry) so that Darshita's deployment
pipeline (this repo) is fully runnable end-to-end without the rest of the
team's infrastructure.

What it does:
  1. Generates a synthetic but realistic taxi-demand dataset shaped like the
     NYC TLC Trip Record Data workflow described in the project brief
     (pickups aggregated per zone / 30-min interval, with seasonal, weekly,
     rush-hour, holiday and weather effects).
  2. Builds the same time + weather features described in the brief.
  3. Trains two models and compares them exactly like Aditya's pipeline would:
       - Model A (baseline): XGBoost Regressor
       - Model B (advanced): a small MLP ("neural" stand-in for the LSTM/TCN
         described in the brief) via scikit-learn's MLPRegressor
     and logs MAE / RMSE for both, picking the champion by lowest RMSE.
  4. Saves the champion model to models/model.joblib plus a model_card.json
     (mirrors what an MLflow Model Registry entry would look like) so
     app/model_loader.py has a real artifact to load.

Run:
    python train_model.py
"""
from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from app.features import FEATURE_COLUMNS, build_feature_row

RANDOM_SEED = 42
N_ZONES = 60
N_DAYS = 120
INTERVAL_MINUTES = 30
DATA_PATH = "data/synthetic_taxi_demand.csv"
MODEL_PATH = "models/model.joblib"
MODEL_CARD_PATH = "models/model_card.json"

rng = np.random.default_rng(RANDOM_SEED)


def generate_synthetic_dataset() -> pd.DataFrame:
    """Generate a synthetic (zone, 30-min interval) -> demand dataset.

    Mirrors the workflow doc's example table:
        Time  | Zone   | Number of Requests
        10:00 | Zone A | 34
    """
    start = dt.datetime(2026, 1, 1)
    n_intervals = int(N_DAYS * 24 * 60 / INTERVAL_MINUTES)
    timestamps = [start + dt.timedelta(minutes=INTERVAL_MINUTES * i) for i in range(n_intervals)]

    rows = []
    for location_id in range(N_ZONES):
        base_demand = 15 + (location_id % 10) * 4  # some zones are busier than others
        for ts in timestamps:
            hour = ts.hour
            dow = ts.weekday()
            is_weekend = dow >= 5
            is_rush = (7 <= hour <= 10) or (17 <= hour <= 20)

            seasonal = 5 * np.sin(2 * np.pi * ts.timetuple().tm_yday / 365)
            weekly = -4 if is_weekend else 2
            rush = 18 if is_rush else 0
            night_dip = -8 if 0 <= hour <= 4 else 0
            temperature_c = 25 + 8 * np.sin(2 * np.pi * ts.timetuple().tm_yday / 365) + rng.normal(0, 2)
            precipitation_mm = max(0.0, rng.normal(-2, 4))
            weather_effect = -0.6 * precipitation_mm

            noise = rng.normal(0, 4)
            demand = max(
                0,
                base_demand + seasonal + weekly + rush + night_dip + weather_effect + noise,
            )
            rows.append(
                {
                    "timestamp": ts,
                    "location_id": location_id,
                    "temperature_c": temperature_c,
                    "precipitation_mm": precipitation_mm,
                    "demand": round(demand),
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(["location_id", "timestamp"]).reset_index(drop=True)

    # Rolling windows per zone, mirroring Zeba's Spark Streaming aggregation.
    df["rolling_avg_1h"] = (
        df.groupby("location_id")["demand"].transform(lambda s: s.rolling(2, min_periods=1).mean())
    )
    df["rolling_avg_24h"] = (
        df.groupby("location_id")["demand"].transform(lambda s: s.rolling(48, min_periods=1).mean())
    )
    return df


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    feats = []
    for _, r in df.iterrows():
        row = build_feature_row(
            location_id=int(r["location_id"]),
            timestamp=r["timestamp"],
            temperature_c=r["temperature_c"],
            precipitation_mm=r["precipitation_mm"],
            rolling_avg_1h=r["rolling_avg_1h"],
            rolling_avg_24h=r["rolling_avg_24h"],
        )
        feats.append(row.iloc[0])
    return pd.DataFrame(feats, columns=FEATURE_COLUMNS)


def main() -> None:
    print("[1/5] Generating synthetic taxi demand dataset (stand-in for Zeba's ingestion pipeline)...")
    df = generate_synthetic_dataset()
    import os

    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"    Saved {len(df):,} rows to {DATA_PATH}")

    print("[2/5] Building time + weather features...")
    X = build_feature_frame(df)
    y = df["demand"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    print("[3/5] Training Model A (baseline): XGBoost Regressor...")
    t0 = time.time()
    model_a = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model_a.fit(X_train, y_train)
    pred_a = model_a.predict(X_test)
    mae_a = mean_absolute_error(y_test, pred_a)
    rmse_a = mean_squared_error(y_test, pred_a) ** 0.5
    train_time_a = time.time() - t0
    print(f"    Model A -> MAE={mae_a:.3f}  RMSE={rmse_a:.3f}  ({train_time_a:.1f}s)")

    print("[4/5] Training Model B (advanced, LSTM/TCN stand-in): MLPRegressor...")
    t0 = time.time()
    model_b = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=300,
        random_state=RANDOM_SEED,
        early_stopping=True,
    )
    model_b.fit(X_train, y_train)
    pred_b = model_b.predict(X_test)
    mae_b = mean_absolute_error(y_test, pred_b)
    rmse_b = mean_squared_error(y_test, pred_b) ** 0.5
    train_time_b = time.time() - t0
    print(f"    Model B -> MAE={mae_b:.3f}  RMSE={rmse_b:.3f}  ({train_time_b:.1f}s)")

    print("[5/5] Selecting champion model by lowest RMSE and saving artifact...")
    if rmse_a <= rmse_b:
        champion_name, champion_model, champion_metrics = (
            "xgboost_taxi_demand",
            model_a,
            {"mae": mae_a, "rmse": rmse_a, "train_seconds": train_time_a},
        )
    else:
        champion_name, champion_model, champion_metrics = (
            "mlp_taxi_demand",
            model_b,
            {"mae": mae_b, "rmse": rmse_b, "train_seconds": train_time_b},
        )

    dump(champion_model, MODEL_PATH)

    model_card = {
        "model_name": champion_name,
        "model_version": "1.0.0",
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "target": "demand (ride requests per zone per 30-min interval)",
        "horizon_minutes": INTERVAL_MINUTES,
        "champion_metrics": champion_metrics,
        "candidates": {
            "xgboost_taxi_demand": {"mae": mae_a, "rmse": rmse_a, "train_seconds": train_time_a},
            "mlp_taxi_demand": {"mae": mae_b, "rmse": rmse_b, "train_seconds": train_time_b},
        },
        "training_rows": int(len(df)),
        "notes": (
            "Trained on a locally generated synthetic dataset shaped like NYC TLC "
            "Trip Record Data, standing in for Aditya's MLflow-tracked training "
            "pipeline. Swap app/model_loader.py to load from MLflow Model Registry "
            "when that pipeline is available; this model_card.json mirrors the "
            "metadata an MLflow registry entry would carry."
        ),
    }
    with open(MODEL_CARD_PATH, "w") as f:
        json.dump(model_card, f, indent=2)

    print(f"    Champion: {champion_name}  (MAE={champion_metrics['mae']:.3f}, "
          f"RMSE={champion_metrics['rmse']:.3f})")
    print(f"    Saved model  -> {MODEL_PATH}")
    print(f"    Saved card   -> {MODEL_CARD_PATH}")


if __name__ == "__main__":
    main()
