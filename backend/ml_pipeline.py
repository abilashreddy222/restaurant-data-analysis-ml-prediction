from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from config import Config
from backend.data_loader import get_dataset

SCENARIO_FEATURES = {
    "rated_with_votes": {
        "label": "Established Restaurant Rating Estimator (Rated, With Votes)",
        "description": "Trained on rated restaurants (Aggregate rating > 0) using engagement (Votes), pricing, location, cuisine, and service flags.",
        "numeric": [
            "Votes",
            "Price range",
            "Average Cost for two",
            "Table Booking Flag",
            "Online Delivery Flag",
            "Delivering Now Flag",
            "Country Code",
            "Latitude",
            "Longitude",
            "Cuisine Count",
            "Name Length",
            "Address Length",
        ],
        "categorical": ["City", "Primary Cuisine"],
        "filter_rated": True,
    },
    "pre_launch": {
        "label": "Pre-Launch Rating Estimator (No Votes)",
        "description": "Trained on rated restaurants excluding Votes, estimating expected rating from pre-launch attributes only.",
        "numeric": [
            "Price range",
            "Average Cost for two",
            "Table Booking Flag",
            "Online Delivery Flag",
            "Delivering Now Flag",
            "Country Code",
            "Latitude",
            "Longitude",
            "Cuisine Count",
            "Name Length",
            "Address Length",
        ],
        "categorical": ["City", "Primary Cuisine"],
        "filter_rated": True,
    },
    "full_dataset_audit": {
        "label": "Full Dataset Audit (Includes 0.0 Not Rated)",
        "description": "Includes all 9,551 records (with 2,148 unrated 0.0 records) to audit the original notebook's ~0.97 R2 behavior without Restaurant ID.",
        "numeric": [
            "Votes",
            "Price range",
            "Average Cost for two",
            "Table Booking Flag",
            "Online Delivery Flag",
            "Delivering Now Flag",
            "Country Code",
            "Latitude",
            "Longitude",
            "Cuisine Count",
            "Name Length",
            "Address Length",
        ],
        "categorical": ["City", "Primary Cuisine"],
        "filter_rated": False,
    },
}

MODEL_NAMES = {
    "linear_regression": "Linear Regression",
    "decision_tree": "Decision Tree Regressor",
    "random_forest": "Random Forest Regressor",
    "gradient_boosting": "Gradient Boosting Regressor",
}


def _build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def _make_estimators(seed: int = Config.RANDOM_SEED) -> dict[str, Any]:
    return {
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=seed),
        "random_forest": RandomForestRegressor(
            n_estimators=120, max_depth=16, min_samples_leaf=3, random_state=seed, n_jobs=1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.08, max_depth=4, random_state=seed
        ),
    }


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mse": round(mse, 4),
        "rmse": round(float(np.sqrt(mse)), 4),
    }


def train_and_save_all(
    data_path: str | None = None,
    models_dir: Path | str | None = None,
    seed: int = Config.RANDOM_SEED,
) -> dict:
    """Train all scenarios and models with zero leakage, evaluate, and persist artifacts."""
    df = get_dataset(data_path)
    out_dir = Path(models_dir) if models_dir else Config.MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "random_seed": seed,
        "dataset_rows": int(len(df)),
        "scenarios": {},
        "defaults": {
            "median_votes": int(df[df["Aggregate rating"] > 0]["Votes"].median()),
            "median_cost": float(df["Average Cost for two"].median()),
            "city_coords": (
                df.groupby("City")[["Latitude", "Longitude", "Country Code"]]
                .median()
                .round(5)
                .to_dict(orient="index")
            ),
        },
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=seed)

    for scenario_key, cfg in SCENARIO_FEATURES.items():
        subset = df[df["Aggregate rating"] > 0].copy() if cfg["filter_rated"] else df.copy()
        num_cols = cfg["numeric"]
        cat_cols = cfg["categorical"]
        feature_cols = num_cols + cat_cols

        X = subset[feature_cols]
        y = subset["Aggregate rating"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed
        )

        scenario_meta: dict[str, Any] = {
            "label": cfg["label"],
            "description": cfg["description"],
            "row_count": int(len(subset)),
            "train_count": int(len(X_train)),
            "test_count": int(len(X_test)),
            "features": feature_cols,
            "models": {},
            "best_model": "",
            "permutation_importance": [],
        }

        best_key = None
        best_pipe = None
        best_r2 = -999.0

        for model_key, estimator in _make_estimators(seed).items():
            preprocessor = _build_preprocessor(num_cols, cat_cols)
            pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

            pipe.fit(X_train, y_train)
            y_train_pred = pipe.predict(X_train)
            y_test_pred = pipe.predict(X_test)

            # 5-fold CV on training set only
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=1)

            artifact_name = f"{scenario_key}__{model_key}.joblib"
            # Only persist .joblib artifacts for scenarios selectable in /predict
            if scenario_key in ("rated_with_votes", "pre_launch"):
                joblib.dump(pipe, out_dir / artifact_name, compress=3)

            test_metrics = _eval_metrics(y_test, y_test_pred)
            train_metrics = _eval_metrics(y_train, y_train_pred)

            # Sample residuals & actual vs predicted for charting
            sample_idx = np.random.RandomState(seed).choice(
                len(y_test), size=min(250, len(y_test)), replace=False
            )
            residuals = y_test[sample_idx] - y_test_pred[sample_idx]

            scenario_meta["models"][model_key] = {
                "display_name": MODEL_NAMES[model_key],
                "artifact": artifact_name,
                "train": train_metrics,
                "test": test_metrics,
                "cv_r2_mean": round(float(cv_scores.mean()), 4),
                "cv_r2_std": round(float(cv_scores.std()), 4),
                "sample_actual": [round(float(v), 2) for v in y_test[sample_idx]],
                "sample_predicted": [round(float(v), 2) for v in y_test_pred[sample_idx]],
                "sample_residuals": [round(float(v), 3) for v in residuals],
            }

            if test_metrics["r2"] > best_r2:
                best_r2 = test_metrics["r2"]
                best_key = model_key
                best_pipe = pipe

        scenario_meta["best_model"] = best_key

        # Compute permutation importance on the best model for this scenario
        perm = permutation_importance(
            best_pipe, X_test, y_test, n_repeats=5, random_state=seed, n_jobs=1
        )
        perm_items = [
            {
                "feature": feature_cols[i],
                "importance": round(float(perm.importances_mean[i]), 4),
                "std": round(float(perm.importances_std[i]), 4),
            }
            for i in range(len(feature_cols))
        ]
        perm_items.sort(key=lambda d: d["importance"], reverse=True)
        scenario_meta["permutation_importance"] = perm_items

        metadata["scenarios"][scenario_key] = scenario_meta

    meta_path = out_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    load_metadata.cache_clear()
    load_model.cache_clear()
    return metadata


@lru_cache(maxsize=2)
def load_metadata(models_dir: str | None = None) -> dict:
    """Load saved model metadata JSON."""
    out_dir = Path(models_dir) if models_dir else Config.MODELS_DIR
    meta_path = out_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {meta_path}. Run `python models/train_models.py` first."
        )
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


def _fit_single_pipeline(
    scenario: str,
    model_key: str,
    data_path: str | None = None,
    models_dir: str | None = None,
    seed: int = Config.RANDOM_SEED,
) -> Pipeline:
    """Fit and persist a single (scenario, model_key) pipeline for version-safe recovery."""
    df = get_dataset(data_path)
    cfg = SCENARIO_FEATURES[scenario]
    subset = df[df["Aggregate rating"] > 0].copy() if cfg["filter_rated"] else df.copy()
    num_cols = cfg["numeric"]
    cat_cols = cfg["categorical"]
    X = subset[num_cols + cat_cols]
    y = subset["Aggregate rating"].values
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=seed)

    estimator = _make_estimators(seed)[model_key]
    pipe = Pipeline(steps=[("preprocessor", _build_preprocessor(num_cols, cat_cols)), ("model", estimator)])
    pipe.fit(X_train, y_train)

    out_dir = Path(models_dir) if models_dir else Config.MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_dir / f"{scenario}__{model_key}.joblib", compress=3)
    return pipe


@lru_cache(maxsize=16)
def load_model(scenario: str, model_key: str, models_dir: str | None = None) -> Pipeline:
    """Safely load a pre-trained Pipeline, rebuilding it if pickled under another sklearn version."""
    if scenario not in SCENARIO_FEATURES:
        raise ValueError(f"Unknown scenario: {scenario}")
    if model_key not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_key}")
    out_dir = Path(models_dir) if models_dir else Config.MODELS_DIR
    artifact_path = out_dir / f"{scenario}__{model_key}.joblib"
    if not artifact_path.exists():
        return _fit_single_pipeline(scenario, model_key, models_dir=str(out_dir))
    try:
        return joblib.load(artifact_path)
    except (TypeError, ValueError, AttributeError):
        return _fit_single_pipeline(scenario, model_key, models_dir=str(out_dir))


def build_feature_row(payload: dict, metadata: dict) -> pd.DataFrame:
    """Construct a single-row DataFrame matching training schema from validated user input."""
    city = str(payload["city"]).strip()
    city_info = metadata.get("defaults", {}).get("city_coords", {}).get(city, {})
    lat = float(city_info.get("Latitude", 28.57))
    lon = float(city_info.get("Longitude", 77.20))
    country_code = int(city_info.get("Country Code", 1))

    row = {
        "Votes": int(payload.get("votes", metadata["defaults"]["median_votes"])),
        "Price range": int(payload["price_range"]),
        "Average Cost for two": float(payload["average_cost"]),
        "Table Booking Flag": int(payload["has_table_booking"]),
        "Online Delivery Flag": int(payload["has_online_delivery"]),
        "Delivering Now Flag": int(payload.get("is_delivering_now", 0)),
        "Country Code": country_code,
        "Latitude": lat,
        "Longitude": lon,
        "Cuisine Count": int(payload.get("cuisine_count", 1)),
        "Name Length": int(payload.get("name_length", 15)),
        "Address Length": int(payload.get("address_length", 45)),
        "City": city,
        "Primary Cuisine": str(payload["primary_cuisine"]).strip(),
    }
    return pd.DataFrame([row])


def predict_rating(
    payload: dict,
    scenario: str = "rated_with_votes",
    model_key: str = "random_forest",
    models_dir: str | None = None,
) -> dict:
    """Run inference using the pre-trained Pipeline and clamp to valid [0.0, 5.0] rating bounds."""
    metadata = load_metadata(models_dir)
    pipe = load_model(scenario, model_key, models_dir)
    feature_cols = SCENARIO_FEATURES[scenario]["numeric"] + SCENARIO_FEATURES[scenario]["categorical"]
    row_df = build_feature_row(payload, metadata)[feature_cols]

    raw_pred = float(pipe.predict(row_df)[0])
    # Valid Zomato rating range for rated restaurants is 1.0 - 4.9/5.0
    clamped_pred = round(max(0.0, min(5.0, raw_pred)), 2)

    return {
        "predicted_rating": clamped_pred,
        "raw_prediction": round(raw_pred, 4),
        "scenario": scenario,
        "scenario_label": SCENARIO_FEATURES[scenario]["label"],
        "model_key": model_key,
        "model_name": MODEL_NAMES[model_key],
        "row_df": row_df,
    }
