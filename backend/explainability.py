from __future__ import annotations

import pandas as pd

from backend.ml_pipeline import SCENARIO_FEATURES, load_metadata, load_model


def explain_single_prediction(
    row_df: pd.DataFrame,
    scenario: str,
    model_key: str,
    base_prediction: float,
    models_dir: str | None = None,
) -> list[dict]:
    """
    Compute local feature sensitivity by comparing the user's input against
    typical baseline values (median/mode) and measuring the prediction delta.
    """
    metadata = load_metadata(models_dir)
    pipe = load_model(scenario, model_key, models_dir)
    feature_cols = SCENARIO_FEATURES[scenario]["numeric"] + SCENARIO_FEATURES[scenario]["categorical"]
    X_row = row_df[feature_cols].copy()

    baselines = {
        "Votes": metadata["defaults"]["median_votes"],
        "Price range": 2,
        "Average Cost for two": metadata["defaults"]["median_cost"],
        "Table Booking Flag": 0,
        "Online Delivery Flag": 0,
        "City": "New Delhi",
        "Primary Cuisine": "North Indian",
        "Cuisine Count": 2,
    }

    readable_names = {
        "Votes": "Customer Votes",
        "Price range": "Price Tier (1-4)",
        "Average Cost for two": "Average Cost for Two",
        "Table Booking Flag": "Table Booking",
        "Online Delivery Flag": "Online Delivery",
        "City": "City Location",
        "Primary Cuisine": "Primary Cuisine",
        "Cuisine Count": "Number of Cuisines",
    }

    contributions = []
    for col, baseline_val in baselines.items():
        if col not in X_row.columns:
            continue
        perturbed = X_row.copy()
        perturbed[col] = baseline_val
        alt_pred = float(pipe.predict(perturbed)[0])
        delta = round(float(base_prediction - alt_pred), 3)
        contributions.append(
            {
                "feature": readable_names.get(col, col),
                "input_value": str(X_row[col].iloc[0]),
                "baseline_value": str(baseline_val),
                "impact": delta,
                "direction": "positive" if delta > 0.01 else ("negative" if delta < -0.01 else "neutral"),
            }
        )

    contributions.sort(key=lambda d: abs(d["impact"]), reverse=True)
    return contributions[:6]
