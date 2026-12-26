from backend.explainability import explain_single_prediction
from backend.ml_pipeline import SCENARIO_FEATURES, load_metadata, predict_rating


def test_no_target_or_id_leakage():
    forbidden = {"Restaurant ID", "Aggregate rating", "Rating color", "Rating text", "Is Rated"}
    for cfg in SCENARIO_FEATURES.values():
        feats = set(cfg["numeric"] + cfg["categorical"])
        assert feats.isdisjoint(forbidden)


def test_metadata_and_prediction_range():
    meta = load_metadata()
    assert "rated_with_votes" in meta["scenarios"]
    assert "pre_launch" in meta["scenarios"]
    assert "full_dataset_audit" in meta["scenarios"]

    res = predict_rating(
        {
            "city": "New Delhi",
            "primary_cuisine": "North Indian",
            "price_range": 2,
            "average_cost": 600,
            "votes": 120,
            "has_table_booking": 0,
            "has_online_delivery": 1,
            "cuisine_count": 2,
        },
        scenario="rated_with_votes",
        model_key="random_forest",
    )
    assert 0.0 <= res["predicted_rating"] <= 5.0

    exp = explain_single_prediction(
        res["row_df"],
        scenario="rated_with_votes",
        model_key="random_forest",
        base_prediction=res["predicted_rating"],
    )
    assert len(exp) > 0
