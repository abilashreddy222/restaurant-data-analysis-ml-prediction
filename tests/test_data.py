from backend.data_loader import get_dataset, get_dataset_quality_summary


def test_dataset_loads_and_cleans():
    df = get_dataset()
    assert len(df) == 9551
    assert df["Cuisines"].isnull().sum() == 0
    assert df.duplicated().sum() == 0
    assert "Primary Cuisine" in df.columns
    assert "Country" in df.columns


def test_dataset_quality_summary():
    summary = get_dataset_quality_summary()
    assert summary["rows"] == 9551
    assert summary["columns"] == 21
    assert summary["unrated_count"] == 2148
    assert summary["rated_count"] == 7403
