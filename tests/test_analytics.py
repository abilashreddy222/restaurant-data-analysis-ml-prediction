from backend.analytics import (
    filter_restaurants,
    get_cuisine_analysis,
    get_geographic_analysis,
    get_overview_kpis,
    get_price_analysis,
    get_rating_analysis,
)
from backend.data_loader import get_dataset
from backend.exports import dataframe_to_csv_bytes, dataframe_to_excel_bytes


def test_overview_kpis_dynamic():
    df = get_dataset()
    kpis = get_overview_kpis(df)
    assert kpis["total_restaurants"] == 9551
    assert kpis["rated_restaurants"] == 7403
    assert kpis["unrated_restaurants"] == 2148
    assert 3.0 < kpis["avg_rating_rated"] < 4.0
    assert kpis["unique_cuisines"] > 100


def test_explorer_filters():
    df = get_dataset()
    res = filter_restaurants(df, city="New Delhi", price_range=2, online_delivery="Yes")
    assert len(res) > 0
    assert (res["City"] == "New Delhi").all()
    assert (res["Price range"] == 2).all()
    assert (res["Has Online delivery"] == "Yes").all()


def test_cuisine_and_geo_aggregations():
    df = get_dataset()
    c_data = get_cuisine_analysis(df)
    assert c_data["unique_restaurants"] == 9551
    assert len(c_data["most_popular"]) == 15

    g_data = get_geographic_analysis(df)
    assert g_data["valid_coord_count"] > 8000
    assert len(g_data["top_cities"]) == 20


def test_rating_and_price_analysis():
    df = get_dataset()
    r_data = get_rating_analysis(df)
    assert r_data["unrated_max_votes"] == 3
    assert r_data["rated_min_votes"] == 4

    p_data = get_price_analysis(df)
    assert len(p_data["price_summary"]) == 4


def test_exports():
    df = get_dataset().head(10)
    csv_bytes = dataframe_to_csv_bytes(df)
    xlsx_bytes = dataframe_to_excel_bytes(df)
    assert b"Restaurant ID" in csv_bytes
    assert len(xlsx_bytes) > 100
