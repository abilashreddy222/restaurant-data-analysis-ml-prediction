import pytest


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/explorer",
        "/geographic",
        "/cuisines",
        "/ratings",
        "/pricing",
        "/predict",
        "/performance",
        "/healthz",
        "/about",
        "/privacy",
        "/cookies",
        "/terms",
    ],
)
def test_all_pages_render(client, path):
    resp = client.get(path)
    assert resp.status_code == 200
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert "Content-Security-Policy" in resp.headers


def test_prediction_post_valid_and_invalid(client):
    resp_ok = client.post(
        "/predict",
        data={
            "scenario": "rated_with_votes",
            "model_key": "random_forest",
            "city": "New Delhi",
            "primary_cuisine": "North Indian",
            "price_range": "2",
            "average_cost": "700",
            "votes": "150",
            "has_table_booking": "0",
            "has_online_delivery": "1",
            "cuisine_count": "2",
        },
        follow_redirects=True,
    )
    assert resp_ok.status_code == 200
    assert b"/ 5.0" in resp_ok.data

    resp_bad = client.post(
        "/predict",
        data={
            "scenario": "rated_with_votes",
            "model_key": "random_forest",
            "city": "New Delhi",
            "primary_cuisine": "North Indian",
            "price_range": "9",
            "average_cost": "700",
            "votes": "150",
            "has_table_booking": "0",
            "has_online_delivery": "1",
            "cuisine_count": "2",
        },
        follow_redirects=True,
    )
    assert resp_bad.status_code == 200
    assert b"Price range must be between 1 and 4." in resp_bad.data


def test_export_endpoints(client):
    for url in [
        "/export/restaurants.csv?city=New+Delhi",
        "/export/restaurants.xlsx?city=New+Delhi",
    ]:
        resp = client.get(url)
        assert resp.status_code == 200
        assert len(resp.data) > 50
