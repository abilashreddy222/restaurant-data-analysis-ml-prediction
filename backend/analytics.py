from __future__ import annotations

import pandas as pd


_ANALYTICS_CACHE: dict[tuple[str, int], dict] = {}


def _cached(key: str, df: pd.DataFrame, builder):
    cache_key = (key, id(df))
    if cache_key not in _ANALYTICS_CACHE:
        _ANALYTICS_CACHE[cache_key] = builder(df)
    return _ANALYTICS_CACHE[cache_key]


def _explode_cuisines(df: pd.DataFrame) -> pd.DataFrame:
    """Explode comma-separated Cuisines into one row per (restaurant, cuisine)."""
    exploded = df.copy()
    exploded["Cuisine"] = exploded["Cuisines"].str.split(",")
    exploded = exploded.explode("Cuisine")
    exploded["Cuisine"] = exploded["Cuisine"].astype(str).str.strip()
    exploded = exploded[exploded["Cuisine"] != ""]
    return exploded


def get_overview_kpis(df: pd.DataFrame) -> dict:
    """Calculate dynamic overview KPIs directly from the dataset (cached per DataFrame)."""
    return _cached("overview_kpis", df, _compute_overview_kpis)


def _compute_overview_kpis(df: pd.DataFrame) -> dict:
    rated = df[df["Aggregate rating"] > 0]
    exploded = _explode_cuisines(df)
    unique_cuisines = int(exploded["Cuisine"].nunique())

    return {
        "total_restaurants": int(len(df)),
        "rated_restaurants": int(len(rated)),
        "unrated_restaurants": int((df["Aggregate rating"] == 0).sum()),
        "avg_rating_all": round(float(df["Aggregate rating"].mean()), 2),
        "avg_rating_rated": round(float(rated["Aggregate rating"].mean()), 2) if len(rated) else 0.0,
        "median_cost_for_two": round(float(df["Average Cost for two"].median()), 0),
        "avg_cost_for_two": round(float(df["Average Cost for two"].mean()), 1),
        "total_votes": int(df["Votes"].sum()),
        "unique_cuisines": unique_cuisines,
        "unique_cities": int(df["City"].nunique()),
        "unique_localities": int(df["Locality"].nunique()),
        "unique_countries": int(df["Country"].nunique()),
        "online_delivery_count": int(df["Online Delivery Flag"].sum()),
        "online_delivery_pct": round(float(df["Online Delivery Flag"].mean() * 100), 1),
        "table_booking_count": int(df["Table Booking Flag"].sum()),
        "table_booking_pct": round(float(df["Table Booking Flag"].mean() * 100), 1),
    }


def get_overview_charts(df: pd.DataFrame) -> dict:
    """Build JSON-serializable chart payloads for the Overview dashboard (cached per DataFrame)."""
    return _cached("overview_charts", df, _compute_overview_charts)


def _compute_overview_charts(df: pd.DataFrame) -> dict:
    rated = df[df["Aggregate rating"] > 0]

    # 1. Rating distribution
    rating_counts = df["Aggregate rating"].value_counts().sort_index()
    rating_dist = {
        "x": [str(round(float(k), 1)) for k in rating_counts.index],
        "y": [int(v) for v in rating_counts.values],
    }

    # 2. Price range distribution
    price_counts = df["Price range"].value_counts().sort_index()
    price_dist = {
        "labels": [f"Tier {int(k)}" for k in price_counts.index],
        "values": [int(v) for v in price_counts.values],
    }

    # 3 & 4. Cuisine popularity & average rating (min 25 restaurants for reliable avg)
    exploded = _explode_cuisines(df)
    cuisine_pop = exploded.groupby("Cuisine")["Restaurant ID"].nunique().sort_values(ascending=False).head(12)
    cuisine_pop_chart = {
        "cuisines": cuisine_pop.index.tolist(),
        "counts": [int(v) for v in cuisine_pop.values],
    }

    cuisine_rated = (
        exploded[exploded["Aggregate rating"] > 0]
        .groupby("Cuisine")
        .agg(count=("Restaurant ID", "nunique"), avg_rating=("Aggregate rating", "mean"))
    )
    top_rated_cuisines = cuisine_rated[cuisine_rated["count"] >= 25].sort_values("avg_rating", ascending=False).head(12)
    cuisine_rating_chart = {
        "cuisines": top_rated_cuisines.index.tolist(),
        "avg_ratings": [round(float(v), 2) for v in top_rated_cuisines["avg_rating"].values],
        "counts": [int(v) for v in top_rated_cuisines["count"].values],
    }

    # 5. Top cities by restaurant count
    city_counts = df["City"].value_counts().head(10)
    city_chart = {
        "cities": city_counts.index.tolist(),
        "counts": [int(v) for v in city_counts.values],
    }

    # 6 & 7. Online delivery & Table booking
    delivery_counts = df["Has Online delivery"].value_counts()
    booking_counts = df["Has Table booking"].value_counts()
    service_chart = {
        "delivery": {"labels": delivery_counts.index.tolist(), "values": [int(v) for v in delivery_counts.values]},
        "booking": {"labels": booking_counts.index.tolist(), "values": [int(v) for v in booking_counts.values]},
    }

    # 8. Votes distribution (binned)
    vote_bins = [-1, 0, 10, 50, 150, 500, 1000, 100000]
    vote_labels = ["0", "1-10", "11-50", "51-150", "151-500", "501-1000", "1000+"]
    binned_votes = pd.cut(df["Votes"], bins=vote_bins, labels=vote_labels).value_counts().reindex(vote_labels, fill_value=0)
    votes_dist = {
        "bins": vote_labels,
        "counts": [int(v) for v in binned_votes.values],
    }

    # 9. Cost vs Rating (India INR rated subset sampled for clean scatter without outliers)
    inr_rated = rated[(rated["Country Code"] == 1) & (rated["Average Cost for two"] > 0) & (rated["Average Cost for two"] <= 8000)]
    sample_inr = inr_rated.sample(n=min(800, len(inr_rated)), random_state=42)
    cost_vs_rating = {
        "cost": [float(v) for v in sample_inr["Average Cost for two"].values],
        "rating": [float(v) for v in sample_inr["Aggregate rating"].values],
        "names": sample_inr["Restaurant Name"].tolist(),
        "price_range": [int(v) for v in sample_inr["Price range"].values],
    }

    # 10. Rating category distribution
    order = ["Excellent", "Very Good", "Good", "Average", "Poor", "Not rated"]
    cat_counts = df["Rating text"].value_counts().reindex(order, fill_value=0)
    rating_categories = {
        "categories": order,
        "counts": [int(v) for v in cat_counts.values],
    }

    return {
        "rating_dist": rating_dist,
        "price_dist": price_dist,
        "cuisine_pop": cuisine_pop_chart,
        "cuisine_rating": cuisine_rating_chart,
        "city_chart": city_chart,
        "service_chart": service_chart,
        "votes_dist": votes_dist,
        "cost_vs_rating": cost_vs_rating,
        "rating_categories": rating_categories,
    }


def get_explorer_filter_options(df: pd.DataFrame) -> dict:
    """Return sorted filter options derived directly from the dataset (cached per DataFrame)."""
    return _cached("explorer_options", df, _compute_explorer_filter_options)


def _compute_explorer_filter_options(df: pd.DataFrame) -> dict:
    exploded = _explode_cuisines(df)
    cities = sorted(df["City"].unique().tolist())
    cuisines = sorted(exploded["Cuisine"].unique().tolist())
    price_ranges = sorted(int(x) for x in df["Price range"].unique().tolist())
    return {
        "cities": cities,
        "cuisines": cuisines,
        "price_ranges": price_ranges,
    }


def filter_restaurants(
    df: pd.DataFrame,
    *,
    search: str = "",
    city: str = "",
    cuisine: str = "",
    min_rating: float | None = None,
    max_rating: float | None = None,
    price_range: int | None = None,
    online_delivery: str = "",
    table_booking: str = "",
    sort_by: str = "rating_desc",
) -> pd.DataFrame:
    """Filter and sort restaurants using actual dataset values."""
    filtered = df.copy()

    if search:
        q = search.strip().lower()
        filtered = filtered[filtered["Restaurant Name"].str.lower().str.contains(q, regex=False)]

    if city:
        filtered = filtered[filtered["City"] == city]

    if cuisine:
        c_lower = cuisine.strip().lower()
        filtered = filtered[
            filtered["Cuisines"].apply(
                lambda val: any(part.strip().lower() == c_lower for part in str(val).split(","))
            )
        ]

    if min_rating is not None:
        filtered = filtered[filtered["Aggregate rating"] >= float(min_rating)]

    if max_rating is not None:
        filtered = filtered[filtered["Aggregate rating"] <= float(max_rating)]

    if price_range is not None:
        filtered = filtered[filtered["Price range"] == int(price_range)]

    if online_delivery in ("Yes", "No"):
        filtered = filtered[filtered["Has Online delivery"] == online_delivery]

    if table_booking in ("Yes", "No"):
        filtered = filtered[filtered["Has Table booking"] == table_booking]

    sort_map = {
        "rating_desc": ("Aggregate rating", False),
        "rating_asc": ("Aggregate rating", True),
        "votes_desc": ("Votes", False),
        "cost_desc": ("Average Cost for two", False),
        "cost_asc": ("Average Cost for two", True),
        "name_asc": ("Restaurant Name", True),
    }
    col, asc = sort_map.get(sort_by, ("Aggregate rating", False))
    filtered = filtered.sort_values(by=[col, "Votes"], ascending=[asc, False])
    return filtered


def get_geographic_analysis(df: pd.DataFrame) -> dict:
    """Compute location-level statistics and valid map coordinates (cached)."""
    return _cached("geographic", df, _compute_geographic_analysis)


def _compute_geographic_analysis(df: pd.DataFrame) -> dict:
    city_stats = (
        df.groupby(["City", "Country"])
        .agg(
            restaurant_count=("Restaurant ID", "count"),
            avg_rating_all=("Aggregate rating", "mean"),
            avg_votes=("Votes", "mean"),
            avg_price_range=("Price range", "mean"),
            top_cuisine=("Primary Cuisine", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
        )
        .reset_index()
        .sort_values("restaurant_count", ascending=False)
    )
    rated_city = (
        df[df["Aggregate rating"] > 0]
        .groupby("City")["Aggregate rating"]
        .mean()
        .rename("avg_rating_rated")
    )
    city_stats = city_stats.merge(rated_city, on="City", how="left")
    city_stats["avg_rating_all"] = city_stats["avg_rating_all"].round(2)
    city_stats["avg_rating_rated"] = city_stats["avg_rating_rated"].round(2).fillna(0.0)
    city_stats["avg_votes"] = city_stats["avg_votes"].round(1)
    city_stats["avg_price_range"] = city_stats["avg_price_range"].round(2)

    locality_stats = (
        df.groupby(["Locality", "City"])
        .agg(
            restaurant_count=("Restaurant ID", "count"),
            avg_rating=("Aggregate rating", "mean"),
            avg_cost=("Average Cost for two", "mean"),
            top_cuisine=("Primary Cuisine", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
        )
        .reset_index()
    )
    top_localities = (
        locality_stats[locality_stats["restaurant_count"] >= 15]
        .sort_values("avg_rating", ascending=False)
        .head(15)
    )
    top_localities["avg_rating"] = top_localities["avg_rating"].round(2)
    top_localities["avg_cost"] = top_localities["avg_cost"].round(0)

    country_stats = (
        df.groupby("Country")
        .agg(
            restaurant_count=("Restaurant ID", "count"),
            avg_rating=("Aggregate rating", "mean"),
        )
        .reset_index()
        .sort_values("restaurant_count", ascending=False)
    )
    country_stats["avg_rating"] = country_stats["avg_rating"].round(2)

    # Valid coordinates only (exclude 0,0)
    valid_geo = df[
        (df["Latitude"] != 0)
        & (df["Longitude"] != 0)
        & (df["Latitude"].between(-90, 90))
        & (df["Longitude"].between(-180, 180))
    ]
    sample_geo = valid_geo.sample(n=min(1500, len(valid_geo)), random_state=42)

    return {
        "top_cities": city_stats.head(20).to_dict(orient="records"),
        "top_localities": top_localities.to_dict(orient="records"),
        "country_stats": country_stats.to_dict(orient="records"),
        "map_points": {
            "lat": [round(float(x), 5) for x in sample_geo["Latitude"].values],
            "lon": [round(float(x), 5) for x in sample_geo["Longitude"].values],
            "name": sample_geo["Restaurant Name"].tolist(),
            "city": sample_geo["City"].tolist(),
            "rating": [float(x) for x in sample_geo["Aggregate rating"].values],
        },
        "valid_coord_count": int(len(valid_geo)),
    }


def get_cuisine_analysis(df: pd.DataFrame) -> dict:
    """Analyze multi-value cuisines without double-counting unique restaurants (cached)."""
    return _cached("cuisine", df, _compute_cuisine_analysis)


def _compute_cuisine_analysis(df: pd.DataFrame) -> dict:
    exploded = _explode_cuisines(df)
    summary = (
        exploded.groupby("Cuisine")
        .agg(
            restaurant_count=("Restaurant ID", "nunique"),
            avg_rating_all=("Aggregate rating", "mean"),
            total_votes=("Votes", "sum"),
            avg_price_range=("Price range", "mean"),
        )
        .reset_index()
    )
    rated_cuisines = (
        exploded[exploded["Aggregate rating"] > 0]
        .groupby("Cuisine")["Aggregate rating"]
        .mean()
        .rename("avg_rating_rated")
    )
    summary = summary.merge(rated_cuisines, on="Cuisine", how="left")
    summary["avg_rating_all"] = summary["avg_rating_all"].round(2)
    summary["avg_rating_rated"] = summary["avg_rating_rated"].round(2).fillna(0.0)
    summary["avg_price_range"] = summary["avg_price_range"].round(2)

    most_popular = summary.sort_values("restaurant_count", ascending=False).head(15)
    highest_rated = summary[summary["restaurant_count"] >= 20].sort_values("avg_rating_rated", ascending=False).head(15)

    # Top cuisines across top 5 cities
    top5_cities = df["City"].value_counts().head(5).index.tolist()
    top8_cuisines = most_popular["Cuisine"].head(8).tolist()
    city_cuisine_sub = exploded[exploded["City"].isin(top5_cities) & exploded["Cuisine"].isin(top8_cuisines)]
    pivot = (
        city_cuisine_sub.pivot_table(
            index="Cuisine", columns="City", values="Restaurant ID", aggfunc="nunique", fill_value=0
        )
        .reindex(index=top8_cuisines, columns=top5_cities, fill_value=0)
    )

    return {
        "unique_restaurants": int(len(df)),
        "unique_cuisines": int(summary["Cuisine"].nunique()),
        "total_cuisine_mentions": int(len(exploded)),
        "most_popular": most_popular.to_dict(orient="records"),
        "highest_rated": highest_rated.to_dict(orient="records"),
        "city_heatmap": {
            "cuisines": pivot.index.tolist(),
            "cities": pivot.columns.tolist(),
            "matrix": pivot.values.tolist(),
        },
    }


def get_rating_analysis(df: pd.DataFrame) -> dict:
    """Analyze rating patterns, the 0.0 Not rated threshold, and engagement signals (cached)."""
    return _cached("rating", df, _compute_rating_analysis)


def _compute_rating_analysis(df: pd.DataFrame) -> dict:
    rated = df[df["Aggregate rating"] > 0]
    unrated = df[df["Aggregate rating"] == 0]

    order = ["Excellent", "Very Good", "Good", "Average", "Poor", "Not rated"]
    cat_summary = (
        df.groupby("Rating text")
        .agg(
            count=("Restaurant ID", "count"),
            avg_rating=("Aggregate rating", "mean"),
            avg_votes=("Votes", "mean"),
        )
        .reindex(order)
        .reset_index()
    )
    cat_summary["avg_rating"] = cat_summary["avg_rating"].round(2)
    cat_summary["avg_votes"] = cat_summary["avg_votes"].round(1)

    booking_impact = (
        rated.groupby("Has Table booking")
        .agg(count=("Restaurant ID", "count"), avg_rating=("Aggregate rating", "mean"), median_rating=("Aggregate rating", "median"))
        .reset_index()
    )
    booking_impact["avg_rating"] = booking_impact["avg_rating"].round(2)

    delivery_impact = (
        rated.groupby("Has Online delivery")
        .agg(count=("Restaurant ID", "count"), avg_rating=("Aggregate rating", "mean"), median_rating=("Aggregate rating", "median"))
        .reset_index()
    )
    delivery_impact["avg_rating"] = delivery_impact["avg_rating"].round(2)

    corr_votes_all = round(float(df["Votes"].corr(df["Aggregate rating"])), 3)
    corr_votes_rated = round(float(rated["Votes"].corr(rated["Aggregate rating"])), 3)

    sample_rated = rated.sample(n=min(800, len(rated)), random_state=42)

    return {
        "rated_count": int(len(rated)),
        "unrated_count": int(len(unrated)),
        "unrated_max_votes": int(unrated["Votes"].max()) if len(unrated) else 0,
        "rated_min_votes": int(rated["Votes"].min()) if len(rated) else 0,
        "corr_votes_all": corr_votes_all,
        "corr_votes_rated": corr_votes_rated,
        "categories": cat_summary.to_dict(orient="records"),
        "booking_impact": booking_impact.to_dict(orient="records"),
        "delivery_impact": delivery_impact.to_dict(orient="records"),
        "votes_scatter": {
            "votes": [int(v) for v in sample_rated["Votes"].values],
            "rating": [float(r) for r in sample_rated["Aggregate rating"].values],
            "name": sample_rated["Restaurant Name"].tolist(),
        },
    }


def get_price_analysis(df: pd.DataFrame) -> dict:
    """Analyze price tiers, cost vs rating, and high-rated affordable restaurants (cached)."""
    return _cached("price", df, _compute_price_analysis)


def _compute_price_analysis(df: pd.DataFrame) -> dict:
    rated = df[df["Aggregate rating"] > 0]
    price_summary = (
        df.groupby("Price range")
        .agg(
            total_count=("Restaurant ID", "count"),
            avg_rating_all=("Aggregate rating", "mean"),
            avg_votes=("Votes", "mean"),
            delivery_pct=("Online Delivery Flag", lambda s: round(float(s.mean() * 100), 1)),
            booking_pct=("Table Booking Flag", lambda s: round(float(s.mean() * 100), 1)),
        )
        .reset_index()
    )
    rated_by_price = (
        rated.groupby("Price range")["Aggregate rating"]
        .agg(avg_rating_rated="mean", median_rating_rated="median")
        .reset_index()
    )
    price_summary = price_summary.merge(rated_by_price, on="Price range", how="left")
    price_summary["avg_rating_all"] = price_summary["avg_rating_all"].round(2)
    price_summary["avg_rating_rated"] = price_summary["avg_rating_rated"].round(2)
    price_summary["median_rating_rated"] = price_summary["median_rating_rated"].round(2)
    price_summary["avg_votes"] = price_summary["avg_votes"].round(1)

    # Boxplot arrays of rated restaurants by price tier
    rating_by_tier = {}
    for tier in sorted(rated["Price range"].unique()):
        vals = rated[rated["Price range"] == tier]["Aggregate rating"].tolist()
        rating_by_tier[f"Tier {int(tier)}"] = [float(v) for v in vals[:1000]]

    # High-rated affordable restaurants (Price range 1 or 2, rating >= 4.3, votes >= 50)
    affordable_gems = (
        df[(df["Price range"] <= 2) & (df["Aggregate rating"] >= 4.3) & (df["Votes"] >= 50)]
        .sort_values(["Aggregate rating", "Votes"], ascending=[False, False])
        .head(15)[
            ["Restaurant Name", "City", "Cuisines", "Price range", "Average Cost for two", "Currency", "Aggregate rating", "Votes"]
        ]
    )

    inr_rated = rated[(rated["Country Code"] == 1) & (rated["Average Cost for two"] > 0)]
    corr_cost_inr = round(float(inr_rated["Average Cost for two"].corr(inr_rated["Aggregate rating"])), 3) if len(inr_rated) else 0.0

    return {
        "price_summary": price_summary.to_dict(orient="records"),
        "rating_by_tier": rating_by_tier,
        "affordable_gems": affordable_gems.to_dict(orient="records"),
        "corr_cost_inr": corr_cost_inr,
    }
