from functools import lru_cache
from pathlib import Path
import pandas as pd

from config import Config

COUNTRY_CODE_MAP = {
    1: "India",
    14: "Australia",
    30: "Brazil",
    37: "Canada",
    94: "Indonesia",
    148: "New Zealand",
    162: "Philippines",
    166: "Qatar",
    184: "Singapore",
    189: "South Africa",
    191: "Sri Lanka",
    208: "Turkey",
    214: "UAE",
    215: "United Kingdom",
    216: "United States",
}


def load_raw_dataset(data_path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw restaurant CSV dataset without modifying the source file."""
    path = Path(data_path) if data_path else Config.DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def clean_and_enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned, enriched copy of the restaurant dataset."""
    data = df.copy()
    data = data.drop_duplicates().reset_index(drop=True)

    # Preserve knowledge of missingness while filling Cuisines with 'Unknown' for analytics
    data["Cuisines"] = data["Cuisines"].fillna("Unknown").astype(str).str.strip()
    data.loc[data["Cuisines"] == "", "Cuisines"] = "Unknown"

    data["Restaurant Name"] = data["Restaurant Name"].astype(str).str.strip()
    data["City"] = data["City"].astype(str).str.strip()
    data["Locality"] = data["Locality"].astype(str).str.strip()
    data["Address"] = data["Address"].astype(str).str.strip()
    data["Currency"] = data["Currency"].astype(str).str.replace("Pounds()", "Pounds(£)", regex=False)

    data["Country"] = data["Country Code"].map(COUNTRY_CODE_MAP).fillna("Other")
    data["Name Length"] = data["Restaurant Name"].str.len()
    data["Address Length"] = data["Address"].str.len()

    cuisine_lists = data["Cuisines"].str.split(",")
    data["Primary Cuisine"] = cuisine_lists.apply(lambda items: items[0].strip() if items else "Unknown")
    data["Cuisine Count"] = cuisine_lists.apply(lambda items: len([x for x in items if x.strip()]))

    data["Table Booking Flag"] = (data["Has Table booking"].str.strip() == "Yes").astype(int)
    data["Online Delivery Flag"] = (data["Has Online delivery"].str.strip() == "Yes").astype(int)
    data["Delivering Now Flag"] = (data["Is delivering now"].str.strip() == "Yes").astype(int)
    data["Is Rated"] = data["Aggregate rating"] > 0

    return data


@lru_cache(maxsize=2)
def get_dataset(data_path: str | None = None) -> pd.DataFrame:
    """Cached accessor for the cleaned restaurant dataset."""
    raw = load_raw_dataset(data_path)
    return clean_and_enrich(raw)


def get_dataset_quality_summary(data_path: Path | str | None = None) -> dict:
    """Compute data quality statistics directly from the raw and cleaned dataset."""
    raw = load_raw_dataset(data_path)
    missing_by_col = {col: int(cnt) for col, cnt in raw.isnull().sum().items() if cnt > 0}
    return {
        "rows": int(len(raw)),
        "columns": int(raw.shape[1]),
        "duplicate_rows": int(raw.duplicated().sum()),
        "missing_by_column": missing_by_col,
        "total_missing": int(raw.isnull().sum().sum()),
        "unrated_count": int((raw["Aggregate rating"] == 0).sum()),
        "rated_count": int((raw["Aggregate rating"] > 0).sum()),
    }
