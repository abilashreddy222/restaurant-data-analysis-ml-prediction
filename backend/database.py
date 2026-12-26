import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Config


def _ensure_parent_dir(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_connection(db_path: Path | str | None = None):
    """Yield a SQLite connection with Row factory and safe commit/close."""
    path = Path(db_path) if db_path else Config.DB_PATH
    _ensure_parent_dir(path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    """Create application tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                scenario TEXT NOT NULL,
                model_name TEXT NOT NULL,
                city TEXT NOT NULL,
                primary_cuisine TEXT NOT NULL,
                price_range INTEGER NOT NULL,
                average_cost REAL NOT NULL,
                has_table_booking INTEGER NOT NULL,
                has_online_delivery INTEGER NOT NULL,
                votes INTEGER,
                predicted_rating REAL NOT NULL,
                top_factors_json TEXT NOT NULL
            )
            """
        )


def save_prediction(
    *,
    scenario: str,
    model_name: str,
    city: str,
    primary_cuisine: str,
    price_range: int,
    average_cost: float,
    has_table_booking: int,
    has_online_delivery: int,
    votes: int | None,
    predicted_rating: float,
    top_factors: list[dict[str, Any]],
    db_path: Path | str | None = None,
) -> int:
    """Persist a prediction record using parameterized SQL."""
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                created_at, scenario, model_name, city, primary_cuisine,
                price_range, average_cost, has_table_booking, has_online_delivery,
                votes, predicted_rating, top_factors_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                scenario,
                model_name,
                city,
                primary_cuisine,
                int(price_range),
                float(average_cost),
                int(has_table_booking),
                int(has_online_delivery),
                int(votes) if votes is not None else None,
                round(float(predicted_rating), 3),
                json.dumps(top_factors),
            ),
        )
        return int(cursor.lastrowid)


def get_recent_predictions(limit: int = 15, db_path: Path | str | None = None) -> list[dict]:
    """Fetch recent prediction records."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, scenario, model_name, city, primary_cuisine,
                   price_range, average_cost, has_table_booking, has_online_delivery,
                   votes, predicted_rating, top_factors_json
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        item["top_factors"] = json.loads(item.pop("top_factors_json", "[]"))
        results.append(item)
    return results


def get_prediction_by_id(pred_id: int, db_path: Path | str | None = None) -> dict | None:
    """Fetch a single prediction record by ID for Post/Redirect/Get rendering."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, created_at, scenario, model_name, city, primary_cuisine,
                   price_range, average_cost, has_table_booking, has_online_delivery,
                   votes, predicted_rating, top_factors_json
            FROM predictions
            WHERE id = ?
            """,
            (int(pred_id),),
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["top_factors"] = json.loads(item.pop("top_factors_json", "[]"))
    return item
