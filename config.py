import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Application configuration loaded from environment variables with safe defaults."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "0") == "1"
    HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
    PORT = int(os.environ.get("FLASK_PORT", "5000"))

    DATA_PATH = Path(
        os.environ.get(
            "RESTAURANT_DATA_PATH",
            BASE_DIR / "VANAM_ABILASH_REDDY_Internship_Level1_2_3_Tasks123" / "Dataset .csv",
        )
    )
    MODELS_DIR = Path(os.environ.get("MODELS_DIR", BASE_DIR / "models"))
    INSTANCE_DIR = Path(os.environ.get("INSTANCE_DIR", BASE_DIR / "instance"))
    DB_PATH = Path(os.environ.get("SQLITE_DB_PATH", INSTANCE_DIR / "restaurant_platform.db"))

    RANDOM_SEED = 42
    PAGE_SIZE = 25
    MAX_EXPORT_ROWS = 10000
