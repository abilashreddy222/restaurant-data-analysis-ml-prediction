import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import create_app


@pytest.fixture
def client(tmp_path):
    db_file = tmp_path / "test_platform.db"
    app = create_app({"TESTING": True, "DB_PATH": db_file})
    with app.test_client() as c:
        yield c
