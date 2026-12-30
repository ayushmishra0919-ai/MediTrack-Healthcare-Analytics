"""Shared Pytest fixtures using an isolated temporary SQLite database."""

from datetime import date
from pathlib import Path
import sys

import pytest
from sqlalchemy.orm import sessionmaker

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.db import create_engine_for_url, init_db
from modules.patients import add_patient


@pytest.fixture()
def temp_db(tmp_path):
    """Provide a fresh isolated SQLite engine and sessionmaker per test."""
    db_file = tmp_path / "test_meditrack.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_engine_for_url(db_url)
    init_db(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    yield engine, factory
    engine.dispose()


@pytest.fixture()
def sample_patient(temp_db):
    """Insert and return one valid patient in the temporary DB."""
    _, factory = temp_db
    ok, _, patient = add_patient(
        name="Aarav Sharma",
        age=35,
        gender="Male",
        contact="+1-555-010-1234",
        registration_date=date(2025, 1, 15),
        session_factory=factory,
    )
    assert ok and patient is not None
    return patient
