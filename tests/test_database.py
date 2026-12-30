"""Tests for database initialization, constraints, foreign keys, and persistence."""

from datetime import date, datetime

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from database.db import create_engine_for_url, get_session, init_db
from database.models import Appointment, Patient


def test_database_tables_initialized(temp_db):
    engine, _ = temp_db
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert "patients" in tables
    assert "appointments" in tables


def test_foreign_key_constraint_enforced(temp_db):
    _, factory = temp_db
    with pytest.raises(IntegrityError):
        with get_session(factory) as session:
            orphan_appt = Appointment(
                appointment_code="AP-999999",
                patient_id=9999,  # Non-existent patient
                department="Cardiology",
                scheduled_date=datetime(2026, 1, 1, 9, 0),
                appointment_date=date(2026, 1, 5),
                status="Scheduled",
            )
            session.add(orphan_appt)
            session.flush()


def test_check_constraint_rejects_invalid_age(temp_db):
    _, factory = temp_db
    with pytest.raises(IntegrityError):
        with get_session(factory) as session:
            bad_patient = Patient(
                patient_code="PT-BAD01",
                name="Invalid Age",
                age=150,
                gender="Male",
                contact="+1-555-010-0001",
                registration_date=date(2026, 1, 1),
            )
            session.add(bad_patient)
            session.flush()


def test_sqlite_persistence_across_new_engine(tmp_path):
    db_file = tmp_path / "persist.db"
    url = f"sqlite:///{db_file.as_posix()}"

    eng1 = create_engine_for_url(url)
    init_db(eng1)
    fac1 = sessionmaker(bind=eng1)
    with get_session(fac1) as s1:
        s1.add(
            Patient(
                patient_code="PT-00001",
                name="Meera Patel",
                age=29,
                gender="Female",
                contact="meera@example.com",
                registration_date=date(2026, 1, 10),
            )
        )
    eng1.dispose()

    # Reopen brand-new engine pointing to the same file
    eng2 = create_engine_for_url(url)
    with eng2.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM patients WHERE patient_code = 'PT-00001'")).scalar()
    eng2.dispose()
    assert count == 1
