"""Tests for Patient CRUD operations and input validation."""

from datetime import date, timedelta

from modules.patients import (
    add_patient,
    delete_patient,
    get_patient_by_id,
    get_patients,
    update_patient,
)


def test_add_and_fetch_patient(temp_db):
    _, factory = temp_db
    ok, msg, created = add_patient(
        name="Priya Nair",
        age=42,
        gender="Female",
        contact="+1-555-012-3456",
        registration_date=date(2025, 6, 1),
        session_factory=factory,
    )
    assert ok is True
    assert "PT-" in msg
    assert created is not None

    fetched = get_patient_by_id(created["id"], session_factory=factory)
    assert fetched is not None
    assert fetched["name"] == "Priya Nair"
    assert fetched["age"] == 42


def test_search_patients(temp_db, sample_patient):
    _, factory = temp_db
    add_patient("Riya Verma", 26, "Female", "riya@example.com", session_factory=factory)

    res_name = get_patients("Riya", session_factory=factory)
    assert len(res_name) == 1
    assert res_name.iloc[0]["name"] == "Riya Verma"

    res_code = get_patients(sample_patient["patient_code"], session_factory=factory)
    assert len(res_code) == 1
    assert res_code.iloc[0]["id"] == sample_patient["id"]


def test_update_patient(temp_db, sample_patient):
    _, factory = temp_db
    ok, msg = update_patient(
        patient_id=sample_patient["id"],
        name="Aarav K. Sharma",
        age=36,
        gender="Male",
        contact="+1-555-019-9999",
        hypertension=1,
        session_factory=factory,
    )
    assert ok is True
    updated = get_patient_by_id(sample_patient["id"], session_factory=factory)
    assert updated["name"] == "Aarav K. Sharma"
    assert updated["age"] == 36
    assert updated["hypertension"] == 1


def test_delete_patient(temp_db, sample_patient):
    _, factory = temp_db
    ok, _ = delete_patient(sample_patient["id"], session_factory=factory)
    assert ok is True
    assert get_patient_by_id(sample_patient["id"], session_factory=factory) is None


def test_invalid_age_values_rejected(temp_db):
    _, factory = temp_db
    for bad_age in (-1, -20, 121, 200):
        ok, err, rec = add_patient("Test User", bad_age, "Male", "+1-555-010-1111", session_factory=factory)
        assert ok is False
        assert rec is None
        assert "age" in err.lower()


def test_missing_or_invalid_inputs_rejected(temp_db):
    _, factory = temp_db
    ok1, _, _ = add_patient("", 30, "Female", "+1-555-010-1111", session_factory=factory)
    ok2, _, _ = add_patient("John", 30, "Unknown", "+1-555-010-1111", session_factory=factory)
    ok3, _, _ = add_patient("John", 30, "Male", "", session_factory=factory)
    ok4, _, _ = add_patient(
        "John",
        30,
        "Male",
        "bad-contact",
        registration_date=date.today() + timedelta(days=5),
        session_factory=factory,
    )
    assert not any([ok1, ok2, ok3, ok4])
